"""Current dual WC in TVB, analytic input inside E sigmoids, paired noise."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import json,time,copy,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
import numpy as np
from scipy import signal
from engine import subject,PairedNoise,ExtendedWC,MixedCoupling,initial,Connectivity,XYZ,REG,META,simulator,monitors,integrators,BrownianChunks,atom
from legacy_observation import PROJ
D1=H.parents[1]/'data/D1_model_and_cohorts'
C=json.loads((D1/'model_contract.json').read_text(encoding='utf-8'))
P={p['id']:p for p in C['protocols']}
FIELDS={k:np.array(v,dtype=np.float64) for k,v in
        json.loads((D1/'regional_inputs.json').read_text(encoding='utf-8')).items()}
if set(FIELDS)!=set(P) or any(v.shape!=(76,) or not np.isfinite(v).all() for v in FIELDS.values()):
    raise ValueError('Each extension protocol requires one finite 76-node input vector')
L=PROJ-PROJ.mean(0,keepdims=True)
SOS=signal.butter(4,[.5,45],fs=500,btype='bandpass',output='sos')
BANDS={'delta':(1,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,45),'gamma_35_45':(35,45),'power_40Hz':(38,42)}

def key(task):return hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()[:24]
def config(task):
    cfg=copy.deepcopy(C['base']['HC' if task['group']=='HC' or task['mapping']=='HC_sensitivity' else 'AD'])
    cfg['input_policy']='legacy_clipped'
    return cfg

class InputHeun(integrators.HeunStochastic):
    def scheme(self,X,dfun,coupling,local_coupling,stimulus):
        # Keep TVB's predictor projection and frozen long-range coupling exactly.
        t=self.tick*self.dt/1000.;calls=0
        def driven(x,c,l):
            nonlocal calls
            tt=t+calls*self.dt/1000.;calls+=1
            self.owner._pars[6]=self.base_P+self.drive(tt)
            return dfun(x,c,l)
        out=super().scheme(X,driven,coupling,local_coupling,stimulus)
        self.owner._pars[6]=self.base_P
        self.tick+=1
        return out

def forcing(protocol,vector,scale):
    p=protocol
    amplitude=.08 if p['kind']=='sensory' else (.06 if p['kind']=='tDCS' else .05)*p['current_mA']*scale
    def at(t):
        active=any(a<=t<b for a,b in p['blocks'])
        if p['kind']=='sham' or not active:return np.zeros(76)
        wave=p['polarity'] if p['kind']=='tDCS' else np.sin(2*np.pi*p['frequency_hz']*(t-120)+p['phase'])
        return np.clip(vector*amplitude*wave,-.18,.18)
    return at

def simulate_task(task,duration=None,chunk_s=30.):
    begin=time.time();cfg=config(task);p=P[task['protocol']];duration=p['duration'] if duration is None else duration
    dt=task['dt_ms'];group=task['group'];index=task['index'];rep=task['rep']
    sid,pars,M,K,sigma,latent=subject(cfg,group,index,C['population_seed'])
    model=ExtendedWC(**pars);model.set_regions(76)
    g=np.stack([sigma,.7*sigma,sigma,.7*sigma,np.zeros_like(sigma),np.zeros_like(sigma)])[...,None]/np.sqrt(1000)
    g[5,:,0]=np.sqrt(2/pars['ou_tau'])
    seed=int(np.random.SeedSequence([task['noise_seed'],['HC','MCI','mild_AD','moderate_AD'].index(group),index,rep,293]).generate_state(1)[0])
    ns=PairedNoise(nsig=g*g/2,random_stream=np.random.RandomState(seed));ns.dw=None;ns.cursor=0
    ns.path=BrownianChunks(seed,dt,round(duration*1000/dt),76);ns.ou_stream=np.random.RandomState(seed^947)
    integ=InputHeun(dt=dt,noise=ns);integ.owner=model;integ.tick=0;integ.base_P=model._pars[6].copy()
    integ.drive=forcing(p,FIELDS[p['id']],float(META.loc[sid,'efield_scale']))
    conn=Connectivity(weights=M,tract_lengths=np.zeros_like(M),centres=XYZ,region_labels=REG[REG.subject_id==sid].node.to_numpy(dtype='<U128'),speed=np.array([1.]));conn.configure()
    init=initial(76);init[5]=np.random.default_rng(seed^1717).normal(size=76)
    sim=simulator.Simulator(model=model,connectivity=conn,coupling=MixedCoupling(alpha=np.array([cfg['alpha']]),gain=np.array([K])),integrator=integ,
        monitors=(monitors.Raw(variables_of_interest=np.array([0])),monitors.SubSample(period=100.,variables_of_interest=np.array([0,1,2,3]))),initial_conditions=init[None,...,None]).configure()
    # Chunk only storage. Simulator state/noise/clock continue through boundaries.
    (H/'scratch').mkdir(exist_ok=True)
    n=round(duration*1000/dt);scratch=H/'scratch'/f'native_{os.getpid()}.bin';native=np.memmap(scratch,dtype=np.float64,mode='w+',shape=(19,n));diagnostics=[];cursor=0
    for start in np.arange(0,duration,chunk_s):
        (_,raw),(_,diag)=sim.run(simulation_length=min(chunk_s,duration-start)*1000)
        block=L@raw[:,0,:,0].T;native[:,cursor:cursor+block.shape[1]]=block;cursor+=block.shape[1]
        diagnostics.append(diag[:,:,:,0]);del raw,block
    assert cursor==n and ns.cursor==n and integ.tick==n
    assert conn.idelays.max()==0 and np.isfinite(native).all()
    native.flush();y=np.stack([signal.resample_poly(native[ch],1,round(2/dt)) for ch in range(19)]);del native;scratch.unlink()
    diag=np.concatenate(diagnostics)
    return y,diag,dict(template=sid,seed=seed,latent=latent,dt_ms=dt,effective_K=K,efield_scale=float(META.loc[sid,'efield_scale']),simulation_wall_s=time.time()-begin,
         sampled_boundary_fraction=float(diag[600:,3].mean()),E_drift=float(diag[-200:,0].mean()-diag[600:800,0].mean()),pid=os.getpid())

def segment_features(y,t0,t1,frequency,phase,dt):
    q=y[:,round(t0*500):round(t1*500)];assert q.shape[1]>=2000
    f,psd=signal.welch(q,fs=500,nperseg=1000,noverlap=500,axis=-1)
    def bp(lo,hi):
        m=(f>=lo)&(f<=hi);return np.trapezoid(psd[:,m],f[m],axis=-1)
    den=bp(1,45);assert np.all(den>0)
    # Match current resting primary: global PSD divided by global 1-45Hz power.
    b={name:float(bp(lo,hi).mean()/den.mean()) for name,(lo,hi) in BANDS.items()}
    corr=np.corrcoef(q);v=corr[np.triu_indices(19,1)]
    b['alpha_slowing_index']=b['theta']/(b['alpha']+1e-12)
    b['mean_abs_corr']=float(np.abs(v).mean());b['hypersynchrony_penalty']=max(0.,b['mean_abs_corr']-.65)
    b['occipital_40Hz_response']=float(np.mean((bp(38,42)/den)[-2:]))
    b['absolute_gamma']=float(bp(30,45).mean());b['denominator_1_45']=float(den.mean())
    # Legacy protocol index definition verified and frozen in prepare_fields.py.
    b['legacy_posterior_plv']=0.
    b['phase_locking']=None
    if frequency:
        filt=signal.butter(4,[frequency-2,frequency+2],fs=500,btype='bandpass',output='sos')
        ph=np.angle(signal.hilbert(signal.sosfiltfilt(filt,q,axis=-1),axis=-1))
        clock=t0+np.arange(q.shape[1])/500+dt/1000
        m=slice(1000,-1000)
        b['phase_locking']=float(np.abs(np.exp(1j*(ph[:,m]-2*np.pi*frequency*(clock[m]-120)-phase)).mean(axis=1)).mean())
        # Preserve original posterior-mean-signal PLV; diagnostic above is edge-trimmed.
        ba=signal.butter(4,[max(1.,frequency-2),frequency+2],fs=500,btype='bandpass')
        posterior=signal.filtfilt(*ba,q[-2:].mean(axis=0))
        pp=np.angle(signal.hilbert(posterior));tt=np.arange(len(pp))/500
        b['legacy_posterior_plv']=float(np.abs(np.exp(1j*(pp-2*np.pi*frequency*tt-phase)).mean()))
    b['gamma_entrainment_index']=(b['power_40Hz']+b['gamma_35_45']+b['occipital_40Hz_response'])/4
    return b,v,psd.mean(0)

def extract(y,task):
    p=P[task['protocol']];off=p['offset'];yf=signal.sosfiltfilt(SOS,y,axis=-1)
    windows={'baseline':(62,117),'immediate_post':(off+2,off+10),'post_30s':(off+30,off+50),'post_60s':(off+60,off+90),'post_120s':(off+120,off+150),'late_post':(off+240,off+297)}
    for i,(a,b) in enumerate(p['blocks']):
        windows[f'on_{i+1}']=(a+2,b-2)
        if i+1<len(p['blocks']):windows[f'off_{i+1}']=(b+2,p['blocks'][i+1][0]-2)
    out={};fc={};spectra={}
    for name,(a,b) in windows.items():
        out[name],fc[name],spectra[name]=segment_features(yf,a,b,p['frequency_hz'],p['phase'],task['dt_ms'])
        if name.startswith('on_'):out[name]['gamma_entrainment_index']+=out[name]['legacy_posterior_plv']/4
        if p['kind']=='sham':
            q=yf[:,round(a*500):round(b*500)]
            for freq in [10,20,40]:
                sf=signal.butter(4,[freq-2,freq+2],fs=500,btype='bandpass',output='sos')
                ph=np.angle(signal.hilbert(signal.sosfiltfilt(sf,q,axis=-1),axis=-1))
                clock=a+np.arange(q.shape[1])/500+task['dt_ms']/1000
                m=slice(1000,-1000)
                out[name][f'plv_{freq}']=float(np.abs(np.exp(1j*(ph[:,m]-2*np.pi*freq*(clock[m]-120))).mean(axis=1)).mean())
    # Average block features, never concatenate disjoint samples for PSD/FC.
    ons=[n for n in windows if n.startswith('on_')]
    out['during_stimulation']={k:None if out[ons[0]][k] is None else float(np.mean([out[n][k] for n in ons])) for k in out[ons[0]]}
    fc['during_stimulation']=np.mean([fc[n] for n in ons],axis=0)
    # Explicit leakage sensitivity: filter each entire pre/on/post phase independently.
    post=signal.sosfiltfilt(SOS,y[:,int(off*500):],axis=-1)
    leakage=segment_features(post,2,10,p['frequency_hz'],p['phase'],task['dt_ms'])[0]
    return out,fc,spectra,leakage

def job(task):
    (H/'cache').mkdir(exist_ok=True)
    begin=time.time();k=key(task);path=H/'cache'/f'{k}.json'
    if path.exists():raise RuntimeError('Duplicate task: no automatic cache reuse in new batch')
    y,diag,meta=simulate_task(task);features,fc,spectra,leakage=extract(y,task)
    np.savez_compressed(H/'cache'/f'{k}.npz',eeg500=y.astype(np.float32),diagnostics=diag.astype(np.float32),**{f'fc_{w}':v for w,v in fc.items()},**{f'psd_{w}':v for w,v in spectra.items()})
    r=dict(task=task,metadata=meta,features=features,filter_boundary_sensitivity=leakage,cache_key=k,wall_s=time.time()-begin)
    atom(path,r);return dict(key=k,wall_s=r['wall_s'],task=task)
