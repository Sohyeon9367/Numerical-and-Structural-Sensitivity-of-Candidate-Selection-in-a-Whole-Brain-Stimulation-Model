from pathlib import Path
import os,json,time,hashlib
H=Path(__file__).resolve().parent;ROOT=H.parent/'inputs_snapshot';OLD=ROOT/'equivalence_native_eeg_20261013'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['NUMBA_CACHE_DIR']=str(H/'.numba_cache_isolated'/str(os.getpid()));os.environ['MPLCONFIGDIR']=str(H/'.mplconfig')
import numpy as np,pandas as pd
from tvb.simulator import simulator,integrators,monitors,noise
from tvb.datatypes.connectivity import Connectivity
from model import ExtendedWC,MixedCoupling,initial
from legacy_observation import observe,F
from brownian import BrownianChunks
BANDS=['delta','theta','alpha','beta','gamma']
META=pd.read_csv(ROOT/'baseline_group_validation_20261012/inputs/subjects_200.csv').set_index('subject_id')
REG=pd.read_csv(ROOT/'baseline_group_validation_20261012/inputs/regions_200.csv')
SC=np.load(ROOT/'baseline_group_validation_20261012/inputs/base_sc.npy')
XYZ=pd.read_csv(ROOT/'baseline_group_validation_20261012/inputs/vulnerability.csv')[['x','y','z']].to_numpy()
def atom(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def subject(cfg,group,index,pop_seed):
    gi=['HC','MCI','mild_AD','moderate_AD'].index(group);rng=np.random.default_rng(np.random.SeedSequence([pop_seed,gi,index]))
    sid=f'{group}_{int(rng.integers(1,51)):03d}';z=rng.normal(size=4);nm=cfg['nm'].copy();row=META.loc[sid];reg=REG[REG.subject_id==sid]
    st=cfg['spread_tau'];nm['tau_e']=float(np.clip(nm['tau_e']*np.exp(st*z[0]-.5*st*st),.002,.06));nm['tau_i']=float(np.clip(nm['tau_i']*np.exp(st*z[1]-.5*st*st),.002,.06))
    raw_input=float(nm['input_e']+cfg.get('mean_input_delta',0.)+cfg['spread_input']*z[2])
    policy=cfg.get('input_policy','legacy_clipped')
    if policy=='legacy_clipped': nm['input_e']=float(np.clip(raw_input,-.2,1.5))
    elif policy=='unclipped': nm['input_e']=raw_input
    elif policy=='fixed': nm['input_e']=float(cfg['fixed_P'])
    else: raise ValueError('Unknown input policy')
    assert np.isfinite(nm['input_e'])
    e_mult=float(cfg.get('fast_e_multiplier',1.));i_mult=float(cfg.get('fast_i_multiplier',1.))
    assert e_mult>0 and i_mult>0
    sn=cfg['spread_noise']
    ns=float(np.clip(cfg['noise_scale']*cfg['noise_multiplier']*np.exp(sn*z[3]-.5*sn*sn),.1,50))
    load=reg.disease_load.to_numpy();a,b,t=cfg.get('a',.18),cfg.get('b',.35),cfg.get('t',0.)
    pars=dict(tau_e=1000*nm['tau_e'],tau_i=1000*nm['tau_i']*(1+t*load),wee=nm['w_ee']*(1+a*load),wei=nm['w_ei']*(1-b*load),
        wie=nm['w_ie'],wii=nm['w_ii'],P=nm['input_e'],Q=nm['input_i'],gain=nm['sigmoid_gain'],theta=nm['sigmoid_theta'],
        alpha=cfg['alpha'],isp=cfg['isp'],rho=cfg['rho'],tau_homeostasis=cfg.get('tau_homeostasis',2.),fast_fraction=cfg.get('fast_fraction',.25)*e_mult,cross_fraction=cfg.get('cross_fraction',.1),
        slow_scale=cfg.get('slow_scale',1.),fast_i_ratio=cfg.get('fast_i_ratio',1.)*i_mult/e_mult,cross_inhibition=cfg.get('cross_inhibition',0.),fast_input_shift=cfg.get('fast_input_shift',0.),exc_to_inh=cfg.get('exc_to_inh',0.),ou_amp=cfg.get('ou_amp',0.)*np.exp(cfg.get('spread_ou',0.)*rng.normal()-.5*cfg.get('spread_ou',0.)**2),ou_tau=cfg.get('ou_tau_ms',100.),fast_inhibition_scale=cfg.get('fast_inhibition_scale',1.))
    # Direct group calibration, explicitly distinct from legacy disease-load a,b.
    assert cfg['a']==0 and cfg['b']==0 and cfg['t']==0
    assert -.5<=cfg['direct_a']<=.5 and -.5<=cfg['direct_b']<=.5
    pars['wee'] *= 1+cfg['direct_a']
    pars['wei'] *= 1-cfg['direct_b']
    assert np.min(pars['wei'])>0 and np.min(pars['tau_i'])>0
    pars={k:np.atleast_1d(v).astype(float) for k,v in pars.items()}
    # Preserve the current WC connectome convention, including disease degradation.
    M=SC*np.clip(1-row.sc_degradation_strength*(load[:,None]+load[None,:])/2,.05,1);np.fill_diagonal(M,0);M/=M.max()
    K=float(row.global_coupling*nm['coupling_scale']);sigma=reg.noise_sigma.to_numpy()*ns
    return sid,pars,M,K,sigma,dict(tau_e_ms=float(pars['tau_e'][0]),tau_i_ms_mean=float(pars['tau_i'].mean()),input_e=nm['input_e'],raw_input_e=raw_input,input_policy=policy,fast_e_multiplier=e_mult,fast_i_multiplier=i_mult,noise_scale=ns,ou_amp=float(pars['ou_amp'][0]),ou_tau_ms=float(pars['ou_tau'][0]),load_mean=float(load.mean()),a=a,b=b,t=t)

class PairedNoise(noise.Additive):
    def generate(self,shape,**kwargs):
        if self.path is not None:
            a,z=self.path.next();self.cursor+=1
        elif self.dw is None:
            a=self.random_stream.normal(size=(2,shape[1]))*np.sqrt(self.dt)
            z=self.ou_stream.normal(size=shape[1])*np.sqrt(self.dt)
        else:
            a=self.dw[self.cursor];z=self.ou_dw[self.cursor];self.cursor+=1
        out=np.zeros(shape);out[0,:,0]=a[0];out[1,:,0]=a[1];out[2,:,0]=a[0];out[3,:,0]=a[1]
        out[5,:,0]=z
        return out

def simulate(cfg,group='HC',index=0,rep=0,pop_seed=203001,duration=120.,dt_ms=.5,common_path=False,return_inhibitory=False,noise_seed=None):
    started=time.time();sid,pars,M,K,sigma,latent=subject(cfg,group,index,pop_seed)
    model=ExtendedWC(**pars);model.set_regions(76)
    g=np.stack([sigma,.7*sigma,sigma,.7*sigma,np.zeros_like(sigma),np.zeros_like(sigma)])[...,None]/np.sqrt(1000)
    g[5,:,0]=np.sqrt(2/pars['ou_tau'])
    seed=int(np.random.SeedSequence([pop_seed if noise_seed is None else noise_seed,['HC','MCI','mild_AD','moderate_AD'].index(group),index,rep,293]).generate_state(1)[0])
    ns=PairedNoise(nsig=g*g/2,random_stream=np.random.RandomState(seed));ns.dw=None;ns.cursor=0;ns.path=None
    ns.ou_stream=np.random.RandomState(seed ^ 947)
    if common_path:
        ns.path=BrownianChunks(seed,dt_ms,round(duration*1000/dt_ms),76)
    integ=integrators.HeunStochastic(dt=dt_ms,noise=ns)
    conn=Connectivity(weights=M,tract_lengths=np.zeros_like(M),centres=XYZ,region_labels=REG[REG.subject_id==sid].node.to_numpy(dtype='<U128'),speed=np.array([1.]));conn.configure()
    init=initial(76);init[5]=np.random.default_rng(seed ^ 1717).normal(size=76)
    sim=simulator.Simulator(model=model,connectivity=conn,coupling=MixedCoupling(alpha=np.array([cfg['alpha']]),gain=np.array([K])),integrator=integ,
      monitors=(monitors.Raw(variables_of_interest=np.array([0,1] if return_inhibitory else [0])),monitors.SubSample(period=100.,variables_of_interest=np.array([0,1,2,3]))),initial_conditions=init[None,...,None]).configure()
    (_,raw),(_,diag)=sim.run(simulation_length=duration*1000);assert conn.idelays.max()==0
    if common_path:assert ns.cursor==round(duration*1000/dt_ms)
    values=raw[:,:,:,0].transpose(1,2,0) if return_inhibitory else raw[:,0,:,0].T
    return values,diag[:,:,:,0],dict(template=sid,seed=seed,latent=latent,effective_K=K,dt_ms=dt_ms,simulation_wall_s=time.time()-started)

def job(task):
    started=time.time();key=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()[:24];out=H/'cache'/f'{key}.json'
    if out.exists():return json.loads(out.read_text(encoding='utf-8'))
    cfg=task['config'];brief={k:v for k,v in task.items() if k!='config'};brief['config_id']=cfg['id']
    x,diag,meta=simulate(cfg,group=task['group'],index=task['index'],rep=task['rep'],pop_seed=task['pop_seed'],dt_ms=task.get('dt_ms',.5),common_path=task.get('common_path',False))
    if not np.isfinite(x).all() or not np.isfinite(diag).all():r=brief|dict(computable=False,reason='nonfinite trajectory',cache_key=key)
    else:
        try:
            p,ch,met=observe(x,task.get('dt_ms',.5));late=diag[600:];e=late[:,0];w=late[:,2]
            r=brief|meta|met|dict(computable=True,subject=f"{task['group']}_virtual_{task['index']:04d}",cache_key=key,wall_s=time.time()-started,
                E_activity_mean=float(e.mean()),ISP_target=cfg['rho'],E_minus_target=float(e.mean()-cfg['rho']),inhibition_mean=float(w.mean()),
                inhibition_min=float(w.min()),inhibition_max=float(w.max()),inhibition_last_minus_first20s=float(w[-200:].mean()-w[:200].mean()),
                E_last_minus_first20s=float(e[-200:].mean()-e[:200].mean()),boundary_sampled_fraction=float(late[:,3].mean()))
            np.savez_compressed(out.with_suffix('.npz'),frequency=F,normalized_psd=p,channel_bands=ch,diagnostics=diag)
        except ValueError as exc:r=brief|dict(computable=False,reason=str(exc),cache_key=key)
    atom(out,r);return r
