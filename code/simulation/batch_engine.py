"""Exact common-noise batching and finite-support streaming resampling.

All candidate states are separate. Only their provably identical unstimulated
prefix is shared. The Heun update and its two evaluations are unchanged.
"""
import time
import numpy as np
from scipy import signal
from model import ExtendedWC,initial
from compiled_kernel import update_chunk
import stim_worker as S
from engine import subject,META

def waves(tt,p):
    active=np.zeros(len(tt),dtype=bool)
    for lo,hi in p['blocks']:active|=(lo<=tt)&(tt<hi)
    if p['kind']=='sham':return np.zeros(len(tt))
    wave=np.full(len(tt),p['polarity']) if p['kind']=='tDCS' else np.sin(2*np.pi*p['frequency_hz']*(tt-120)+p['phase'])
    return np.where(active,wave,0.)

class StreamResample:
    def __init__(self,count,n,down):
        self.down=down;self.pad=20*down;self.output=np.empty((count,19,n//down))
        self.pending=None;self.left=None;self.cursor=0;self.wall=0.
    def push(self,native):
        started=time.perf_counter()
        if self.pending is not None:self._flush(native[...,:self.pad])
        self.pending=native
        self.wall+=time.perf_counter()-started
    def _flush(self,right=None):
        parts=[]
        if self.left is not None:parts.append(self.left)
        parts.append(self.pending)
        if right is not None:parts.append(right)
        yy=signal.resample_poly(np.concatenate(parts,axis=-1),1,self.down,axis=-1)
        start=0 if self.left is None else self.left.shape[-1]//self.down
        count=self.pending.shape[-1]//self.down
        self.output[...,self.cursor:self.cursor+count]=yy[...,start:start+count]
        self.cursor+=count
        self.left=self.pending[...,-self.pad:].copy()
    def finish(self):
        started=time.perf_counter();self._flush();self.wall+=time.perf_counter()-started
        assert self.cursor==self.output.shape[-1]
        return self.output

def simulate_batch(tasks,duration=240.):
    begun=time.perf_counter();task=tasks[0];dt=task['dt_ms']
    for t in tasks:
        assert all(t[k]==task[k] for k in ['group','index','rep','noise_seed','dt_ms','mapping'])
    ps=[S.P[t['protocol']] for t in tasks];count=len(tasks)
    cfg=S.config(task)
    sid,parameters,M,K,sigma,latent=subject(cfg,task['group'],task['index'],S.C['population_seed'])
    M=M.astype(np.float32).astype(np.float64)
    model=ExtendedWC(**parameters);model.set_regions(76)
    pars=model._pars.copy()
    seed=int(np.random.SeedSequence([task['noise_seed'],['HC','MCI','mild_AD','moderate_AD'].index(task['group']),task['index'],task['rep'],293]).generate_state(1)[0])
    x=initial(76)[...,None];x[5,:,0]=np.random.default_rng(seed^1717).normal(size=76)
    states=[x.copy() for _ in tasks]
    g=np.stack([sigma,.7*sigma,sigma,.7*sigma,np.zeros_like(sigma),np.zeros_like(sigma)])/np.sqrt(1000)
    g[5]=np.sqrt(2/parameters['ou_tau'])
    factor=round(dt/.125);n=round(duration*1000/dt);down=round(2/dt)
    rng=np.random.default_rng(seed);zrng=np.random.default_rng(seed^947)
    scale=float(META.loc[sid,'efield_scale'])
    amplitudes=[.08 if p['kind']=='sensory' else (.06 if p['kind']=='tDCS' else .05)*p['current_mA']*scale for p in ps]
    onset=min((a for p in ps if p['kind']!='sham' for a,b in p['blocks']),default=float('inf'))
    resampler=StreamResample(count,n,down)
    cursor=0;prefix=0.;noise_wall=0.;post=np.zeros(count)
    while cursor<n:
        k=min(n-cursor,8192//factor)
        before=time.perf_counter()
        fine=rng.normal(size=(k*factor,2,76))*np.sqrt(.125)
        zfine=zrng.normal(size=(k*factor,76))*np.sqrt(.125)
        dw=fine.reshape(k,factor,2,76).sum(1);zz=zfine.reshape(k,factor,76).sum(1)
        noise_wall+=time.perf_counter()-before
        times=np.arange(cursor,cursor+k,dtype=np.float64)*dt/1000.
        native=np.empty((count,19,k))
        if times[-1]+dt/1000.<onset:
            before=time.perf_counter()
            z=np.zeros(k)
            state,yy=update_chunk(states[0],pars,M,K,S.L,dw,zz,g,dt,S.FIELDS[ps[0]['id']],amplitudes[0],z,z)
            prefix+=time.perf_counter()-before
            for j in range(count):states[j]=state.copy();native[j]=yy
        else:
            for j,p in enumerate(ps):
                before=time.perf_counter()
                states[j],native[j]=update_chunk(states[j],pars,M,K,S.L,dw,zz,g,dt,S.FIELDS[p['id']],amplitudes[j],waves(times,p),waves(times+dt/1000.,p))
                post[j]+=time.perf_counter()-before
        resampler.push(native);cursor+=k
    output=resampler.finish()
    assert np.isfinite(output).all()
    return output,{'wall_s':time.perf_counter()-begun,'seed':seed,'template':sid,'effective_K':K,'latent':latent,'shared_unstimulated_prefix_s':prefix,'noise_generation_s':noise_wall,'resampling_s':resampler.wall,'candidate_post_prefix_s':{p['id']:float(v) for p,v in zip(ps,post)},'n_candidates_including_sham':count,'duration_s':duration,'dt_ms':dt,'implementation':'compiled frozen Heun update; exact shared prefix; streaming finite-support resampling'}

def check_streaming():
    result=[]
    rng=np.random.default_rng(90261111)
    for down in [4,8,16]:
        n=5000*down;x=rng.normal(size=(3,19,n))
        expected=signal.resample_poly(x,1,down,axis=-1)
        s=StreamResample(3,n,down)
        chunk=512*down
        for start in range(0,n,chunk):s.push(x[...,start:start+chunk])
        got=s.finish();err=float(np.max(np.abs(expected-got)))
        assert err<1e-12
        result.append({'down':down,'max_abs_error':err})
    return result
