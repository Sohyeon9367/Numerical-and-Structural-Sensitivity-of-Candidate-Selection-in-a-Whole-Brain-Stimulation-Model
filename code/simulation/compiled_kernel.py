"""Engineering candidate: compiled execution of the frozen stochastic Heun update.

This is not approved for production until comparisons against TVB pass. It uses
the original Numba RHS, frozen coupling within the predictor/corrector step,
the original 0.125 ms Wiener construction, and both boundary projections.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
import time
import numpy as np
from numba import njit
from scipy import signal
from model import rhs,initial
from stim_worker import C,P,FIELDS,L,config
from engine import subject,META

@njit(cache=True)
def update_chunk(x,pars,M,K,L,noise,ou,noise_gain,dt,vector,amplitude,wave0,wave1):
    n=noise.shape[0]
    y=np.empty((19,n))
    mix=np.empty(76)
    c=np.empty((1,76,1))
    base=pars[6].copy()
    for s in range(n):
        # TVB Dense/SparseHistory stores coupling variables and weights in
        # float32, although the integrated state and RHS use float64.
        for j in range(76):
            mix[j]=pars[10,j]*np.float64(np.float32(x[0,j,0]))+(1-pars[10,j])*np.float64(np.float32(x[2,j,0]))
        coupled=M@mix
        for j in range(76):c[0,j,0]=K*coupled[j]
        eta=np.zeros_like(x)
        for j in range(76):
            eta[0,j,0]=noise[s,0,j]*noise_gain[0,j]
            eta[1,j,0]=noise[s,1,j]*noise_gain[1,j]
            eta[2,j,0]=noise[s,0,j]*noise_gain[2,j]
            eta[3,j,0]=noise[s,1,j]*noise_gain[3,j]
            eta[5,j,0]=ou[s,j]*noise_gain[5,j]
        for j in range(76):pars[6,j]=base[j]+min(.18,max(-.18,vector[j]*amplitude*wave0[s]))
        d0=rhs(x,c,pars)
        inter=x+dt*d0+eta
        for k in range(4):
            for j in range(76):inter[k,j,0]=min(1.,max(0.,inter[k,j,0]))
        for j in range(76):pars[6,j]=base[j]+min(.18,max(-.18,vector[j]*amplitude*wave1[s]))
        d1=rhs(inter,c,pars)
        x=x+(d0+d1)*dt/2.+eta
        for k in range(4):
            for j in range(76):x[k,j,0]=min(1.,max(0.,x[k,j,0]))
        for j in range(76):
            pars[6,j]=base[j]
            mix[j]=pars[10,j]*x[0,j,0]+(1-pars[10,j])*x[2,j,0]
        yy=L@mix
        for j in range(19):y[j,s]=yy[j]
    return x,y

def simulate_compiled(task,duration=None):
    started=time.time()
    p=P[task['protocol']]
    duration=p['duration'] if duration is None else duration
    cfg=config(task)
    sid,parameters,M,K,sigma,latent=subject(cfg,task['group'],task['index'],C['population_seed'])
    M=M.astype(np.float32).astype(np.float64)
    from model import ExtendedWC
    model=ExtendedWC(**parameters);model.set_regions(76)
    pars=model._pars.copy()
    seed=int(np.random.SeedSequence([task['noise_seed'],['HC','MCI','mild_AD','moderate_AD'].index(task['group']),task['index'],task['rep'],293]).generate_state(1)[0])
    x=initial(76)[...,None]
    x[5,:,0]=np.random.default_rng(seed^1717).normal(size=76)
    g=np.stack([sigma,.7*sigma,sigma,.7*sigma,np.zeros_like(sigma),np.zeros_like(sigma)])/np.sqrt(1000)
    g[5]=np.sqrt(2/parameters['ou_tau'])
    dt=task['dt_ms'];factor=round(dt/.125);n=round(duration*1000/dt)
    native=np.empty((19,n))
    rng=np.random.default_rng(seed);zrng=np.random.default_rng(seed^947)
    scale=float(META.loc[sid,'efield_scale'])
    amplitude=.08 if p['kind']=='sensory' else (.06 if p['kind']=='tDCS' else .05)*p['current_mA']*scale
    cursor=0
    while cursor<n:
        k=min(n-cursor,8192//factor)
        fine=rng.normal(size=(k*factor,2,76))*np.sqrt(.125)
        zfine=zrng.normal(size=(k*factor,76))*np.sqrt(.125)
        dw=fine.reshape(k,factor,2,76).sum(1)
        zz=zfine.reshape(k,factor,76).sum(1)
        # Keep the original tick*dt/1000 and t+dt/1000 evaluation order.
        # Reassociation changes half-open block membership at exact edges.
        times=np.arange(cursor,cursor+k,dtype=np.float64)*dt/1000.
        def waves(tt):
            active=np.zeros(k,dtype=bool)
            for lo,hi in p['blocks']: active|=(lo<=tt)&(tt<hi)
            if p['kind']=='sham':return np.zeros(k)
            wave=np.full(k,p['polarity']) if p['kind']=='tDCS' else np.sin(2*np.pi*p['frequency_hz']*(tt-120)+p['phase'])
            return np.where(active,wave,0.)
        x,yy=update_chunk(x,pars,M,K,L,dw,zz,g,dt,FIELDS[p['id']],amplitude,waves(times),waves(times+dt/1000.))
        native[:,cursor:cursor+k]=yy;cursor+=k
    y=np.stack([signal.resample_poly(v,1,round(2/dt)) for v in native])
    return y,x,{'wall_s':time.time()-started,'seed':seed,'template':sid,'latent':latent,'effective_K':K,'duration':duration}
