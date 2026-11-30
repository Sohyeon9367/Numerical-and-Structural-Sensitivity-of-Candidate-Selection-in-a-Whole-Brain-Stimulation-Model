"""Frozen endpoints plus prospectively specified observation sensitivities."""
import json
from pathlib import Path
import numpy as np
from scipy import signal
import stim_worker as S

CHANNELS=json.loads((Path(__file__).resolve().parent/'inputs/channels.json').read_text())
ROIS={k:[CHANNELS.index(c) for c in v] for k,v in {'frontal':['F3','F4'],'posterior':['P3','Pz','P4'],'occipital':['O1','O2']}.items()}

def powers(q):
    f,ps=signal.welch(q,fs=500,nperseg=1000,noverlap=500,axis=-1)
    def band(lo,hi):
        m=(f>=lo)&(f<=hi)
        return np.trapezoid(ps[...,m],f[m],axis=-1)
    return band(4,8),band(8,13),band(1,45)

def features(y,task):
    p=S.P[task['protocol']]
    yf=signal.sosfiltfilt(S.SOS,y,axis=-1)
    out={'spectral':{},'locking':{},'measurement':{},'signal_SD':float(y[:,31000:59000].std())}
    for name,lo,hi in [('baseline',62,117),('online',122,178)]:
        q=yf[:,round(lo*500):round(hi*500)]
        theta,alpha,den=powers(q)
        assert np.all(theta>0) and np.all(alpha>0) and np.all(den>0)
        out['spectral'][name]={'log_theta_alpha':float(np.log(theta.mean()/alpha.mean())),'theta':float(theta.mean()/den.mean()),'alpha':float(alpha.mean()/den.mean())}
        freqs=[10,20,40] if p['kind']=='sham' else [p['frequency_hz']] if p['frequency_hz'] else []
        for freq in freqs:
            sf=signal.butter(4,[freq-2,freq+2],fs=500,btype='bandpass',output='sos')
            phase=np.angle(signal.hilbert(signal.sosfiltfilt(sf,q,axis=-1),axis=-1))
            clock=lo+np.arange(q.shape[-1])/500+task['dt_ms']/1000
            plv=np.abs(np.exp(1j*(phase[:,1000:-1000]-2*np.pi*freq*(clock[1000:-1000]-120))).mean(axis=1))
            out['locking'].setdefault(str(freq),{})[name]={roi:float(plv[idx].mean()) for roi,idx in ROIS.items()}
    for name,lo,hi in [('baseline',64,114),('online',124,174)]:
        q=yf[:,lo*500:hi*500].reshape(19,10,2500).transpose(1,0,2)
        theta,alpha,den=powers(q)
        for method,value in [
            ('common50_global',np.log(theta.mean()/alpha.mean())),
            ('common50_normalized_mean',np.log((theta/den).mean()/(alpha/den).mean())),
            ('common50_mean_log',np.log(theta/alpha).mean()),
        ]:out['measurement'].setdefault(method,{})[name]=float(value)
    def check(v):
        if isinstance(v,dict):
            for x in v.values():check(x)
        elif isinstance(v,(int,float)):assert np.isfinite(v)
    check(out)
    return out
