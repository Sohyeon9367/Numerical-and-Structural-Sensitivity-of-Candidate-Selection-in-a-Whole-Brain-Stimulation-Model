from pathlib import Path
import numpy as np
from scipy import signal
ROOT=Path(__file__).resolve().parents[2]/'data/D1_model_and_cohorts'
PROJ=np.load(ROOT/'template_distance_projection.npy',allow_pickle=False)
F=np.arange(129)*.5
BANDS=['delta','theta','alpha','beta','gamma']
LIMITS=[(1,4),(4,8),(8,13),(13,30),(30,45)]
def bp(p,lo,hi):
    # Both endpoints participate in trapezoidal integration. Adjacent bands share
    # a point, not a positive-width interval: sum of five areas equals 1â€“45Hz area.
    assert lo in F and hi in F
    m=(F>=lo)&(F<=hi)
    return np.trapezoid(p[...,m],F[m],axis=-1)

def observe(psp,dt_ms,burn_s=60):
    y=PROJ@psp;y-=y.mean(0,keepdims=True)
    from fractions import Fraction
    ratio=Fraction(.5*dt_ms).limit_denominator(10000)
    y=signal.resample_poly(y,ratio.numerator,ratio.denominator,axis=-1)
    y=signal.sosfiltfilt(signal.butter(4,[.5,45],fs=500,btype='bandpass',output='sos'),y,axis=-1)
    ps=[];ch=[]
    for t in range(round(burn_s*500),y.shape[1]-500-2500+1,2500):
        f,p=signal.welch(y[:,t:t+2500],fs=500,nperseg=1000,noverlap=500,window='hann',detrend='constant',axis=-1)
        p=p[:,f<=64];glob=p.mean(0);den=bp(glob,1,45)
        if not np.isfinite(glob).all() or den<=0:raise ValueError('Undefined PSD; no silent exclusion')
        ps.append(glob/den);ch.append(np.array([bp(p,*lim)/bp(p,1,45) for lim in LIMITS]).T)
    assert len(ps)>0
    out=np.mean(ps,0);bands={b:float(bp(out,*lim)) for b,lim in zip(BANDS,LIMITS)}
    np.testing.assert_allclose(sum(bands.values()),1.,atol=1e-12)
    return out,np.mean(ch,0),bands|{'epochs':len(ps),'observation_fs':500,'signal_SD_model_activity':float(y[:,round(burn_s*500):].std(1).mean())}
