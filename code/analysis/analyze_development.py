"""Shared seed and fold-wise prediction routine used in the D4 analyses.

Extracted from the original development script. The public analyses use
the D4 feature table and do not need the separate calibration datasets.
"""
import numpy as np

SEED = 20261109

def fit_predict(ntr,nte,xtr,xte,y,lam):
    # Residualize standardized features and outcome against unpenalized nuisance.
    if xtr.shape[1]==0:return nte@np.linalg.lstsq(ntr,y,rcond=None)[0],np.array([])
    mu=xtr.mean(0);sd=xtr.std(0,ddof=0);assert np.all(sd>0)
    z=(xtr-mu)/sd;zt=(xte-mu)/sd
    gamma=np.linalg.lstsq(ntr,z,rcond=None)[0];delta=np.linalg.lstsq(ntr,y,rcond=None)[0]
    zr=z-ntr@gamma;yr=y-ntr@delta
    b=np.linalg.solve(zr.T@zr+lam*np.eye(zr.shape[1]),zr.T@yr)
    return nte@delta+(zt-nte@gamma)@b,b
