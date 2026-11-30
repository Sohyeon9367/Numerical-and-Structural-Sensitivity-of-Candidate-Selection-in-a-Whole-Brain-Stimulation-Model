"""Two interacting WC E/I pairs per TVB node; ms, normalized activity.

Es/Is and Ef/If have independently controlled kinetics. Local excitatory and
inhibitory sources are convex combinations of own and mixed populations.
The observer and long-range source share one frequency-independent alpha.
ISP is retained for backwards regression but disabled in this experiment.
"""
import numpy as np
from numba import njit
from tvb.basic.neotraits.api import NArray,List,Final
from tvb.simulator.models.base import Model
from tvb.simulator.coupling import Coupling

@njit(cache=True)
def rhs(x,c,p):
    d=np.empty_like(x)
    for j in range(x.shape[1]):
        te,ti,wee,wei,wie,wii,P,Q,g,theta,alpha,isp,rho,th,fast,ce,oa,ot,slow,fi,ci,shift,eci,fastinh=p[:,j]
        em=alpha*x[0,j,0]+(1-alpha)*x[2,j,0]
        im=alpha*x[1,j,0]+(1-alpha)*x[3,j,0]
        w=wei*np.exp(x[4,j,0])
        for k in [0,2]:
            e=x[k,j,0];i=x[k+1,j,0]
            es=e+ce*(em-e);ins=i+ci*(im-i)
            u=g*(wee*es-w*(fastinh if k==2 else 1.)*ins+c[0,j,0]+P+(shift if k==2 else 0.)+oa*x[5,j,0]-theta)
            v=g*(wie*(e+eci*ce*(em-e))-wii*ins+Q-theta)
            se=1/(1+np.exp(min(700.,max(-700.,-u))))
            si=1/(1+np.exp(min(700.,max(-700.,-v))))
            d[k,j,0]=(-e+se)/(te*(slow if k==0 else fast))
            d[k+1,j,0]=(-i+si)/(ti*(slow if k==0 else fast*fi))
        d[4,j,0]=isp*im*(em-rho)/(1000*th)
        d[5,j,0]=-x[5,j,0]/ot
    return d

KEYS=['tau_e','tau_i','wee','wei','wie','wii','P','Q','gain','theta','alpha','isp','rho','tau_homeostasis','fast_fraction','cross_fraction','ou_amp','ou_tau','slow_scale','fast_i_ratio','cross_inhibition','fast_input_shift','exc_to_inh','fast_inhibition_scale']
class ExtendedWC(Model):
    tau_e=NArray(default=np.array([18.]));tau_i=NArray(default=np.array([12.]))
    wee=NArray(default=np.array([12.]));wei=NArray(default=np.array([10.]))
    wie=NArray(default=np.array([10.]));wii=NArray(default=np.array([1.]))
    P=NArray(default=np.array([.35]));Q=NArray(default=np.array([.25]))
    gain=NArray(default=np.array([1.15]));theta=NArray(default=np.array([2.2]))
    alpha=NArray(default=np.array([1.]));isp=NArray(default=np.array([0.]))
    rho=NArray(default=np.array([.15]));tau_homeostasis=NArray(default=np.array([2.]))
    fast_fraction=NArray(default=np.array([.5]));cross_fraction=NArray(default=np.array([0.]))
    ou_amp=NArray(default=np.array([0.]));ou_tau=NArray(default=np.array([100.]))
    slow_scale=NArray(default=np.array([1.]));fast_i_ratio=NArray(default=np.array([1.]))
    cross_inhibition=NArray(default=np.array([0.]));fast_input_shift=NArray(default=np.array([0.]))
    exc_to_inh=NArray(default=np.array([0.]))
    fast_inhibition_scale=NArray(default=np.array([1.]))
    state_variables=('Es','Is','Ef','If','q','z');_nvar=6;cvar=np.array([0,2],dtype=np.int32)
    variables_of_interest=List(of=str,choices=('E_mix','I_mix','inhibition','boundary'),default=('E_mix','I_mix','inhibition','boundary'))
    state_variable_range=Final(default={k:np.array([0.,1.]) for k in state_variables})
    state_variable_boundaries={k:np.array([0.,1.]) for k in ['Es','Is','Ef','If']}
    def set_regions(self,n):
        self._pars=np.vstack([np.broadcast_to(np.asarray(getattr(self,k)).reshape(-1),(n,)) for k in KEYS])
    def dfun(self,x,coupling,local_coupling=0.):
        if local_coupling!=0:raise ValueError('Surface local coupling not implemented')
        if not hasattr(self,'_pars'):self.set_regions(x.shape[1])
        return rhs(x,coupling,self._pars)
    def _build_observer(self):
        def observe(x):
            a=self.alpha.reshape(-1,1)
            return np.array([a*x[0]+(1-a)*x[2],a*x[1]+(1-a)*x[3],self.wei.reshape(-1,1)*np.exp(x[4]),
                ((x[:(2 if np.all(self.alpha==1.) else 4)]<=1e-6)|(x[:(2 if np.all(self.alpha==1.) else 4)]>=1-1e-6)).mean(axis=0)])
        self.observe=observe

class MixedCoupling(Coupling):
    alpha=NArray(default=np.array([1.]));gain=NArray(default=np.array([1.]))
    def pre(self,x_i,x_j):return (self.alpha*x_j[:,0]+(1-self.alpha)*x_j[:,1])[:,None]
    def post(self,gx):return self.gain*gx

def initial(n):return np.tile(np.array([.18,.12,.18,.12,0.,0.])[:,None],(1,n))
