"""Bounded-memory common Wiener paths on a fixed 0.125 ms grid."""
import numpy as np

class BrownianChunks:
    def __init__(self,seed,dt_ms,steps,n,chunk=8192):
        self.base=.125;self.factor=round(dt_ms/self.base)
        assert self.factor>=1 and self.factor*self.base==dt_ms and chunk%self.factor==0
        self.rng=np.random.default_rng(seed);self.zrng=np.random.default_rng(seed^947)
        self.remaining=steps;self.n=n;self.chunk=chunk;self.at=0;self.a=[]
    def next(self):
        if self.at==len(self.a):
            k=min(self.remaining,self.chunk//self.factor)
            assert k>0,'Wiener path exhausted'
            fine=self.rng.normal(size=(k*self.factor,2,self.n))*np.sqrt(self.base)
            zfine=self.zrng.normal(size=(k*self.factor,self.n))*np.sqrt(self.base)
            self.a=fine.reshape(k,self.factor,2,self.n).sum(1)
            self.z=zfine.reshape(k,self.factor,self.n).sum(1)
            self.remaining-=k;self.at=0
        a,z=self.a[self.at],self.z[self.at];self.at+=1
        return a,z

def check_paths():
    n=3;total_fine=16416;seed=138
    fine=np.random.default_rng(seed).normal(size=(total_fine,2,n))*np.sqrt(.125)
    z=np.random.default_rng(seed^947).normal(size=(total_fine,n))*np.sqrt(.125)
    for factor in [1,2,4]:
        p=BrownianChunks(seed,.125*factor,total_fine//factor,n)
        pairs=[p.next() for _ in range(total_fine//factor)]
        np.testing.assert_array_equal(np.array([a for a,b in pairs]),fine.reshape(-1,factor,2,n).sum(1))
        np.testing.assert_array_equal(np.array([b for a,b in pairs]),z.reshape(-1,factor,n).sum(1))
    return {'base_ms':.125,'coarse_sum_exact':True,'cross_chunk_and_final_chunk_test':True}
