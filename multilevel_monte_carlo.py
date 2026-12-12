# AI adaptation of course Brownian_Bridge_simulation/Multi_Level_Monte_Carlo.m.
# Uses nested fine/coarse Brownian increments with independent samples per level,
# rather than the source's reused bridge paths. Includes S0 in the average as in source.
import numpy as np


def mlmc(n_samples=(200000,80000,8000,1000),M=4,seed=42,batch=2000):
    rng=np.random.default_rng(seed)
    S0,r,sigma,T,K=100.,.04,.3,1.,105.
    means=[]; variances=[]
    for level,n in enumerate(n_samples,1):
        steps=M**level; dt=T/steps; t=np.linspace(0,T,steps+1)
        chunks=[]
        for start in range(0,n,batch):
            k=min(batch,n-start)
            W=np.column_stack((np.zeros(k),np.cumsum(np.sqrt(dt)*rng.standard_normal((k,steps)),axis=1)))
            stocks=S0*np.exp((r-sigma**2/2)*t+sigma*W)
            fine=np.exp(-r*T)*np.maximum(stocks.mean(axis=1)-K,0.)
            if level>1:
                coarse=np.exp(-r*T)*np.maximum(stocks[:,::M].mean(axis=1)-K,0.)
                fine=fine-coarse
            chunks.append(fine)
        x=np.concatenate(chunks)
        means.append(x.mean()); variances.append(x.var(ddof=1)/n)
    price=sum(means); se=np.sqrt(sum(variances))
    return price,se,(price-3*se,price+3*se),means


if __name__ == '__main__':
    print('MLMC price, SE, 99.73% CI, level corrections:',mlmc())
