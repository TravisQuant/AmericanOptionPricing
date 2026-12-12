# AI adaptation of course MATLAB binomial_model_hedging_and_pricing_American.m.
import numpy as np


def american_put(S0=100.,K=98.,u=1.1,d=.9,r=.05,steps=5):
    q=(1+r-d)/(u-d)
    if not 0<q<1: raise ValueError('Invalid risk-neutral probability')
    stock=S0*u**np.arange(steps,-1,-1)*d**np.arange(steps+1)
    values=np.maximum(K-stock,0.)
    delta=None
    for n in range(steps-1,-1,-1):
        if n==0:
            delta=(values[0]-values[1])/(S0*(u-d))
        stock=S0*u**np.arange(n,-1,-1)*d**np.arange(n+1)
        values=np.maximum(np.maximum(K-stock,0.),(q*values[:-1]+(1-q)*values[1:])/(1+r))
    return values[0],delta


if __name__ == '__main__':
    print('American put price, delta:',american_put())
