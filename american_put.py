# AI adaptation of course check_American_options_Black_Scholes.py.
# Uses the American exercise payoff at S=0 and returns the projected value.
import numpy as np


def american_put(S0=100.,K=100.,T=.5,r=.05,sigma=.3,N=200,M=10000,S_max=300.):
    s=np.linspace(0,S_max,N+1)
    ds=S_max/N
    x=s[1:-1]
    M=max(M,int(np.ceil(T*(sigma**2*(N-1)**2+r)))+1)
    dt=T/M
    a=dt*(.5*sigma**2*x*x/ds**2-r*x/(2*ds))
    b=1-dt*(sigma**2*x*x/ds**2+r)
    c=dt*(.5*sigma**2*x*x/ds**2+r*x/(2*ds))
    payoff=np.maximum(K-s,0.)
    f=payoff.copy()
    boundary=np.zeros(M+1); boundary[0]=K
    for j in range(M):
        continuation=a*f[:-2]+b*f[1:-1]+c*f[2:]
        exercise=(payoff[1:-1]>0)&(payoff[1:-1]>=continuation)
        boundary[j+1]=max(s[1:-1][exercise],default=0.)
        f[1:-1]=np.maximum(payoff[1:-1],continuation)
        f[0],f[-1]=K,0.
    return np.interp(S0,s,f),np.linspace(0,T,M+1),boundary


if __name__ == '__main__':
    print('American put price:',american_put()[0])
