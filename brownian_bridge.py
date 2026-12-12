# AI translation of Brownian_Bridge_simulation/simulate_Brownian_bridge.m.
import numpy as np


def simulate_brownian_bridge(t,a,b,rng=None):
    rng=np.random.default_rng() if rng is None else rng
    t=np.asarray(t,dtype=float)
    W=np.zeros(len(t)); W[0]=a; W[-1]=b
    for i in range(1,len(t)-1):
        m=W[i-1]+(t[i]-t[i-1])*(b-W[i-1])/(t[-1]-t[i-1])
        v=(t[-1]-t[i])*(t[i]-t[i-1])/(t[-1]-t[i-1])
        W[i]=m+np.sqrt(v)*rng.standard_normal()
    return W


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from pathlib import Path
    t=np.linspace(0,1,1001)
    plt.plot(t,simulate_brownian_bridge(t,0.,0.,np.random.default_rng(42)))
    plt.xlabel('Time'); plt.ylabel('Brownian bridge')
    plt.savefig(Path(__file__).with_name('brownian_bridge.png'),dpi=180,bbox_inches='tight')
