# AI-created visualization runner for the adapted American put solver.
from pathlib import Path
import matplotlib.pyplot as plt
from american_put import american_put

if __name__ == '__main__':
    price,t,boundary=american_put()
    plt.plot(t,boundary)
    plt.xlabel('Time to maturity (years)'); plt.ylabel('Exercise boundary')
    plt.title('American put optimal exercise boundary'); plt.grid(True)
    plt.savefig(Path(__file__).with_name('exercise_boundary.png'),dpi=180,bbox_inches='tight')
    print('American put price:',price)
