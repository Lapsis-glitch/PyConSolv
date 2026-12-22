"""Pilot for numerical parity, throughput and disk estimates only."""
from m15_reference import VacuumDiol, base, minimize
from m2_optimizer import relax
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np


def batch(seed):
    s = VacuumDiol(8)
    x = base(s)
    rng = np.random.default_rng(seed)
    calls = 0
    for i in range(40):
        y = s.rotate(x, rng.uniform(-np.pi,np.pi,len(s.q)))
        r = relax(s,y)
        if i<3:
            old = minimize(s,y)
            assert old.reason==r.reason and old.gradients==r.gradients
            np.testing.assert_array_equal(old.x,r.x)
        calls += r.gradients
    return calls


if __name__=='__main__':
    t = perf_counter()
    with ProcessPoolExecutor(24) as pool:
        g = sum(pool.map(batch, range(17200,17296)))
    dt = perf_counter()-t
    print('pilot attempts 3840; parity checks 288; calls',g,'seconds',dt,
          'calls/s',g/dt,'projected minutes',400e6*dt/g/60,
          'raw GB estimate',400e6/g*3840*1850/1e9)
