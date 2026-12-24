import multiprocessing as mp
import numpy as np
import time
import pytest
from rolloutflow.transport import Transport, Batcher, Collector

@pytest.mark.parametrize("mode",["queue","batched","shared","native","adaptive",
                                 "sharded","native_sharded","per_actor"])
def test_all_transports(mode):
    t=Transport(mp.get_context("spawn"),mode,16,4,batch=4)
    collector=Collector(t)
    collector.start()
    try:
        b=Batcher(t)
        for i in range(10):
            b.add(np.array([time.monotonic(),0,i,i],dtype=np.float64))
        b.flush()
        deadline=time.monotonic()+3
        while t.ring.total()<10 and time.monotonic()<deadline:
            time.sleep(.01)
        assert t.ring.total()==10
        data=t.ring.sample(100,np.random.default_rng(0))
        assert np.all(data[:,2]==data[:,3])
        assert set(data[:,2])==set(range(10))
    finally:
        collector.close()
        if t.queue is not None: t.queue.close()
