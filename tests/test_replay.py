import multiprocessing as mp
import time
import numpy as np
import pytest
from rolloutflow.replay import ReplayRing

def writer(ring, actor):
    for i in range(100):
        row=np.array([[time.monotonic(),0,actor*100+i,actor*100+i,actor*100+i]])
        ring.insert(row)

@pytest.mark.parametrize("native",[False,True])
def test_wrap_and_oversized(native):
    ring=ReplayRing(mp.get_context("spawn"),4,4,native)
    rows=np.zeros((7,4))
    rows[:,0]=time.monotonic()
    rows[:,2]=np.arange(7)
    ring.insert(rows)
    assert ring.total()==7 and ring.size()==4
    assert set(ring.view()[:,2])=={3,4,5,6}
    ring.insert(rows[:2])
    assert set(ring.view()[:,2])=={0,1,5,6}
    sample=ring.sample(100,np.random.default_rng(3))
    assert set(sample[:,2])=={0,1,5,6}
    assert ring.size()==4
    sample[:]=0
    assert set(ring.view()[:,2])=={0,1,5,6}

@pytest.mark.parametrize("native",[False,True])
def test_concurrent_writes_and_reads(native):
    ctx=mp.get_context("spawn")
    ring=ReplayRing(ctx,32,5,native)
    procs=[ctx.Process(target=writer,args=(ring,i)) for i in range(4)]
    for p in procs: p.start()
    rng=np.random.default_rng(1)
    try:
        while any(p.is_alive() for p in procs):
            if ring.size():
                data=ring.sample(32,rng)
                assert np.all(data[:,2]==data[:,3])
                assert np.all(data[:,3]==data[:,4])
            time.sleep(.001)
    finally:
        for p in procs: p.join(timeout=10)
    assert all(p.exitcode==0 for p in procs)
    assert ring.total()==400
    assert len(set(ring.view()[:,2]))==32

def test_empty():
    ring=ReplayRing(mp.get_context("spawn"),4,4)
    with pytest.raises(ValueError): ring.sample(1,np.random.default_rng())

def test_snapshot_restore():
    ctx=mp.get_context("spawn")
    ring=ReplayRing(ctx,4,4)
    rows=np.zeros((3,4))
    rows[:,0]=time.monotonic()
    rows[:,2]=[4,5,6]
    ring.insert(rows)
    restored=ReplayRing(ctx,4,4)
    restored.restore(ring.snapshot())
    assert restored.total()==3
    assert set(restored.sample(50,np.random.default_rng(4))[:,2])=={4,5,6}
