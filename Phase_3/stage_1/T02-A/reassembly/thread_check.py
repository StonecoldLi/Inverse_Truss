"""Replicate the unchanged check after warming up MKL and OpenMP for both readbacks."""
import os,sys,runpy
from pathlib import Path
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import threadpoolctl
np.eye(256) @ np.eye(256)
pools = threadpoolctl.threadpool_info()
if not {'blas','openmp'} <= {q['user_api'] for q in pools} or not all(q['num_threads']==1 for q in pools):
    raise RuntimeError(pools)
d = Path(__file__).resolve().parent
if len(sys.argv)!=2:
    raise ValueError('Specify a new replay folder name')
sys.argv=[str(d/'reassemble.py'),'--replay',sys.argv[1]]
runpy.run_path(sys.argv[0],run_name='__main__')
