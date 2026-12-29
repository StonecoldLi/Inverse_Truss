"""Compact trial ledger for corrected interpolation. Keep exact dot products.
A zero-based row key is used only for internal indexing. Labels are original member ids.
"""
from pathlib import Path
import numpy as np
def dump(directory,name,ids,j,k,d,r,m,i,pred,true,basis,hit):
    dest=Path(directory)/'linear_trials';dest.mkdir(exist_ok=True)
    actions,hard,dec,l,h,l0,h0=pred
    # Shape: [n_screened, n_policies, n_held_loads]. A non-alarm always proposes zero.
    keys=['hard','mean','median','guard','keep0']
    idx=np.asarray(ids)
    np.savez_compressed(dest/(name+'.npz'),ids=idx.astype(int),target_index=j.astype('i4'),mechanism=k.astype('i1'),
        d_index=d.astype('i1'),r_index=r.astype('i1'),screened_row=m.astype('i4'),tested_index=i.astype('i4'),
        hit3=hit.astype('i1'),actions=np.stack([actions[t]for t in keys],axis=1),policies=np.array(keys),
        hard_code=hard.astype('i1'),selective_code=dec.astype('i1'),bounds=np.stack([l,h,l0,h0],axis=1),
        held_truth_mm=true,units=np.array(['um','N']),norm2=np.stack([a for a,b in basis],axis=1),
        cross=np.stack([b for a,b in basis],axis=1))

