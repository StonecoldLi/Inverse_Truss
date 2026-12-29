"""Differentiable prepared-input update for fixed geometry, changing k, A or E.
The persisted graphnet.prepare keeps CV(EA) at column 14 after deleting two entries.
Recompute it as a function of k*length; holding this field fixed drops a real path.
"""
import torch
def with_stiffness(data,k):
    mask=data['emask']
    count=mask.sum(1)
    EA=k*data['ell']
    mean=EA.sum(1)/count
    var=((EA-mean[:,None]).square()*mask).sum(1)/count
    std=torch.where(var>0,var.clamp_min(1e-40).sqrt(),torch.zeros_like(var))
    cv=std/mean
    old=data['graph']
    return dict(data,k=k,graph=torch.cat((old[:,:14],cv,old[:,15:]),dim=1))
