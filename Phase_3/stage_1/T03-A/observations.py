"""Strict public feature contract. Traceable to seed-11 paired observations."""
from common import load, need
import numpy as np
FIELDS={'delta_mm','valid','sigma_mm'}

def check(y,p,nominal=None):
    need(set(y)==FIELDS,'only delta_mm, valid, sigma_mm are permitted')
    a,w,s=y['delta_mm'],y['valid'],y['sigma_mm']
    need(a.dtype==np.float64 and a.ndim==3 and a.shape==(len(a),p,2) and len(a)>0 and np.isfinite(a).all(),'delta')
    need(w.dtype==bool and w.shape==a.shape and w.all(),'double mask intersection')
    need(s.dtype==np.float64 and s.shape==(len(a),2) and np.isfinite(s).all() and (s>=.01).all(),'sigma')
    if nominal is not None:need(np.all((s==.01).all(1)|(s==nominal).all(1)),'unknown scales')
    return y

def inference(g,x):
    return check(load('replay/'+g+'.npz'),len(x['pick']),x['sigma'])

def fitting(g,x):
    need(len(g)==2 and g.isdigit() and int(g)<25,'training graphs only')
    y=check(load('fit_delta/'+g+'.npz'),len(x['pick']),x['sigma'])
    control=check(load('clean_delta/'+g+'.npz'),len(x['pick']),x['sigma'])
    t=load('targets/'+g+'.npz')
    need(set(t)=={'ix','i','d','clean_ix','clean_i','clean_d'} and np.array_equal(t['ix'],np.arange(80)) and
        np.array_equal(t['clean_ix'],[80]) and t['d'].shape==t['i'].shape==(80,) and sum(t['i']<0)==8,'supervision')
    need(len(y['valid'])==80 and len(control['valid'])==1 and np.all(y['sigma_mm']==x['sigma']) and
         np.all(control['sigma_mm']==x['sigma']),'fit layout')
    # Retain historical indices for diagnostics. The optimizer uses only t['ix'].
    return {k:np.concatenate([y[k],control[k]]) for k in FIELDS},t

def standard(y):
    return y['delta_mm']/(np.sqrt(2)*y['sigma_mm'][:,None,:])
