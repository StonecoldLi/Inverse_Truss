"""Exercise 03 functions as written, with no checkpoints or response inputs."""
from collections import Counter
import warnings
import numpy as np
import model03
from view02 import GEOM
from inputs05 import TARGET, need


def global_probe(x):
    # Numeric zero-span errors are made explicit. Keep native empty-set warnings for T3.
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            mode = 'raise' if x['span_m'][1]==0 else 'warn'
            with np.errstate(invalid=mode,divide=mode):
                model03.graph({k:x[k] for k in GEOM})
    except (FloatingPointError,ValueError) as err:
        if not x['span_m'][1]:
            need(isinstance(err,FloatingPointError) and 'divide' in str(err),err)
        else:
            need('zero-size array' in str(err),err)
        return type(err).__name__+' '+str(err),' | '.join(str(w.message) for w in caught)
    raise ValueError('unexpected graph success, re-evaluate applicability')


def local_probe(x):
    # No gate substitution. These banks are the raw inputs to a readout, never predictions.
    banks = model03.features({k:x[k] for k in GEOM},x['F'])
    sizes = (len(x['free']),len(x['member_ids']),len(x['fixed']))
    for v,n in zip(banks,sizes,strict=True):
        need(v.shape==(len(x['keys']),n,16) and np.isfinite(v).all(), 'local features')
    return dict(zip(('u','N','R'),banks))


def probe(data):
    rows, features = [], {}
    for tag,group in data.items():
        x = group['base']
        error, warning = global_probe(x)
        features[tag] = {state:local_probe(v) for state,v in group.items()}
        p = x['xyz_m']
        Lx,Ly,Lz = x['span_m']
        pos = 2*(p-p.min(0))/np.maximum(x['span_m'],1.e-9)-1
        roles = x['member_role']
        top = np.unique(x['connectivity'][roles=='upper_chord'])
        bottom = np.unique(x['connectivity'][roles=='lower_chord'])
        sx,sy,sz = x['fixed_xyz'].sum(0)
        flags = (sz==4,sx==1,sz>4 and sx>1)
        k = x['EA_over_L_Npm']
        idx = np.flatnonzero(x['member_ids']==TARGET[tag]).item()
        need(len(top)==(2 if tag=='P5' else 0) and flags==(False,True,False),tag)
        rows.append(dict(case=tag,nodes=len(p),bars=len(roles),free=len(x['free']),
                         fixed=len(x['fixed']),fixed_X=sx,fixed_Y=sy,fixed_Z=sz,
                         support='321' if tag=='T3' else 'XZ_pin_roller_lock_Y',
                         kind_bits=''.join(str(int(b)) for b in flags),
                         kind_prefactor=.12 if flags[0] else .016,
                         roles=' | '.join(f'{r}={c}' for r,c in Counter(roles).items()),
                         upper_nodes=len(top),lower_nodes=len(bottom),implicit_non_top=len(p)-len(top),
                         X_m=Lx,Y_m=Ly,Z_m=Lz,Lref_m=x['Lref_m'],global_L_m=max(Lx,Ly),
                         P_N=2000*len(p),mean_EA_N=np.mean(x['E_Pa']*x['area_m2']),
                         mean_L_m=x['length_m'].mean(),mean_k_Npm=k.mean(),
                         k_ratio_min=k.min()/k.mean(),k_ratio_max=k.max()/k.mean(),
                         local_y_min=pos[:,1].min(),local_y_max=pos[:,1].max(),
                         area_bar=TARGET[tag],A0_m2=x['area_m2'][idx],A1_m2=group['area']['area_m2'][idx],
                         graph_error=error,graph_warnings=warning,global_basis='not_applicable',
                         local_features='finite_only',local_gate='not_applicable',B11='not_applicable'))
    return rows,features
