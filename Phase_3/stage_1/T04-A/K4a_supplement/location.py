"""Resolve trusted acquisition metadata before invoking the existing single-example gate."""
import numpy as np

class LocatedZ:
    """Identity is the nominal physical point (x,y,z metres), Z axis, mm, and load.
    No model features or case identifiers are added. Exact design coordinates only.
    """
    def __init__(self,coordinates,gate):
        if gate.kind!='z' or not isinstance(coordinates,np.ndarray) or coordinates.shape!=(gate.p,3):
            raise ValueError('expected a p by 3 nominal layout and the two-load Z gate')
        if coordinates.dtype!=np.float64 or not np.isfinite(coordinates).all():
            raise ValueError('nominal geometry')
        self.keys=tuple(map(tuple,coordinates))
        if len(set(self.keys))!=gate.p:raise ValueError('ambiguous physical location')
        self.gate=gate
    def __call__(self,packet,*,coordinates,axis,units):
        if type(packet) is not dict or any(type(k) is not str for k in packet) or set(packet)!={'delta_mm','valid','sigma_mm','loads'}:
            raise ValueError('unexpected observation fields')
        p=self.gate.p
        if type(axis) is not str or type(units) is not str or axis!='Z' or units!='mm':raise ValueError('direction or unit')
        if type(coordinates) is not np.ndarray or coordinates.shape!=(p,3) or coordinates.dtype!=np.float64 or not np.isfinite(coordinates).all():
            raise ValueError('acquisition geometry')
        slots={tuple(x):i for i,x in enumerate(coordinates)}
        if slots.keys()!=set(self.keys):raise ValueError('missing, duplicate or unrelated sensor')
        j=[slots[x] for x in self.keys]
        z=packet.copy()
        for k in ('delta_mm','valid'):
            if type(z[k]) is not np.ndarray or z[k].shape!=(p,2):raise ValueError('point axis')
            z[k]=z[k][j]
        return self.gate(z).static
