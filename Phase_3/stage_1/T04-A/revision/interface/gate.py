"""T04-A single-case observation boundary. Only NumPy is required."""
from typing import NamedTuple
import numpy as np


class View(NamedTuple):
    static: tuple = ()     # (difference, template), both whitened
    modal: tuple = ()      # same order, linear rather than nonlinear coefficient
    extra: tuple = ()      # one conditional innovation, independent of static


def _require(ok, field):
    if not ok:
        raise ValueError("observation contract: " + field)


def _f(x, shape, label):
    _require(type(x) is np.ndarray and x.dtype == np.float64 and x.shape == shape
             and np.isfinite(x).all(), label)
    return x


def _mask(x, shape, label, complete=True):
    _require(type(x) is np.ndarray and x.dtype == np.bool_ and x.shape == shape
             and (x.all() if complete else x.any()), label)
    return x


def _frozen(x):
    _require(np.isfinite(x).all(), 'whitened template')
    y = np.array(x, order='C', copy=True)
    y.flags.writeable = False
    return y


class ObservationGate:
    """Bind trusted physical design once. Calls accept a single flat packet.
    p is point count (one per Z/strain channel), m the number of members.
    Modal matrices use the original T04-A white frequency and shape coordinates.
    """
    def __init__(self, kind, m, p, *, Z=None, sigma=None, strain=None,
                 direction=None, freq=None, shape=None):
        _require(kind in ('z', 'c06', 'nominal', 'projected', 'repeat_shared',
                          'repeat_ind', 'strain', 'freq', 'shape', 'joint'), 'kind')
        _require(type(p) is int and type(m) is int and min(m, p) > 0, 'dimensions')
        self.kind, self.m, self.p = kind, m, p
        self._modes = kind in ('freq', 'shape', 'joint')
        self._z = kind not in ('freq', 'shape')
        self._repeat = kind in ('repeat_shared', 'repeat_ind')
        self._fields = set()
        self._freq = self._shape = None
        for present, data, label in (
            (self._z, Z, 'Z'), (self._z, sigma, 'sigma'),
            (kind == 'strain', strain, 'strain'), (kind == 'projected', direction, 'direction'),
            (kind in ('freq', 'joint'), freq, 'freq'), (kind in ('shape', 'joint'), shape, 'shape')):
            _require((data is not None) == present, 'design ' + label)
        if self._z:
            self._fields.update(('delta_mm', 'valid', 'sigma_mm', 'loads'))
            self.loads = (('C06', 'C06') if self._repeat else ('C06',) if kind == 'c06'
                          else ('C06', 'W+X'))
            n = 1 if self._repeat else len(self.loads)
            self._s = _frozen(_f(sigma, (n,), 'sigma'))
            _require((self._s > 0).all(), 'nonpositive sigma')
            _f(Z, (m, p, n), 'template')
            if self._repeat:
                shared = int(kind == 'repeat_shared')
                C = self._s[0]**2 * np.array([[2, shared], [shared, 2]])
                self._W = np.linalg.inv(np.linalg.cholesky(C))
                Z = np.repeat(Z, 2, axis=-1)
            elif kind == 'projected':
                self._u = _frozen(_f(direction, (p, 2), 'direction'))
                self._den = np.sum(self._u**2, axis=0)
                _require((self._den > 0).all(), 'null nuisance direction')
            t = self._white(Z).reshape(m, -1)
            if kind == 'strain':
                self._fields.update(('delta_microstrain', 'valid_strain', 'sigma_microstrain'))
                t = np.concatenate([t, (_f(strain, (m, p, 2), 'strain') /
                                       (np.sqrt(2.) * 5.)).reshape(m, -1)], axis=1)
            self._T = _frozen(t)
        if self._modes:
            self._fields.add('valid_modes')
            if freq is not None:
                self._fields.add('freq_white')
                self._freq = _frozen(_f(freq, (m, 6), 'frequency template'))
            if shape is not None:
                self._fields.add('shape_white')
                self._shape = _frozen(_f(shape, (m, 6*p), 'shape template'))

    def _white(self, a):
        if self._repeat:
            return a @ self._W.T
        if self.kind == 'projected':
            b = np.sum(a * self._u, axis=-2, keepdims=True) / self._den
            a = a - b * self._u
        return a / (self._s if self.kind == 'nominal' else np.sqrt(2.) * self._s)

    def __call__(self, packet, *, extension=None):
        """extension is trusted (physical slot, selected C06 column, shared flag).
        It carries no current or hidden observation. Omit unless a new reading is authorized.
        """
        required = self._fields
        if extension is not None:
            _require(self.kind == 'z' and type(extension) is tuple and len(extension) == 3,
                     'unsupported extension')
            required = required | {'extra_C06_mm', 'valid_extra'}
        _require(type(packet) is dict and all(type(k) is str for k in packet)
                 and packet.keys() == required, 'fields')
        static = modal = extra = ()
        p = self.p
        if self._z:
            loads = packet['loads']
            _require(type(loads) is tuple and all(type(k) is str for k in loads)
                     and loads == self.loads, 'load identity or order')
            dims = (p, len(self.loads))
            d = _f(packet['delta_mm'], dims, 'delta_mm')
            _mask(packet['valid'], dims, 'valid')
            s = _f(packet['sigma_mm'], self._s.shape, 'sigma_mm')
            _require(np.array_equal(s, self._s), 'unexpected noise')
            y = self._white(d).ravel()
            if self.kind == 'strain':
                _mask(packet['valid_strain'], (p, 2), 'valid_strain')
                sd = _f(packet['sigma_microstrain'], (2,), 'sigma_microstrain')
                _require((sd == 5.).all(), 'strain scale')
                e = _f(packet['delta_microstrain'], (p, 2), 'delta_microstrain')
                y = np.concatenate((y, (e / (np.sqrt(2.) * sd)).ravel()))
            _require(np.isfinite(y).all(), 'white Z')
            static = y, self._T
        if self._modes:
            use = _mask(packet['valid_modes'], (6,), 'valid_modes', False)
            yd, td = [], []
            for k, v, take in [('freq_white', self._freq, use),
                               ('shape_white', self._shape, np.repeat(use, p))]:
                if v is not None:
                    yd.append(_f(packet[k], take.shape, k)[take])
                    td.append(v[:, take])
            modal = np.concatenate(yd), np.concatenate(td, axis=1)
        if extension is not None:
            k, column, shared = extension
            _require(type(k) is int and k >= 0 and type(shared) is bool, 'extra location')
            _f(column, (self.m,), 'extra template')
            if k < p:
                _require(np.array_equal(column / (np.sqrt(2.)*s[0]), self._T[:, 2*k]),
                         'original point template mismatch')
            _require(not shared or k < p, 'shared baseline at a new point')
            _mask(packet['valid_extra'], (1,), 'extra unavailable')
            w = _f(packet['extra_C06_mm'], (1,), 'extra_C06_mm')[0]
            if shared:
                den = np.sqrt(1.5) * s[0]
                extra = (w - .5 * d[k, 0]) / den, .5 * column / den
            else:
                den = np.sqrt(2.) * s[0]
                extra = w / den, column / den
            _require(np.isfinite(extra[0]) and np.isfinite(extra[1]).all(), 'white extra')
        return View(static, modal, extra)
