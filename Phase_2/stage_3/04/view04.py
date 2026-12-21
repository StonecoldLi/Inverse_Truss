"""Stand-alone data access. The model receives arrays only. Keep routing metadata outside features."""
from pathlib import Path
import numpy as np
import json,hashlib,io
HERE=Path(__file__).resolve().parent/'views'
GEOM=('xyz_m','connectivity','member_role','length_m','E_Pa','area_m2','fixed','free')
FEATURES=GEOM+('F',)
IDS=('node_ids','member_ids')
TARGETS=('u','N','R')
def allow(test):
    if not test:raise PermissionError('outside approved 04 view')
def fields(a,allowed):
    allow(len(a)==len(set(a)) and set(a)==set(allowed))

HPLUS=('D','Lr','W+X','W-X','W+Y','W-Y','S_half','S_full')+tuple(f'C{i:02d}' for i in range(1,31))+(
    'S300','S400','S600','S700','W150','W250','W350','W450','L_patch_1','L_patch_2','L_point_1','L_point_2')

class View:
    def __init__(self,mode):
        allow(mode=='train')
        self.mode=mode
        root=HERE/mode
        self.root=root
        self._cat=json.loads((root/'catalog.json').read_bytes())
        self.tags=tuple(self._cat)
        allow(len(self.tags)==130)
        for t,r in self._cat.items():
            allow(t==Path(t).name and t.startswith('train_' if mode=='train' else 'dev_'))
            fields(r,['keys','inputs','targets','ids'])
            keys=r['keys']
            allow(keys==list(HPLUS))
    def keys(self,t):
        allow(t in self.tags)
        return tuple(self._cat[t]['keys'])
    def _file(self,t,part):
        allow(t in self.tags and part in ('inputs','targets','ids'))
        p=self.root/t/(part+'.npz')
        allow(p.resolve().is_relative_to(self.root.resolve()))
        data=p.read_bytes()
        allow(hashlib.sha256(data).hexdigest()==self._cat[t][part])
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            fields(z.files,dict(inputs=FEATURES,targets=TARGETS,ids=IDS)[part])
            return dict(z)
    def ids(self,t):return self._file(t,'ids')
    def _subset(self,t,part,keys):
        full=self.keys(t)
        if keys is None:keys=full
        keys=tuple(keys)
        allow(len(keys)>0 and len(set(keys))==len(keys) and set(keys)<=set(full))
        rows=[full.index(k) for k in keys]
        a=self._file(t,part)
        for k in (('F',) if part=='inputs' else TARGETS):a[k]=a[k][rows]
        return a
    def inputs(self,t,keys=None):return self._subset(t,'inputs',keys)
    def targets(self,t,keys=None):return self._subset(t,'targets',keys)

