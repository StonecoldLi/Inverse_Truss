"""Portable training/development view. No dependency on the production or scoring code."""
import json, hashlib, sys, os, io, re
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def guard():
    """In a dedicated Python learning process, block direct filesystem opens into sibling 02 archives."""
    restricted={os.path.normcase(str(HERE.parent/k)) for k in ("sealed","audit","apdl","attempts","geometries")}
    def check(event, args):
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        key=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if any(key==p or key.startswith(p+os.sep) for p in restricted):
            raise PermissionError("outside learning view")
    sys.addaudithook(check)

class Library:
    def __init__(self,role,*,small=False,n=None):
        if role not in ("train","dev"):raise PermissionError("unknown learning role")
        if n is not None and (role!="train" or small or n not in (25,50,100,130)):raise ValueError("cohort")
        name="small" if small else ("n"+str(n) if n in (25,50,100) else "catalog")
        self.folder=HERE/role
        self.items=json.loads((self.folder/(name+".json")).read_bytes())
        self.role=role
        self.tags=tuple(self.items)
        if len(self.tags)!= ({"train":87,"dev":12}[role] if small else n or {"train":130,"dev":30}[role]):
            raise ValueError("parent_count")
        for t,p in self.items.items():
            if not re.fullmatch(role+r"_(F1|C1|C2)_S[1-5]_\d\d",t) or p["tag"]!=t or p["role"]!=role:
                raise ValueError("wrong_group")
            if small and p["scale"] not in ("S1","S2"):raise ValueError("small_scope")
            if n and p["rank"]>n:raise ValueError("nested_scope")
    def _load(self,tag,label):
        if tag not in self.items:raise PermissionError("outside cohort")
        path=self.folder/tag/("main_y.npz" if label else "main_x.npz")
        if not path.resolve().is_relative_to(self.folder):raise PermissionError("path")
        b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=self.items[tag]["labels_sha" if label else "inputs_sha"]:
            raise ValueError("archive_digest")
        with np.load(io.BytesIO(b),allow_pickle=False) as f:return dict(f)
    def inputs(self,tag):
        return self._load(tag,False)
    def targets(self,tag):
        return self._load(tag,True)

if __name__=="__main__":
    guard()
    a,b=Library("train"),Library("dev")
    assert len(Library("train",small=True).tags)==87 and len(Library("dev",small=True).tags)==12
    sets=[set(Library("train",n=i).tags) for i in (25,50,100,130)]
    assert sets[0]<sets[1]<sets[2]<sets[3]
    for lib in (a,b):
        tag=lib.tags[0]
        x,y=lib.inputs(tag),lib.targets(tag)
        assert len(y)==153 and all(k+"_F" in x and all(k+"_"+q in y for q in ("u","N","R")) for k in lib.items[tag]["slots"])
        print(lib.role,len(lib.tags),tag,x["H__direct_combo__C06_F"].shape,y["H__direct_combo__C06_u"].shape)
    for fn in (lambda:Library("test"),lambda:a.targets(b.tags[0]),lambda:b.inputs(a.tags[0]),
               lambda:Library("train",n=25).inputs(next(iter(sets[1]-sets[0]))),
               lambda:(HERE.parent/"sealed"/"test"/"sentinel").read_bytes()):
        try: fn()
        except PermissionError:continue
        raise AssertionError("scope leak")
    print("learning subsets checked, five invalid accesses blocked")
