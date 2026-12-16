"""Blind and condition labels are protected at rest under the producing Windows identity."""
from batch02 import *
import ctypes, io
from ctypes import wintypes

class Blob(ctypes.Structure):
    _fields_=[("size",wintypes.DWORD),("data",ctypes.c_void_p)]

def transform(raw,seal):
    src=ctypes.create_string_buffer(raw)
    a,b=Blob(len(raw),ctypes.cast(src,ctypes.c_void_p)),Blob()
    api=ctypes.WinDLL("crypt32",use_last_error=True)
    fn=api.CryptProtectData if seal else api.CryptUnprotectData
    if not fn(ctypes.byref(a),None,None,None,None,1,ctypes.byref(b)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:return ctypes.string_at(b.data,b.size)
    finally:ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(b.data))

def pack(arrays):
    need(all(v.dtype.kind not in "O" and (v.dtype.kind not in "fc" or np.isfinite(v).all()) for v in arrays.values()),"invalid_archive")
    buf=io.BytesIO()
    np.savez_compressed(buf,**arrays)
    return buf.getvalue()
def load_raw(raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:return dict(z)
def write_arrays(path,arrays,secret):
    raw=pack(arrays)
    path=str(path)+(".dpapi" if secret else "")
    out=transform(raw,True) if secret else raw
    put(path,out)
    test=(ROOT/path).read_bytes()
    if secret:test=transform(test,False)
    need(test==raw,"archive_roundtrip")
    return dict(path=path,bytes=len(out),sha256=sha(path),plain_sha256=hashlib.sha256(raw).hexdigest(),
                protected=secret,fields=len(arrays))
def inspect_arrays(info,reason):
    need(reason in ("production_QC","final_score"),"restricted_reason")
    path=info["path"]
    need(sha(path)==info["sha256"],"digest:"+path)
    raw=(ROOT/path).read_bytes()
    if info["protected"]:
        event=dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),pid=os.getpid(),reason=reason,path=path,hash=info["sha256"])
        with (ROOT/"access.jsonl").open("a",encoding="utf8") as f:f.write(dumps(event)+"\n")
        raw=transform(raw,False)
    need(hashlib.sha256(raw).hexdigest()==info["plain_sha256"],"content")
    return load_raw(raw)
