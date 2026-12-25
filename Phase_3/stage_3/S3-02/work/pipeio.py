"""Typed in-memory packets. No deserializer for objects or executable payloads."""
import numpy as np
import hashlib, json, struct

def send(stream,meta,**arrays):
    raw = {k:np.ascontiguousarray(v) for k,v in arrays.items()}
    if any(a.dtype.hasobject for a in raw.values()):
        raise ValueError('object field')
    header = json.dumps([meta,[(k,a.dtype.str,a.shape) for k,a in raw.items()]],
                        allow_nan=False,separators=(',',':')).encode()
    h = hashlib.sha256(header)
    stream.write(struct.pack('<Q',len(header)))
    stream.write(header)
    for a in raw.values():
        b = memoryview(a).cast('B')
        h.update(b)
        stream.write(b)
    stream.flush()
    return h.hexdigest()

def receive(stream):
    size = stream.read(8)
    if not size:
        raise EOFError('pipe closed')
    header = stream.read(struct.unpack('<Q',size)[0])
    meta, fields = json.loads(header)
    h = hashlib.sha256(header)
    arrays = {}
    for k,dtype,shape in fields:
        dt = np.dtype(dtype)
        if dt.hasobject:
            raise ValueError('object field')
        data = stream.read(int(np.prod(shape))*dt.itemsize)
        h.update(data)
        arrays[k] = np.frombuffer(data,dt).reshape(shape)
    return meta,arrays,h.hexdigest()
