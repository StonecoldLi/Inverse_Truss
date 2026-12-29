"""NVRTC helper for the optional scalar-channel layout scan."""
from pathlib import Path
import os,ctypes as ct
from ctypes import byref,c_void_p,c_int,c_char_p,c_double,c_size_t
from functools import lru_cache
import torch
def success(code,name):
 if code:raise RuntimeError(name+' status '+str(code))
@lru_cache(maxsize=1)
def kernel(name):
 rt=Path(torch.__file__).resolve().parent/'lib'
 if os.name=='nt':
  files=[f for f in rt.glob('nvrtc64_*.dll')]
  assert len(files)>0,'NVRTC library missing. P3_DEVICE=cpu uses NumPy.'
  compiler=ct.CDLL(str(files[0]));cuda=ct.WinDLL('nvcuda.dll')
 else:
  compiler=ct.CDLL('libnvrtc.so');cuda=ct.CDLL('libcuda.so.1')
 src=(Path(__file__).parent/'channel.cu').read_bytes()
 program=c_void_p()
 success(compiler.nvrtcCreateProgram(byref(program),src,b'channel.cu',0,None,None),'create')
 arch=torch.cuda.get_device_capability()
 options=[('--gpu-architecture=compute_%d%d'%arch).encode(),b'--std=c++14',b'--fmad=false']
 opts=(c_char_p*len(options))(*options)
 result=compiler.nvrtcCompileProgram(program,len(options),opts)
 if result:
  size=c_size_t();compiler.nvrtcGetProgramLogSize(program,byref(size))
  log=ct.create_string_buffer(size.value);compiler.nvrtcGetProgramLog(program,log)
  raise RuntimeError(log.value.decode(errors='replace'))
 size=c_size_t()
 success(compiler.nvrtcGetPTXSize(program,byref(size)),'PTX size')
 code=ct.create_string_buffer(size.value)
 success(compiler.nvrtcGetPTX(program,code),'PTX');compiler.nvrtcDestroyProgram(byref(program))
 module=c_void_p();func=c_void_p()
 success(cuda.cuModuleLoadData(byref(module),code),'load')
 success(cuda.cuModuleGetFunction(byref(func),module,name.encode('ascii')),'find')
 return cuda,module,func
def dispatch(name,args,vals,n):
 cuda,module,func=kernel(name)
 assert n<2147483647
 assert all(q.is_cuda and q.is_contiguous() for q in args)
 params=[c_void_p(q.data_ptr())for q in args]+[c_int(i)for i in vals]
 pointers=(c_void_p*len(params))(*[ct.addressof(q)for q in params])
 success(cuda.cuLaunchKernel(func,(n+127)//128,1,1,128,1,1,0,c_void_p(torch.cuda.current_stream().cuda_stream),pointers,None),'scan')
def scan(a,b,t):
 r,c=a.shape[1],b.shape[1];n=r*c
 assert all(q.dtype==torch.float64 for q in [a,b,t]) and a.shape[0]==b.shape[0]==t.shape[0]==75
 out=torch.empty((r,c),dtype=a.dtype,device=a.device)
 dispatch('scan_channel',[a,b,t,out],[r,c,75,520,40],n)
 return out
