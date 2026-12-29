"""Optional NVRTC accelerator, local arithmetic only. The same three-member response runs in NumPy on CPU."""
from pathlib import Path
import os,ctypes as ct
from ctypes import byref,c_void_p,c_int,c_char_p,c_double,c_size_t
from functools import lru_cache
import torch
def success(code,name):
 if code:raise RuntimeError(name+' status '+str(code))
@lru_cache(maxsize=1)
def kernel():
 rt=Path(torch.__file__).resolve().parent/'lib'
 if os.name=='nt':
  files=[f for f in rt.glob('nvrtc64_*.dll')]
  assert len(files)>0,'NVRTC library missing. P3_DEVICE=cpu uses NumPy.'
  compiler=ct.CDLL(str(files[0]));cuda=ct.WinDLL('nvcuda.dll')
 else:
  compiler=ct.CDLL('libnvrtc.so');cuda=ct.CDLL('libcuda.so.1')
 src=(Path(__file__).parent/'triple.cu').read_bytes()
 program=c_void_p()
 success(compiler.nvrtcCreateProgram(byref(program),src,b'triple.cu',0,None,None),'create')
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
 success(cuda.cuModuleGetFunction(byref(func),module,b'triple_fit'),'find')
 return cuda,module,func
def run(y,data,loops):
 cuda,module,func=kernel()
 n=data.shape[1];m=y.shape[1];nn=y.shape[0]*n
 assert data.shape[0]==49 and nn<2147483647
 out=torch.empty((y.shape[0],n),dtype=torch.float64,device=y.device)
 arr=y,data,out
 assert all(x.dtype==torch.float64 and x.is_cuda and x.is_contiguous()for x in arr)
 params=[c_void_p(t.data_ptr())for t in arr]+[c_int(i)for i in (nn,n,m,loops)]
 pointers=(c_void_p*len(params))(*[ct.addressof(q)for q in params])
 stream=c_void_p(torch.cuda.current_stream().cuda_stream)
 success(cuda.cuLaunchKernel(func,(nn+127)//128,1,1,128,1,1,0,stream,pointers,None),'conditional profile')
 return out
