"""Launch helpers from Phase_2/stage_4_followup/05_software/mapdl_cross.py. Only used with --execute."""
from common import *
import contextlib,subprocess,ctypes
EXE=Path('D:/Program Files/ANSYS Inc/v212/ansys/bin/winx64/ANSYS212.exe')
HASH='6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad'
def _target(drive):
    buf=ctypes.create_unicode_buffer(32768)
    return buf.value if ctypes.windll.kernel32.QueryDosDeviceW(drive,buf,len(buf)) else ''
@contextlib.contextmanager
def mapped(folder):
    assert folder.resolve().parent==OUT.resolve()
    letter=next(chr(i)+':' for i in range(90,69,-1) if not _target(chr(i)+':'))
    def subst(arg):
        subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/subst.exe'),letter,arg],
            check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(folder.parent.resolve()));target=_target(letter)
    try:
        cwd=Path(letter+'/')/folder.name
        assert target and cwd.samefile(folder)
        yield cwd
    finally:
        if _target(letter)==target and target:subst('/D')
def launch(f,job,deck,execute):
    cmd=[str(EXE),'-b','-smp','-np','1','-j',job,'-i','input.dat','-o','solve.out']
    if not (f/'receipt.json').exists():
        if not execute:raise FileNotFoundError(f/'receipt.json')
        assert sha(EXE)==HASH
        f.mkdir(parents=True,exist_ok=False)
        (f/'input.dat').write_bytes(deck)
        with mapped(f) as cwd,(f/'launcher.log').open('xb') as log:
            t=time.perf_counter()
            proc=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TEMP=str(cwd),TMP=str(cwd),ANSYS_LOCK='ON'),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
            dump(f/'receipt.json',dict(job=job,command=cmd,seconds=time.perf_counter()-t,exit=proc.returncode,
                 exe=HASH,deck=sha(f/'input.dat'),log=sha(f/'solve.out') if (f/'solve.out').exists() else 'missing'))
    r=jread(f/'receipt.json')
    assert r['exit']==0 and r['deck']==hashlib.sha256(deck).hexdigest()==sha(f/'input.dat')
    assert r['exe']==HASH and r['command']==cmd and r['log']==sha(f/'solve.out')
    text=(f/'solve.out').read_text('latin1')
    assert '*** ERROR ***' not in text and '*** FATAL ***' not in text and '2021 R2' in text
    return r,text
