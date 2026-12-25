"""Calibration process: only independent frozen healthy score columns via stdin."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scorer import calibrate
def restrict(event,args):
    if event in ('open','os.scandir','os.listdir','subprocess.Popen','socket.connect'):
        raise PermissionError(event)
if __name__=='__main__':
    sys.addaudithook(restrict)
    z=json.load(sys.stdin)
    if len(z)!=15 or sorted(map(len,z))!=[30]*9+[90]*6:
        raise ValueError('incomplete score columns')
    print(json.dumps([calibrate(y) for y in z],allow_nan=False))
