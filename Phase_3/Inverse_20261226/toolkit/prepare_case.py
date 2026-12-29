"""Build a new case, without any held loads or labels, from the accompanying handoff package.
python prepare_case.py G25 XYZ35 --dest case_new
python prepare_case.py G100 C --dest case_truss
"""
import argparse,shutil
from inverse import read,check,csv_in,reading_count,fingerprint,Path

def prepare(root,g,method,dest):
    g=str(int(str(g).upper().removeprefix('G')))
    variants=method in ('V','S','C')
    path=root/('individual_designs.csv' if variants else 'designs.csv')
    match=[u for u in csv_in(path) if u['g']==g and u['arm' if variants else 'design']==method]
    check(len(match)==1,'structure or preset not in index')
    u=match[0];folder=root/u['folder']
    check(root.resolve() in folder.resolve().parents,'invalid model folder')
    mp=root/'models'/('G'+g)/'model.json';m=read(mp)
    page=folder/'readings_template.csv';cp=folder/'calibration.json'
    a=read(cp);rows=csv_in(page)
    check(fingerprint(m,rows)==a['fingerprint']==u['fingerprint'],'index, template and model must agree')
    check(all(not v['healthy'] and not v['current'] for v in rows) and reading_count(rows)==int(u['raw']),'unexpected input data')
    check(not dest.exists(),'choose a new case folder')
    dest.mkdir(parents=True)
    shutil.copyfile(mp,dest/'model.json')
    shutil.copyfile(cp,dest/'calibration.json')
    if (folder/'raw_template.csv').exists():
        shutil.copyfile(folder/'raw_template.csv',dest/'raw.csv')
        print('Fill only value in raw.csv. Then use average_frames.py to create readings.csv.')
    else:
        shutil.copyfile(page,dest/'readings.csv')
        print('Fill healthy and current in readings.csv.')
    print('G'+g,method,'stations',u['stations'],'raw scalars',u['raw'],'scope',a['scope'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('graph');p.add_argument('preset');p.add_argument('--handoff',type=Path,default=Path(__file__).resolve().parents[1]/'handoff')
    p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args();prepare(a.handoff,a.graph,a.preset,a.dest)
