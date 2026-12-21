"""Replay the original script on identical inputs, without overwriting a signed table."""
from run import *
import shutil,re
def main():
    import review_tables as rt
    out=D/'feedback/replay'
    (out/'analysis').mkdir(parents=True,exist_ok=True)
    (out/'logs').mkdir(exist_ok=True)
    for p in [D/'results.csv',D/'by_scope.csv',*sorted((D/'logs').glob('*.json'))]:
        shutil.copyfile(p,out/p.relative_to(D))
        if p.suffix=='.json':shutil.copyfile(p.with_suffix('.csv'),out/'logs'/p.with_suffix('.csv').name)
    rt.D=out
    rt.table=lambda f,rs:table(out/f,rs)
    rt.main()
    items=[]
    for f in ['main.csv','by_rate_with_health.csv','validation/process.csv','analysis/actions.png','analysis/actions.pdf']:
        old=(D/f).read_bytes();new=(out/f).read_bytes()
        def normalize(b):return re.sub(rb'/CreationDate \(D:[^)]*\)',b'',b) if f.endswith('.pdf') else b
        same=normalize(old)==normalize(new)
        need(same,f)
        items.append(dict(file=f,original=sha(old),replay=sha(new),byte_equal=int(old==new),without_pdf_timestamp=int(same)))
    table('feedback/replay_checks.csv',items)
    return dict(files=len(items),original_script=hashfile('review_tables.py'))
