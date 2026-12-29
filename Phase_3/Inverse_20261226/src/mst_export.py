"""Copy just the issued MST reference sample tables and input decks for local reassembly."""
from base import *
import shutil
src=P.parent/'Phase_1/MST_ref_data_v2'
dest=OUT/'software_cases/mst'
old=readj(OUT/'handoff/mst_sources.json')
check={}
for dr in ('01_gable_grid','02_l_saddle','03_box_truss'):
    (dest/dr).mkdir(parents=True,exist_ok=False)
    for file in ['input.log','displacements.csv','member_forces.csv','support_reactions.csv']:
        k=dr+'/'+file
        check[k]=sha(src/k)
        if file!='support_reactions.csv':assert check[k]==old[k]
        shutil.copyfile(src/k,dest/k)
        assert sha(dest/k)==check[k]
dump(dest/'source_files.json',check)
print('issued MST files',len(check))

