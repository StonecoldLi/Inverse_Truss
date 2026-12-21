"""Additional repeat with explicit numerical comparison to the initial results."""
import json, csv, io, os, contextlib, runpy, hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
save=hashlib.sha256((D/"compare.py").read_bytes()).hexdigest()
with contextlib.redirect_stdout(io.StringIO()) as buf:
    run=runpy.run_path(str(D/"replay.py"),run_name="compare")
doc=json.loads(buf.getvalue())
doc.update(command="python -I -B compare.py",compare_sha256=save)
g=run["g"]
def compare(file,rows,n,fields,flags):
    a=list(csv.DictReader((D/file).read_bytes().decode("utf-8-sig").splitlines()))
    assert len(a)==len(rows)
    names=list(a[0])
    b=[dict(zip(names,map(str,r))) for r in rows]
    assert all(all(u[k]==v[k] for k in names[:n]) for u,v in zip(a,b))
    doc["confirmation"][file].update(
        rows=len(rows),keys=names[:n],
        max_abs_difference={k:max(abs(float(u[k])-float(v[k])) for u,v in zip(a,b)) for k in fields.split()},
        differing_keys={k:["/".join(u[nm] for nm in names[:n]) for u,v in zip(a,b) if u[k]!=v[k]] for k in flags.split()})
compare("states.csv",g["physical"],4,"Hz MAC oriented_dot delta_shape","H_order below_0.99")
compare("modes.csv",g["shapes"],4,"oriented_unit_Z mass_normalized_Z","")
compare("witness.csv",g["probes"],2,"Hz gap","cluster")
compare("derivatives.csv",g["derivatives"],4,"df_Hz dy_norm df_fine proj_fine dy_fine",
        "df_pass proj_pass dy_pass df_strict proj_strict dy_strict")
doc["access"]=g["events"]
print(json.dumps(doc,indent=2))
