"""Post-score build commands. Only text, tables and local HTML, no model callbacks."""
from driver import *
def build(verify):
    if not verify and args and args[0]=='bound':
        from verify_bound import reassess
        return reassess()
    if not verify and args and args[0]=='tables':
        from contrasts import compute
        return compute()
    assert not args
    from view import render
    return render(verify)
