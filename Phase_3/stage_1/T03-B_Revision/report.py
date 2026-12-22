"""Post-score, offline diagnostics and report dispatch only.""" 
from driver import *
def main():
    if job=='report' and args and args[0]=='health':
        from diagnostic import health
        return health(int(args[1]))
    if job=='report' and args and args[0]=='risk':
        from diagnostic import assess
        return assess()
    from display import build
    return build(job=='check_report')
