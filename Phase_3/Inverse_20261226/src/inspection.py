"""Restore the G25 diagnostic export in a fresh run."""
from base import *
sys.path.insert(0,str(OUT/'toolkit'))
from inspect_case import triage
if __name__=='__main__':triage(OUT/'toolkit/grid',OUT/'example/G25')
