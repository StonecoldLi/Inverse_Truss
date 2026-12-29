"""Register B23 before any of its confirmatory observations are simulated."""
from strata_test import lock,locked
def register():
 d=locked('B22')['designs'][1]
 assert d['key']=='B22_004'
 v=dict(d,origin='B22_004',key='B23_004',prior=[.074,.141,.785],rank_upper=.15)
 p=dict(alpha=.023,qt=.9506,block=300000,cal=dict(pop=2610,n=3600000),health=dict(pop=2611,n=7200000),
   damage=[dict(pop=2612,n=24000000,low=.1,high=.15),dict(pop=2613,n=600000,low=.15,high=.25)],designs=[v])
 lock('B23',p)
if __name__=='__main__':register()
