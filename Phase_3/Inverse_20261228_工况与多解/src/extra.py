from pilot import *
def extra(gs):
 for g in gs:
  m=stage(g)
  for k,r in [(4,16),(8,8),(16,4)]:
   design_case(m,10.,1.25,'XYZ',k,r)
if __name__=='__main__':extra(anchors)

