from locks import *
from extra import extra
def early():
 for tag in ('Compare','Axis','Budget'):
  if not manifest(tag).exists():
   if tag=='Compare':compare()
   elif tag=='Budget':extra(anchors);budget()
   else:group(tag)
  score_family(tag);grade(tag)
if __name__=='__main__':early()

