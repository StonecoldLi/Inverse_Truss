"""Copy native Word layout statistics to the document properties without rewriting the manuscript."""
from pathlib import Path
import json,sys,zipfile,io
from lxml import etree as et
D=Path(__file__).resolve().parents[1]
def apply(p,tag):
 data=json.loads((D/'_qa'/(tag+'_fields.json')).read_text(encoding='utf-8-sig'))
 assert data['initial']==data['pages']==data['afterFields']==data['afterPrinting'] and data['fieldErrors']==0
 b=io.BytesIO()
 with zipfile.ZipFile(p) as old,zipfile.ZipFile(b,'w') as new:
  for item in old.infolist():
   buf=old.read(item)
   if item.filename=='docProps/app.xml':
    app=et.fromstring(buf)
    for key in ('Pages','Words','Paragraphs','Characters','CharactersWithSpaces','Lines'):
     t=app.find('{*}'+key)
     if t is not None:t.text=str(data[key[:1].lower()+key[1:]])
    for key,v in [('Application','Microsoft Office Word'),('AppVersion','16.0000')]:
     t=app.find('{*}'+key)
     if t is not None:t.text=v
    buf=et.tostring(app,encoding='UTF-8',xml_declaration=True,standalone=True)
   new.writestr(item,buf)
 with zipfile.ZipFile(b) as z:assert z.testzip() is None
 p.write_bytes(b.getvalue())
 print(p.name, data['pages'], data['words'])
if __name__=='__main__':apply(D/sys.argv[1],sys.argv[2])

