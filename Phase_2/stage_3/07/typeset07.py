"""Chinese thesis chapter typesetting with real equations, captions, figures, and three-rule tables."""
import os,sys,re,copy,zipfile,csv
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Pt,Mm,RGBColor
from docx.oxml import OxmlElement as X
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from lxml import etree as et
from latex2mathml.converter import convert
from PIL import Image
R=Path(__file__).resolve().parent
S=R.parent
D=R/'test'
ROOT=S.parents[1]
T='第3章  空间网架多荷载静力正演与物理耦合方法'
OUT=S.parent/'第3章_空间网架多荷载静力正演与物理耦合方法_论文初稿.docx'
xs=et.XSLT(et.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
def elem(n,**kw):
    t=X(n)
    for k,v in kw.items():t.set(qn('w:'+k),str(v))
    return t
def font(r,size=12,cn='宋体',bold=False,en='Times New Roman'):
    r.font.name=en;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=RGBColor(0,0,0)
    f=r._element.get_or_add_rPr().rFonts
    for n in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        f.attrib.pop(qn('w:'+n),None)
    for n,family in [('ascii',en),('hAnsi',en),('eastAsia',cn),('cs',en)]:f.set(qn('w:'+n),family)
    return r
def raw(p,s,size=12,cn='宋体',bold=False,en='Times New Roman'):return font(p.add_run(str(s)),size,cn,bold,en)
def field(p,formula,cached,size,bookmark=None):
    global ids
    if bookmark:
        ids+=1
        p._p.append(elem('w:bookmarkStart',id=ids,name=bookmark))
    r=raw(p,'',size);r._r.append(elem('w:fldChar',fldCharType='begin'))
    instr=elem('w:instrText');instr.set(qn('xml:space'),'preserve');instr.text=' '+formula+' ';r._r.append(instr)
    r._r.append(elem('w:fldChar',fldCharType='separate'))
    raw(p,cached,size)
    r=raw(p,'',size);r._r.append(elem('w:fldChar',fldCharType='end'))
    if bookmark:p._p.append(elem('w:bookmarkEnd',id=ids))
def fmt(p,before=0,after=0,line=20,align=Align.JUSTIFY,indent=0,keep=False,brk=False):
    p.alignment=align;f=p.paragraph_format;f.first_line_indent=Pt(indent)
    f.space_before=Pt(before);f.space_after=Pt(after);f.keep_with_next=keep
    f.page_break_before=brk;f.widow_control=True;f.keep_together=False
    if line:f.line_spacing=Pt(line)
    else:f.line_spacing=1.0
    p._p.get_or_add_pPr().append(elem('w:snapToGrid',val='0'))
    return p
doc=Document();sec=doc.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297)
sec.left_margin=Mm(30);sec.right_margin=Mm(30);sec.top_margin=Mm(30);sec.bottom_margin=Mm(31)
sec.header_distance=Mm(20);sec.footer_distance=Mm(22)
styles=doc.styles
for name,sz,cn in [('Normal',12,'宋体'),('Heading 1',16,'黑体'),('Heading 2',14,'黑体'),('Heading 3',12,'黑体'),('Caption',10.5,'宋体'),('Header',10.5,'宋体'),('Footer',10.5,'宋体')]:
    s=styles[name];font(s,sz,cn,False,'Arial' if 'Heading' in name else 'Times New Roman')
    s.font.italic=False;s.paragraph_format.space_after=Pt(0);s.paragraph_format.space_before=Pt(0)
    s.paragraph_format.line_spacing=Pt(20)
p=fmt(sec.header.paragraphs[0],line=16,align=Align.CENTER);raw(p,T,10.5)
bd=elem('w:pBdr');bd.append(elem('w:bottom',val='single',sz=6,space=3,color='000000'))
p._p.get_or_add_pPr().append(bd)
p=fmt(sec.footer.paragraphs[0],line=15,align=Align.CENTER);field(p,'PAGE','1',10.5)
props=doc.core_properties;props.title=T;props.subject='双层网架的位移、轴力与支座反力预测';props.author='';props.last_modified_by='';props.comments=''
props.keywords='空间网架，多荷载，有限元，物理耦合，正演分析'
for e in list(doc.settings.element):
    if e.tag==qn('w:doNotUseHTMLParagraphAutoSpacing'):doc.settings.element.remove(e)
def math(text,size):
    # Group every norm explicitly. Native MathML conversion can otherwise discard
    # a sequence between two adjacent ungrouped norm fences.
    text=text.replace(r'\min',r'\mathrm{min}').replace(r'\max',r'\mathrm{max}')
    text=text.replace(r'\widehat',r'\hat').replace(r'\widetilde',r'\tilde')
    text=text.replace(r'\qquad',r'\text{　　}').replace(r'\quad',r'\text{　}')
    split=text.split(r'\|')
    assert len(split)%2==1,text
    text=''.join(part if j%2==0 else r'\left\Vert{'+part+r'}\right\Vert' for j,part in enumerate(split))
    u=convert(text)
    eq=xs(et.fromstring(u.encode())).getroot()
    for e in eq.iter(qn('m:d')):
        assert len(list(e.iter(qn('m:t'))))>0,text
    for r in eq.iter(qn('m:r')):
        prop=r.find(qn('w:rPr'))
        if prop is None:
            prop=elem('w:rPr')
            r.insert(1 if r.find(qn('m:rPr')) is not None else 0,prop)
        prop.append(elem('w:rFonts',ascii='Cambria Math',hAnsi='Cambria Math',eastAsia='Cambria Math'))
        prop.append(elem('w:sz',val=str(int(2*size))))
    return eq
def mix(p,s,sz=12,cn='宋体'):
    s=re.sub(r'(?<=\d) (?=\d{3}(?:\D|$))','\u00a0',str(s))
    parts=re.split(r'(\$[^$]*\$|\[\d+(?:[–,，-]\d+)*\])',str(s))
    for a in parts:
        if not a:continue
        if a.startswith('$') and a.endswith('$'):p._p.append(math(a[1:-1],sz))
        elif a.startswith('[') and a.endswith(']') and re.fullmatch(r'\[[0-9,，–-]+\]',a):
            raw(p,a,sz).font.superscript=True
        else:
            j=0
            for item in re.finditer(r'(图 |表 |式（)3-(\d+)',a):
                raw(p,a[j:item.start(2)],sz,cn)
                name={'图 ':'Figure','表 ':'Table','式（':'Eq'}[item[1]]+'ChThreeN'+item[2]
                field(p,'REF '+name+r' \h',item[2],sz)
                j=item.end()
            if j<len(a):raw(p,a[j:],sz,cn)
page=0;pending=False;fn=tn=en=0;ids=100
pages=[]
def start():
    global pending,page
    page+=1;pending=page!=1;pages.append([])
def par(kind='Normal',**kw):
    global pending
    p=fmt(doc.add_paragraph(style=kind),brk=pending,**kw);pending=False
    return p
def heading(title,lvl=3):
    h={1:16,2:14,3:12}[lvl]
    p=par('Heading '+str(lvl),before=(10 if lvl==1 else 0 if pending else 9 if lvl==2 else 6),after=11 if lvl==1 else 5 if lvl==2 else 3,
        line=28 if lvl==1 else 23 if lvl==2 else 21,align=Align.CENTER if lvl==1 else Align.LEFT,keep=True)
    raw(p,title,h,'黑体',False,'Arial');pages[-1].append(title);return p
def h(s):return heading(s,2)
def sub(s):return heading(s,3)
def para(s,line=20,before=0,after=0):
    p=par(indent=24,line=line,before=before,after=after);mix(p,s);return p
def note(s):
    p=par(before=2,after=3,line=15);mix(p,s,10);return p
def mark(p,name):
    global ids
    ids+=1
    b=elem('w:bookmarkStart',id=ids,name=name);p._p.insert(1,b)
    p._p.append(elem('w:bookmarkEnd',id=ids))
def eq(body,sz=12,space=4):
    global en
    en+=1;p=par(before=space,after=space,line=None,align=Align.LEFT)
    ts=p.paragraph_format.tab_stops;ts.add_tab_stop(Mm(75),WD_TAB_ALIGNMENT.CENTER);ts.add_tab_stop(Mm(149.7),WD_TAB_ALIGNMENT.RIGHT)
    raw(p,'\t',sz);p._p.append(math(body,sz));raw(p,'\t(3-',11.5);field(p,'SEQ EqChThree',en,11.5,'EqChThreeN'+str(en));raw(p,')',11.5)
    mark(p,'eq3_'+str(en));pages[-1].append('eq'+str(en))
def cap(s,figure=False):
    global fn,tn
    if figure:fn+=1;i=fn;label='图';name='FigureChThree'
    else:tn+=1;i=tn;label='表';name='TableChThree'
    p=par('Caption',before=2 if figure else 5,after=5 if figure else 3,line=17,align=Align.CENTER,keep=not figure)
    raw(p,label+' 3-',10.5);field(p,'SEQ '+name,i,10.5,name+'N'+str(i));mix(p,'  '+s,10.5);mark(p,name+str(i))
    pages[-1].append(label+str(i))
def fig(key,s,width=148):
    p=par(before=5,after=0,line=None,align=Align.CENTER,keep=True)
    f=R/'figures'/(key+'.png')
    pic=raw(p,'',10).add_picture(str(f),width=Mm(width));pic._inline.docPr.set('descr',s)
    pic._inline.docPr.set('name','Fig3_'+str(fn+1));cap(s,True)
def table(title,head,rows,widths=None,size=10.5,lines=17,aligns=None):
    cap(title)
    data=[head]+list(rows)
    n=len(head);assert all(len(row)==n for row in data)
    if widths is None:widths=[1]*n
    widths=[149.5*v/sum(widths) for v in widths]
    tt=doc.add_table(rows=len(data),cols=n);tt.autofit=False;tt.alignment=WD_TABLE_ALIGNMENT.CENTER
    pr=tt._tbl.tblPr
    b=elem('w:tblBorders')
    for k in ('top','left','bottom','right','insideH','insideV'):
        b.append(elem('w:'+k,val='single' if k in ('top','bottom') else 'nil',sz='10' if k in ('top','bottom') else '0',color='000000'))
    pr.append(b)
    mar=elem('w:tblCellMar')
    for k,v in [('top',14),('left',38),('bottom',14),('right',38)]:mar.append(elem('w:'+k,w=v,type='dxa'))
    pr.append(mar)
    for j,w in enumerate(widths):tt.columns[j].width=Mm(w)
    for i,(row,rr) in enumerate(zip(tt.rows,data)):
        tr=row._tr.get_or_add_trPr();tr.append(elem('w:cantSplit'))
        if i==0:tr.append(elem('w:tblHeader'))
        for j,(cell,v) in enumerate(zip(row.cells,rr)):
            cell.width=Mm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i==0:
                border=elem('w:tcBorders');border.append(elem('w:bottom',val='single',sz=5,space=0,color='000000'))
                cell._tc.get_or_add_tcPr().append(border)
            align=Align.CENTER if not aligns else {'l':Align.LEFT,'c':Align.CENTER,'r':Align.RIGHT}[aligns[j]]
            p=fmt(cell.paragraphs[0],line=lines,align=align,keep=i==0)
            mix(p,v,size)
    return tt
def ref(i,txt,target):
    p=par(indent=-20,line=18,before=3,after=4,align=Align.LEFT)
    p.paragraph_format.left_indent=Pt(20)
    raw(p,f'[{i}]  ',10.5)
    link=elem('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(target,RT.HYPERLINK,is_external=True))
    r=raw(p,txt,10.5);link.append(r._r);p._p.append(link)
def done():
    print('pages',page,'fig',fn,'tab',tn,'eq',en)
    doc.save(OUT)
    print(str(OUT),OUT.stat().st_size)
    print('body Han',len(re.findall('[一-鿿]',''.join(p.text for p in doc.paragraphs))))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lookup(t,**kw):
    z,=[a for a in t if all(str(v)==a[k] for k,v in kw.items())];return z
sums=rows(D/'summary.csv');pair=rows(D/'paired.csv')
def summary(a='B11',g='inner',s='all'):return lookup(sums,arm=a,group=g,scope=s)
def pct(x):return f'{100*float(x):.2f}'
def sc(a,g='inner',s='all',qs='E u N R'):return [pct(summary(a,g,s)[q]) for q in qs.split()]
def floats(z,prec=2):return f'{float(z):.{prec}f}'
