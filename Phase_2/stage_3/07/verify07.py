"""Read-only checks of the archived results and the typeset chapter. No inference or solver calls."""
from statistics07 import *
from pathlib import Path
import re,zipfile
from docx import Document
from docx.oxml.ns import qn
from lxml import etree as et
def eq(a,b):
    assert np.isclose(float(a),float(b),atol=1e-12,rtol=1e-12),(a,b)
def raw(t):
    return ''.join(v.text or '' for v in t.iter(qn('w:t'))).replace('\xa0',' ')
def verify_folder(p,full):
    lock=js(p/'locked.json');ref=js(p/'ref_pass.json');score=js(p/'scored.json')
    assert lock['locked']<=ref['completed']<=score['completed']
    assert all(sha(p/v)==h for v,h in lock['files'].items())
    assert all(sha(p/(v+'.csv'))==h for v,h in score['files'].items())
    assert sha(p/'stability.csv')==ref['stability'] and sha(p/'reference_checks.csv')==ref['checks']
    assert sha(p/'locked.json')==ref['locked']
    assert not read(p/'failures.csv') and lock['failures']==0
    if full:
        for z in read(p/'prediction_files.csv'):
            assert z['n']==z['success'] and sha(p/'predictions'/z['tag']/(z['id']+'.npz'))==z['sha']
        for z in read(p/'stability.csv'):
            assert sha(p/'references'/(z['tag']+'.npz'))==z['y_sha']
    return score['completed'],lock['locked']
def verify(word,full=False):
    de=R/'dev';release=js(R/'release.json')
    assert sha(de/'pass.json')==release['dev_pass']
    assert all(sha(de/k)==v for k,v in js(de/'pass.json')['manifest'].items())
    assert all(sha(R/k)==v for k,v in release['frozen'].items())
    for a in read(R/'models.csv'):assert sha(S/a['source'])==a['sha']
    assert verify_folder(de,full)[0]<=release['release']<verify_folder(D,full)[1]
    print('hashes and ordering valid',flush=True)
    s=pd.read_csv(D/'scores.csv',usecols=['arm','mode','tag','group','seed','key','kind','E','u','N','R','all_joint','peak_hit','same_signed','peak_gap','critical_n','critical_flip','dist_m'])
    s=s[s['mode']=='fixed']
    q=s[s.group=='inner']
    assert len(q)==9*3*240 and s[s.arm=='B11'].all_joint.sum()==0
    summary=df('summary');contrasts=df('paired')
    for a in arms:
        z=q[q.arm==a];h=summary.query("scope=='all' and group=='inner' and arm==@a").iloc[0]
        for c in ['E','u','N','R','peak_hit','dist_m']:eq(z[c].mean(),h[c])
        eq(z.critical_n.sum(),h.critical_n);eq(z.critical_flip.sum(),h.critical_flip)
        eq(z.same_signed.abs().mean()*1e3,h.point_abs_mm)
        eq(z.peak_gap.abs().mean()*1e3,h.peak_abs_mm)
    # Obtain the strata directly from the 69 inputs. Tag prefixes are not labels.
    inputs=df('inputs');common=df('generalization')
    known=df('seen_X').query("mode=='fixed'")
    for k,u in [('seen_X',known),('new_X',s[s.group=='X']),('large_X',s[s.group=='X']),('new_template',s[s.group=='template'])]:
        u=u[['tag','seed','arm','key','E','u','N','R']].merge(inputs[['tag','scale','family']],on='tag',validate='many_to_one')
        u=u[u.scale.isin(['S4','S5'])==(k=='large_X')]
        reps=u.groupby(['arm','family','scale','tag','seed'])[['E','u','N','R']].mean()
        by=reps.groupby(level=[0,1,2]).mean().groupby(level=0).mean()
        a=common.query("label==@k and family=='all' and scale=='all' and kind=='all'").set_index('arm')
        assert abs(by-a[by.columns]).max().max()<1e-11
    with zipfile.ZipFile(word) as zz:
        assert zz.testzip() is None
        assert not any('vbaProject' in k for k in zz.namelist())
        assert len([k for k in zz.namelist() if k.startswith('word/media/')])==17
        rootxml=et.fromstring(zz.read('word/document.xml'))
        assert len(list(rootxml.iter(qn('w:hyperlink'))))==8
        rel=et.fromstring(zz.read('word/_rels/document.xml.rels'))
        for t in rel:
            if t.get('TargetMode')=='External':assert t.get('Target').startswith('https://')
    doc=Document(word)
    assert len(doc.tables)==24 and len(doc.inline_shapes)==17
    for i,t in enumerate(doc.tables):
        z=t._tbl
        for b in ['left','right','insideV','insideH','top','bottom']:
            r=z.xpath('./w:tblPr/w:tblBorders/w:'+b)
            assert len(r)==1 and r[0].get(qn('w:val'))==('single' if b in ('top','bottom') else 'nil')
        assert len(z.xpath('./w:tr[1]/w:tc/w:tcPr/w:tcBorders/w:bottom'))==len(t.columns)
        assert not z.xpath('./w:tr[position()>1]/w:tc/w:tcPr/w:tcBorders')
    eqs={}
    for p in doc.paragraphs:
        if 'SEQ EqChThree' in p._p.xml:
            it=int(re.search(r'\(3-(\d+)\)',p.text)[1]);eqs[it]=''.join(p._p.xpath('.//m:t/text()')).replace('　','')
    assert list(eqs)==list(range(1,26))
    assert eqs[7]=='T−LTQF2=T−LTF2+LT(I−Q)F2' and eqs[19]=='η=(I−VVT)Ff2Ff2'
    assert all(list(j.iter(qn('m:t'))) for j in rootxml.iter(qn('m:d')))
    keys={j.get(qn('w:name')) for j in rootxml.iter(qn('w:bookmarkStart'))}
    cross=[j.text.split()[1] for j in rootxml.iter(qn('w:instrText')) if j.text.strip().startswith('REF ')]
    assert len(cross)>35 and set(cross)<=keys
    text=raw(rootxml)
    assert not any(x in text for x in ['#REF!','Error!','未找到引用源','TODO','待填','模拟数据','占位符','NaN','生成时间','\\mathbf','\\frac','/stage_','stage_3','Phase_2'])
    for name,n in [('图',17),('表',24)]:
        c=[int(re.match(name+r' 3-(\d+)',p.text)[1]) for p in doc.paragraphs if p.style.name=='Caption' and p.text.startswith(name+' ')]
        assert c==list(range(1,n+1)),c
    for key,n in [('图',17),('表',24),('式（',25)]:
        assert all(int(x)<=n for x in re.findall(key+r'\s*3-(\d+)',text))
    def table(num):return [[c.text.strip().replace('\xa0',' ') for c in rr.cells] for rr in doc.tables[num-1].rows][1:]
    def check(x,r,d=2):
        assert str(x).replace('−','-')==f'{r:.{d}f}',(x,r,d)
    # Recheck tables from the independent numerical files rather than intermediate percentages.
    p=pd.read_csv(R/'mapdl.csv');assert len(p)==72 and p.warnings.sum()==0
    for col,lim in [('u_rel',6.67e-13),('N_rel',6.90e-13),('R_rel',7.66e-13),('native_rel',3.01e-8)]:assert p[col].max()<lim
    for i,r in enumerate(pd.read_csv(S/'03/D.csv').itertuples()):
        check(table(7)[i][-2],100*r.primary,3);check(table(7)[i][-1],100*r.template,3)
    p=pd.read_csv(S/'06/representation.csv').copy()
    p['lower']=np.sqrt(np.maximum(p[[k for k in p if k.startswith(('J_sq','J_alt_sq','J_bal_sq'))]].min(axis=1)-1e-9,0)/3)
    assert len(p)==930 and p.lower.min()>np.sqrt(.0004/3)
    for i,g in enumerate(['ID_inner','large_inner','dev_template','train_template']):
        rec=p[p.group==g]
        for j,c in enumerate(['direct_actual_E','lower','recovered_actual_E']):check(table(8)[i][j+3],100*rec[c].mean())
    for row in table(11):
        z=q[q.arm==row[0]]
        for i,k in enumerate(['E','u','N','R']):check(row[i+1],100*z[k].mean())
        for i,beta in enumerate([.5,.95]):
            check(row[5+i],100*z.groupby(['seed','tag']).E.mean().groupby(level=0).quantile(beta).mean())
    for r,g in zip(table(13),['new_template','seen_X','new_X','large_X']):
        z=common.query("label==@g and family=='all' and scale=='all' and kind=='all'").set_index('arm')
        for j,c in enumerate(['E','u','N','R']):check(r[3+j],100*z.at['B11',c])
        check(r[7],100*z.at['M','E'])
    v=pd.read_csv(S/'04/condition/parents.csv').query("phase=='fixed'")
    for i,name in enumerate(['spacing','support','section']):
        for j,k in enumerate(['E','u','N','R','delta_E']):check(table(19)[i+1][j+1],100*v[v.condition==name][k].mean())
    for row,name in zip(table(20),['B11','recovered','hard','energy','balance']):
        for j,c in enumerate(['E','u','N','R']):check(row[j+1],100*q[q.arm==name][c].mean())
    sens=pd.read_csv(de/'grad_summary.csv');assert sens.drop_duplicates('tag').bars.sum()==16304
    assert len(sens)==81 and sens.zero.sum()==9
    for i,k in enumerate(Q):
        rows=sens[(sens.channel==k)&(sens.zero==0)];r=table(24)[i]
        check(r[2],100*rows.rel.median());check(r[3],100*rows.ratio.median());check(r[4],rows.cos.median(),3)
        check(r[5],rows.intersect10.mean());assert rows.with_ties.eq(rows.intersect10).all()
    print('valid',word.name,'OMML',len(list(rootxml.iter(qn('m:oMath')))),len(eqs),'tables',len(doc.tables),'figures',len(doc.inline_shapes),'sha256',sha(word))
if __name__=='__main__':
    verify(next(S.parent.glob('第3章_空间网架多荷载静力正演与物理耦合方法_论文初稿.docx')),'--full' in sys.argv)
