"""Local QA for the self-contained report. Chrome needs no login, profile or network access."""
from driver import *
import subprocess,tempfile,re
testcode=r"""
<script>
try{
 const check=(q,c)=>{if(!q)throw new Error(c)};
 let tested=0,clicks=0;
 for(const st of ['original','repeat','other','all'])for(const n of ['main','fixed'])for(const sc of (['all','other'].includes(st)?['primary']:['primary','strong']))for(const seed of ['11','29','47']){
    el('study').value=st;el('noise').value=n;el('scope').value=sc;el('seed').value=seed;
    for(let j=0;j<7;j++){
      el('penalty').selectedIndex=j%3;el('scaleMethod').selectedIndex=j;el('calMethod').selectedIndex=j%5;
      el('seed').dispatchEvent(new Event('change'));
      check(document.documentElement.dataset.rendered===st+n+sc,'source');
      const nodes=[...document.querySelectorAll('#bodyRows button')];
      check(nodes.length===new Set(Object.keys(db.data[st+n+sc]).map(z=>z.split('_')[0])).size,'missing arms '+nodes.length);
      check(document.querySelectorAll('#joint tbody tr').length===6,'pair table');
      check(document.querySelectorAll('#scales tbody tr').length===5,'scales');
      check(document.querySelectorAll('#calplot circle').length>0,'calibration');
      check(!/NaN|undefined|Infinity/.test(document.querySelector('main').textContent),'nonfinite');
      if(j===0)for(let node of nodes){document.querySelector('[data-arm="'+node.dataset.arm+'"]').click();check(el('active').textContent.startsWith(node.dataset.arm),'detail');clicks++}
      tested++
    }
 }
 el('study').value='all';el('noise').value='main';el('scope').value='primary';el('seed').value='11';
 el('scaleMethod').selectedIndex=0;el('penalty').selectedIndex=0;el('calMethod').selectedIndex=0;chosen='R3';chart();
 document.body.setAttribute('data-result','OK '+tested+' '+clicks+' '+document.documentElement.scrollWidth+' '+innerWidth);
}catch(e){document.body.setAttribute('data-result','FAIL '+e.toString())}
</script>"""

def run_layout():
    src=Path('report.html')
    h=sha(src);assert h==obj('checks/report.json')['sha256']
    chrome=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    if not chrome.is_file():chrome=Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    assert chrome.is_file()
    content=src.read_text(encoding='utf-8')
    outcomes=[]
    for w,h0 in ((1440,1000),(560,1080)):
        with tempfile.TemporaryDirectory(prefix='t03b_'+str(w)+'_') as root:
            q=Path(root)
            file=q/'probe.html'
            file.write_text(content.replace('</body>',testcode+'</body>'),encoding='utf-8')
            cli=[str(chrome),'--headless','--disable-gpu','--no-default-browser-check','--no-first-run','--disable-sync',
                 '--disable-extensions','--disable-background-networking','--disable-component-update','--disable-default-apps',
                 '--hide-scrollbars','--user-data-dir='+str(q/'profile'),'--window-size='+str(w)+','+str(h0),'--dump-dom',file.as_uri()]
            o=subprocess.run(cli,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=100)
            html=o.stdout.decode('utf-8','replace')
            fields=re.findall('data-result="([^"]+)"',html)
            assert o.returncode==0 and len(fields)==1 and fields[0].startswith('OK 252 324 '),fields
            _,steps,actions,dx,viewport=fields[0].split()
            assert dx==viewport
            outcomes.append(dict(returncode=o.returncode,viewport=int(viewport),width=int(dx),filter_checks=int(steps),method_clicks=int(actions)))
    result=dict(audit=sha('layout.py'),document=h,browser=chrome.name,views=outcomes)
    dump('checks/layout.json',result)
    return result
