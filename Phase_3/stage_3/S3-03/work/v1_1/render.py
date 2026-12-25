"""Optional Windows rendering of the archived data plot. No changes to the figure data."""
import os,sys,hashlib
from pathlib import Path
from PyQt5.QtCore import QBuffer,QByteArray,QIODevice
from PyQt5.QtGui import QImage,QPainter,QFontDatabase,QFont
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import QApplication

D=Path(__file__).resolve().parent
def render():
    app=QApplication(['','-platform','offscreen'])
    for font in ('msyh.ttc','msyhbd.ttc','arial.ttf'):
        if QFontDatabase.addApplicationFont(str(Path(os.environ['WINDIR'])/'Fonts'/font))<0:
            raise RuntimeError('font unavailable '+font)
    app.setFont(QFont('Microsoft YaHei'))
    svg=(D/'curves.svg').read_bytes()
    if hashlib.sha256(svg).hexdigest()!='f40acea85842ae6d852e4cbfca117237c825f3520e07b643a1e847d322f9ece6':
        raise ValueError('different plot')
    s=QSvgRenderer(QByteArray(svg))
    if not s.isValid(): raise ValueError('invalid SVG')
    img=QImage(2640,1860,QImage.Format_ARGB32)
    img.fill(0xffffffff)
    p=QPainter(img)
    s.render(p)
    p.end()
    out=QBuffer()
    out.open(QIODevice.WriteOnly)
    if not img.save(out,'PNG'): raise RuntimeError('PNG encoding')
    return bytes(out.data())

if __name__=='__main__':
    data=render()
    png=D/'curves.png'
    if sys.argv[1:]==['--build']:
        with png.open('xb') as f: f.write(data)
    if png.read_bytes()!=data: raise RuntimeError('font/rendering drift')
    print('PASS chart',len(data),'bytes')
