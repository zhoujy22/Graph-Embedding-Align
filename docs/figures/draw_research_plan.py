"""Generate an editable SVG: text remains text; components have named groups."""
from pathlib import Path
from html import escape

W,H=1600,1120
C='#F15B55'; INK='#252629'; MUTED='#777A80'; LINE='#DCDDE0'; BG='#FAFAF8'
a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title>Function &amp; Implementation — research proposal</title>',
'<desc>Proposed region-aware circuit tokens and function/implementation branches. Roadmap: diagnose graph dependence, compare region tokens, then validate equivalent implementations. Not an implemented architecture.</desc>',
'''<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9" fill="none" stroke="#8A8D92" stroke-width="1.5"/></marker>
<style>text{font-family:Arial,Helvetica,sans-serif;fill:#252629} .muted{fill:#777A80} .accent{fill:#F15B55} .label{font-size:30px;font-weight:600} .tag{font-size:23px;font-family:monospace} .module{font-size:25px;font-weight:600} .status{font-size:22px;font-weight:600} .section{font-size:25px;font-weight:600;fill:#777A80} .small{font-size:16px} .tiny{font-size:14px} .title{font-size:54px;font-weight:700;letter-spacing:-1px}</style></defs>''']
def rect(x,y,w,h,fill='white',stroke=LINE,r=18,sw=1.5):a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def text(x,y,s,cls='label',anchor='middle'):
 if cls.startswith(('small','tiny')): return
 a.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>')

def path(d,stroke=INK,sw=2,fill='none',arrow=False,dash=False):a.append(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round"'+(' marker-end="url(#arrow)"' if arrow else '')+(' stroke-dasharray="5 5"' if dash else '')+'/>')
def circle(x,y,r=8,fill='white',stroke=C):a.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
def group(id):a.append(f'<g id="{id}">')
def end():a.append('</g>')
def graph(cx,cy,scale=1):
 pts=[(-57,0),(-8,-37),(-8,37),(51,-18),(51,39)]
 for u,v in [(0,1),(0,2),(1,3),(2,3),(2,4)]:
  x,y=pts[u];xx,yy=pts[v];path(f'M {cx+x*scale} {cy+y*scale} L {cx+xx*scale} {cy+yy*scale}',LINE,2.5)
 for i,(x,y) in enumerate(pts):circle(cx+x*scale,cy+y*scale,9*scale, '#FDE9E7' if i in (1,2) else 'white')
def lock(x,y,active=False):
 if active:
  path(f'M{x} {y+10} l7 7 l15 -22',C,3)
 else:
  path(f'M{x+3} {y+8} v-5 a6 6 0 0 1 12 0 v5',MUTED,2)
  rect(x,y+8,21,17,'#F1F1F2',MUTED,4,1.3)
rect(0,0,W,H,BG,BG,0)
rect(48,43,6,47,C,C,2)
text(74,79,'Function & Implementation','title','start')
rect(1260,44,292,48,'#FFF0EE','#F6C5BF',12)
text(1406,76,'RESEARCH PLAN','module accent')
text(48,151,'01   PROPOSED REPRESENTATION','section','start')

def tokens_icon(cx,cy,struct=False,n=4):
 for k in range(n):rect(cx-(n*27-8)/2+k*27,cy-23+(k%2)*6,19,43,'#E6E7EA' if struct else '#F9B8B3',MUTED if struct else C,4,1)
def chip(cx,cy):
 rect(cx-25,cy-25,50,50,'white',INK,8)
 for v in [-15,0,15]:path(f'M{cx-32} {cy+v} h7 M{cx+25} {cy+v} h7 M{cx+v} {cy-32} v7 M{cx+v} {cy+25} v7',INK,1.5)
def stack(cx,cy):
 for k in range(4):rect(cx-60+k*7,cy-40+k*16,104,30,'#FFF0EE' if k==3 else '#F4F4F5',C if k==3 else LINE,6)
def regions(cx,cy):
 rect(cx-84,cy-44,81,79,'#FFF0EE','#F6C5BF',13)
 rect(cx+3,cy-22,81,79,'#F1F2F4',LINE,13)
 pts=[(-65,-20),(-22,-20),(-43,13),(23,1),(63,1),(44,35)]
 for u,v in [(0,1),(0,2),(1,2),(2,3),(3,4),(3,5),(4,5)]:
  p,q=pts[u],pts[v];path(f'M{cx+p[0]} {cy+p[1]} L{cx+q[0]} {cy+q[1]}',MUTED,1.6)
 for i,(px,py) in enumerate(pts):circle(cx+px,cy+py,7,'white',C if i<3 else MUTED)
for x,w,id in [(48,240,'circuit'),(330,240,'shared-encoder'),(612,240,'regions')]:
 group(id);rect(x,177,w,221);end()
graph(168,250,.85);text(168,355,'Circuit graph')
stack(450,250);text(450,335,'Shared');text(450,371,'GNN')
regions(732,250);text(732,335,'Circuit');text(732,371,'regions')
for x in [292,574]:path(f'M{x} 285 h29',MUTED,1.8,arrow=True)
path('M856 285 H875 V227 H893',MUTED,1.8,arrow=True)
path('M875 285 V345 H893',MUTED,1.8,arrow=True)
for j,(name,id) in enumerate([('Function','function-branch'),('Implementation','implementation-branch')]):
 y=177+j*120;group(id);rect(902,y,300,101,'#FFF5F3' if j==0 else '#F4F4F5','#F6C5BF' if j==0 else LINE,16)
 # paired feature vectors as branch icon
 for k in range(3):rect(923+k*14,y+24,7,44-(k%2)*12,C if j==0 else MUTED,'none',2,0)
 text(980,y+60,name,'module','start');end()
 path(f'M1206 {y+50} H1235',MUTED,1.8,arrow=True)
group('structured-tokens');rect(1244,177,308,221)
tokens_icon(1398,233);tokens_icon(1398,294,True)
text(1398,355,'Circuit tokens');end()
path('M1398 401 V426 H560 V487',C,1.8,arrow=True)
text(48,466,'02   GRAPH-GROUNDED GENERATION','section','start')
group('chat-template');rect(48,490,550,232)
text(72,532,'User + task','label','start')
rect(68,551,510,86,'#FFF0EE','#FFF0EE',10)
text(84,585,'<circuit>','tag accent','start')
for j in range(8):rect(219+j*22,562,14,30,'#F59D95' if j<4 else '#D9DBDF',C if j<4 else MUTED,3,1)
text(403,585,'</circuit>','tag accent','start')
text(323,622,'Function + implementation','module')
text(72,687,'+ PPA conditions','module muted','start');end()
path('M604 604 H641',MUTED,1.8,arrow=True)
group('llm');rect(650,525,260,169,'#F4F4F5',LINE);chip(780,575);text(780,655,'LLM');end()
for j,title in enumerate(['T1  Function','T2  Implementation','T3  PPA']):
 y=490+j*82;group('task-'+str(j));rect(970,y,582,68,'white',LINE,12)
 if j==2:
  for k,h in enumerate([15,33,24]):rect(995+k*14,y+49-h,9,h,C,C,2,0)
 else:
  rect(994,y+16,31,36,'#FFF0EE',C,5)
  for k in range(3):path(f'M1001 {y+25+k*8} h17',C,1.6)
 text(1050,y+46,title,'label','start');end()
path('M914 604 H943 V524 H961',MUTED,1.5,arrow=True)
path('M943 604 H961',MUTED,1.5,arrow=True)
path('M943 604 V688 H961',MUTED,1.5,arrow=True)
text(48,785,'03   VALIDATE BEFORE SCALING','section','start')
for j,title in enumerate(['P0  Graph dependence','P1  Region tokens','P2  Equivalent circuits']):
 x=48+j*504;group('research-stage-'+str(j));rect(x,810,496 if j==2 else 472,260)
 text(x+24,855,title,'label','start')
 if j==0:
  graph(x+98,921,.5)
  for px,py,qx,qy in [(-25,-20,25,-20),(25,-20,25,20),(25,20,-25,20),(-25,20,-25,-20),(-25,-20,25,20)]:path(f'M{x+337+px} {921+py} L{x+337+qx} {921+qy}',LINE,2)
  for px,py in [(-25,-20),(25,-20),(25,20),(-25,20)]:circle(x+337+px,921+py,5)
  path(f'M{x+162} 906 H{x+272} M{x+162} 934 H{x+272}',C,2,arrow=True)
  path(f'M{x+196} 893 L{x+237} 947 M{x+196} 947 L{x+237} 893',C,2)
  text(x+98,1000,'Correct','module');text(x+337,1000,'Shuffled','module')
  text(x+236,1041,'Does the graph matter?','module muted')
 elif j==1:
  regions(x+102,924);path(f'M{x+195} 924 H{x+258}',MUTED,1.8,arrow=True);tokens_icon(x+345,924)
  text(x+102,1000,'Regions','module');text(x+345,1000,'Tokens','module')
  text(x+236,1041,'Same token budget','module muted')
 else:
  graph(x+109,921,.55)
  # second implementation: a different graph drawing
  for d in ['M320 901 H369 V944 H320 Z','M320 901 L344 921 L369 944']:
   a.append(f'<g transform="translate({x} 0)">');path(d,LINE,2);end()
  for px,py in [(320,901),(369,901),(369,944),(320,944),(344,921)]:circle(x+px,py,6)
  path(f'M{x+215} 914 h34 M{x+215} 931 h34',C,3)
  text(x+248,1000,'Same function','module')
  text(x+248,1041,'Different implementations','module muted')
 end()
for x in [523,1027]:path(f'M{x} 942 h23',MUTED,1.8,arrow=True)
a.append('</svg>')
p=Path(__file__).with_name('research_plan.svg');p.write_text('\n'.join(a));print(p)
