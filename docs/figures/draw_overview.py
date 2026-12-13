"""Generate an editable SVG: text remains text; components have named groups."""
from pathlib import Path
from html import escape

W,H=1600,1030
C='#F15B55'; INK='#252629'; MUTED='#777A80'; LINE='#DCDDE0'; BG='#FAFAF8'
a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title>Graph Embedding Align — architecture overview</title>',
'<desc>Four layers of local neighbor-attention GNN, 768-dimensional graph embeddings, eight soft tokens inserted in the user message, and three independent downstream tasks.</desc>',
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
text(74,79,'Graph Embedding Align','title','start')
text(74,108,'CIRCUIT REPRESENTATION  /  GRAPH–LANGUAGE ALIGNMENT','small muted','start')
# Main pipeline
text(48,155,'01   GRAPH ENCODING','section','start')
xs=[48,346,644,942,1240];width=264
for x,id in zip(xs,['circuit-input','graph-encoder','graph-pooling','mlp-projector','soft-tokens']):
 group(id);rect(x,174,width,204);end()
for x in xs[:-1]:path(f'M{x+width+4} 270 H{x+291}',MUTED,1.8,arrow=True)
group('circuit-input-icon');graph(180,242);text(180,328,'Circuit graph');text(180,354,'N × 51','small muted');end()
group('graph-encoder-icon')
for j in range(4):
 x=400+j*7;y=209+j*14;rect(x,y,142,34,'#FFF1EF' if j==3 else '#F4F4F5',C if j==3 else LINE,7)
 if j==3:
  for px in [x+30,x+70,x+110]:circle(px,y+17,4,'white',C)
  path(f'M{x+34} {y+17} H{x+66} M{x+74} {y+17} H{x+106}',C,1.4)
text(478,324,'Graph');text(478,359,'Transformer');text(478,354,'4 layers · 768 dim · 12 heads','small muted');end()
group('pooling-icon')
for j in range(5):rect(692,215+j*13,57,7,'#E7E8EA',LINE,2,0)
for j in range(3):path(f'M755 {222+j*21} L784 248',LINE,1.5)
rect(792,224,53,49,'#FDE9E7',C,6)
text(776,328,'Mean pooling');text(776,354,'N × 768 → 768','small muted');end()
group('projector-icon')
for j in range(3):
 for k in range(4):path(f'M1000 {224+j*22} L1064 {213+k*22}',LINE,1)
for j in range(4):
 for k in range(3):path(f'M1064 {213+j*22} L1128 {224+k*22}',LINE,1)
for x,n,yy in [(1000,3,224),(1064,4,213),(1128,3,224)]:
 for j in range(n):circle(x,yy+j*22,5,'#FDE9E7' if x==1064 else 'white')
text(1074,328,'MLP projector');text(1074,354,'768 → 1536 → 8D','small muted');end()
group('soft-token-icon')
for j in range(8):rect(1268+j*24,223+(j%2)*8,17,49,'#F9B8B3',C,4,1)
text(1372,328,'Circuit tokens');text(1372,354,'8 × D','small muted');end()
# Dialogue and LLM
text(48,429,'02   GENERATION','section','start')
group('chat-template');rect(48,450,604,238)
text(72,490,'Chat template','label','start')
text(73,528,'System prompt','label','start')
rect(64,539,572,80,'#FFF0EE','#FFF0EE',9)
text(73,576,'User','label accent','start')
text(168,576,'<circuit>','tag accent','start')
for j in range(8):rect(298+j*20,552,14,28,'#F59D95',C,3,1)
text(463,576,'</circuit>','tag accent','start')
text(168,605,'+ Task','module','start')
text(73,663,'Assistant answer','label','start');end()
path('M1372 380 V403 H584 V539',C,1.8,arrow=True)
path('M662 561 H713',MUTED,1.8,arrow=True)
group('language-model');rect(726,472,326,177,'#F4F4F5',LINE)
# chip icon
rect(866,494,46,46,'white',INK,7)
for k in range(3):
 d=k*12
 path(f'M860 {505+d} h6 M912 {505+d} h6 M{877+d} 488 v6 M{877+d} 540 v6',INK,1.5)
text(889,587,'Qwen2.5-0.5B');text(889,616,'Instruct · Full fine-tuning','small muted');end()
# tasks
for j,(id,title,sub) in enumerate([('task1','Function','BLEU · ROUGE · Sim. · GPT'),('task2','Implementation','BLEU · ROUGE · Sim. · GPT'),('task3','PPA','MAE · RMSE · JSON validity')]):
 y=448+j*79;group(id);rect(1134,y,370,66,'white',LINE,12)
 if j<2:
  rect(1152,y+15,28,34,'#FFF0EE',C,4)
  for k in range(3):path(f'M1159 {y+24+k*8} h14',C,1.5)
 else:
  for k,hh in enumerate([13,26,19]):rect(1151+k*11,y+48-hh,7,hh,C,C,1,0)
 text(1198,y+43,f'T{j+1}  {title}','label','start');text(1198,y+50,sub,'tiny muted','start');end()
path('M1054 560 H1090 V481 H1125',MUTED,1.5,arrow=True)
path('M1090 560 H1125',MUTED,1.5,arrow=True)
path('M1090 560 V639 H1125',MUTED,1.5,arrow=True)
# stages
text(48,724,'03   TRAINING','section','start')
def encoder_icon(cx,cy,active=True):
 for k in range(3):
  rect(cx-30+k*5,cy-24+k*13,50,24,'#FFF0EE' if active else '#F0F1F3',C if active else MUTED,5)
def chip(cx,cy,active=False):
 rect(cx-23,cy-23,46,46,'#FFF0EE' if active else '#F0F1F3',C if active else MUTED,7)
 for k in [-12,0,12]:
  path(f'M{cx-29} {cy+k} h6 M{cx+23} {cy+k} h6 M{cx+k} {cy-29} v6 M{cx+k} {cy+23} v6',C if active else MUTED,1.5)
def network(cx,cy):
 for dy in [-18,0,18]:
  for ey in [-13,13]:path(f'M{cx-24} {cy+dy} L{cx+24} {cy+ey}',LINE,1.4)
 for dx,ys in [(-24,[-18,0,18]),(24,[-13,13])]:
  for dy in ys:circle(cx+dx,cy+dy,5,'#FDE9E7')
for j,title in enumerate(['A  Self-supervision','B  Alignment','C  Full fine-tuning']):
 x=48+j*496;group('training-stage-'+str(j));rect(x,747,464,246)
 text(x+24,789,title,'label','start')
 for k in range(3):
  cx=x+82+k*150
  active=(k==1 or (j==2 and k==2))
  rect(cx-62,816,124,153,'#FFF5F3' if active else '#F7F7F8', '#F6C5BF' if active else LINE,12)
  if j==0:
   if k==1:encoder_icon(cx,854)
   else:
    graph(cx,854,.48)
    if k==0:rect(cx-11,830,15,15,C,C,3)
   text(cx,916,['Masked','Encoder','Rebuild'][k],'module')
   if k==1:text(cx,949,'Train','status accent')
   else:text(cx,949,['Input','','Target'][k],'status muted')
  else:
   if k==0:encoder_icon(cx,854,False)
   elif k==1:network(cx,854)
   else:chip(cx,854,j==2)
   text(cx,916,['Encoder','MLP','LLM'][k],'module')
   text(cx+10,949,'Train' if active else 'Frozen','status accent' if active else 'status muted')
   a.append(f'<g transform="translate({cx-47} 932) scale(.6)">')
   lock(0,0,active);end()
 for k in range(2):path(f'M{x+147+k*150} 855 h20',MUTED,1.6,arrow=True)
 end()
for x in [516,1012]:path(f'M{x} 870 h22',MUTED,1.8,arrow=True)
text(48,941,'DATA  HierRTL graphs + PPA  /  DeepRTL text matches','small muted','start')
text(1504,941,'D = LLM embedding dimension','small muted','end')
a.append('</svg>')
p=Path(__file__).with_name('overview.svg');p.write_text('\n'.join(a));print(p)
