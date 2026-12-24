"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();b=lambda f:base64.b64encode(open(R+f+'.glb','rb').read()).decode()
M=dict(outline=b('bandit_outline'),plain=b('bandit'),tiny=b('bandit_170tris'),mug=b('canteen'),pouch=b('pouch'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>사막도적 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly desert bandit grunt with a black turban, red scarf and dark coat. Drag to rotate, zoom, switch between idle, walk and run, and choose the outlined, standard or ultra low-poly model, the canteen or the pouch.">'+h[j:]
for a,c in(('data-m="ps1">PS1 810','data-m="tiny">170'),('data-m="mug">맥주잔','data-m="mug">수통'),('data-m="pouch">파우치','data-m="pouch">파우치')):assert a in h;h=h.replace(a,c)
open(R+'viewer.html','w').write(h)
