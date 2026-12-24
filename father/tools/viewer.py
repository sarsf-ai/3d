"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();b=lambda f:base64.b64encode(open(R+f+'.glb','rb').read()).decode()
M=dict(outline=b('father_outline'),plain=b('father'),tiny=b('father_120tris'),mug=b('tankard'),pouch=b('keys'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>브리다 아버지 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly beer hall owner: a bearded man in a leather apron. Drag to rotate, zoom, switch between idle, walk and run, and choose the outlined, standard or 134-triangle model, the wooden tankard or the key ring.">'+h[j:]
for a,c in(('data-m="ps1">PS1 810','data-m="tiny">134'),('data-m="mug">맥주잔','data-m="mug">맥주잔'),('data-m="pouch">파우치','data-m="pouch">열쇠')):assert a in h;h=h.replace(a,c)
open(R+'viewer.html','w').write(h)
