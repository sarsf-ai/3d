"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();b=lambda f:base64.b64encode(open(R+f+'.glb','rb').read()).decode()
M=dict(outline=b('deity_outline'),plain=b('deity'),tiny=b('deity_280tris'),mug=b('staff'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>사슴뼈 야수신 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly deer-skull deity, half human and half beast, with antlers and a sun halo. Drag to rotate, zoom, switch between idle, walk and run, and choose the outlined, standard or ultra low-poly model, or the antler staff.">'+h[j:]
for a,c in(('data-m="ps1">PS1 810','data-m="tiny">280'),('data-m="mug">맥주잔','data-m="mug">지팡이'),('data-m="pouch">파우치','data-m="pouch">파우치')):assert a in h;h=h.replace(a,c)
for a,c in(('<button data-m="pouch">파우치</button>',''),('n?.1:.82,0)','n?.97:1.33,0)'),('n?.2:1.1,n?.25:1.1,n?.6:3.6)','n?.8:1.8,n?1.3:1.7,n?4.4:5.6)'),('$n.position.set(1.1,1.1,3.6)','$n.position.set(1.8,1.7,5.6)'),('oo.target.set(0,.82,0);oo.enable','oo.target.set(0,1.33,0);oo.enable')):assert a in h,a;h=h.replace(a,c)
open(R+'viewer.html','w').write(h)
