"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();b=lambda f:base64.b64encode(open(R+f+'.glb','rb').read()).decode()
M=dict(outline=b('wolf_pup_outline'),plain=b('wolf_pup'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>새끼늑대 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly white wolf pup with big gentle eyes. Drag to rotate, zoom, switch between idle, walk and run, and choose the outlined or plain model.">'+h[j:]
for a,c in(('<button data-m="ps1">PS1 810</button>',''),):assert a in h;h=h.replace(a,c)
for a,c in(('<button data-m="pouch">파우치</button>',''),('<button data-m="mug">맥주잔</button>',''),('n?.1:.82,0)','n?.24:.24,0)'),('n?.2:1.1,n?.25:1.1,n?.6:3.6)','1.0,.55,1.45)'),('$n.position.set(1.1,1.1,3.6)','$n.position.set(1.0,.55,1.45)'),('oo.target.set(0,.82,0);oo.enable','oo.target.set(0,.24,0);oo.enable')):assert a in h,a;h=h.replace(a,c)
open(R+'viewer.html','w').write(h)
