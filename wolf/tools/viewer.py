"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();b=lambda f:base64.b64encode(open(R+f+'.glb','rb').read()).decode()
M=dict(outline=b('wolf_outline'),plain=b('wolf'),tiny=b('wolf_no_necklace'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>흰 숲늑대 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly white forest wolf with moss and ferns on its back. Drag to rotate, zoom, switch between idle, walk and run, and choose the outlined or plain model, with or without the fang necklace.">'+h[j:]
for a,c in(('data-m="ps1">PS1 810','data-m="tiny">목걸이 없음'),):assert a in h;h=h.replace(a,c)
for a,c in(('<button data-m="pouch">파우치</button>',''),('<button data-m="mug">맥주잔</button>',''),('n?.1:.82,0)','n?.55:.55,0)'),('n?.2:1.1,n?.25:1.1,n?.6:3.6)','2.7,1.2,3.6)'),('$n.position.set(1.1,1.1,3.6)','$n.position.set(2.7,1.2,3.6)'),('oo.target.set(0,.82,0);oo.enable','oo.target.set(0,.55,0);oo.enable')):assert a in h,a;h=h.replace(a,c)
open(R+'viewer.html','w').write(h)
