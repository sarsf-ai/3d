"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64,re
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();
import struct,cv2,numpy as np
def b(f):
    """the GLB with its textures as JPEG, only to keep the page small"""
    d=open(R+f+'.glb','rb').read();n=struct.unpack('<I',d[12:16])[0];J=json.loads(d[20:20+n]);B=d[28+n:];im={i['bufferView']:i for i in J['images']};o=b''
    for k,v in enumerate(J['bufferViews']):
        s=B[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
        if k in im and len(s)>9000:s=cv2.imencode('.jpg',cv2.imdecode(np.frombuffer(s,np.uint8),1),[1,88])[1].tobytes();im[k]['mimeType']='image/jpeg'
        v['byteOffset']=len(o);v['byteLength']=len(s);o+=s+b'\0'*(-len(s)%4)
    J['buffers'][0]['byteLength']=len(o);j=json.dumps(J,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    return base64.b64encode(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(o),len(j),0x4E4F534A)+j+struct.pack('<II',len(o),0x4E4942)+o).decode()
M=dict(outline=b('work/rigtest'),plain=b('work/rigtest_plain'),tiny=b('work/rigtest_270'),sword=b('shamshir'),jambiya=b('jambiya'),dagger=b('throwing_dagger'))      # work/rigtest*: written by build.py, same models plus joint test poses
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>공허의 암살자 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly faceless void assassin with a hood, half cape and curved blades. Drag to rotate, zoom, switch between the rest pose and three joint test poses, and choose the outlined, standard or 270-triangle model or one of the weapons.">'+h[j:]
def R_(a,c):
    global h
    assert h.count(a)==1,(a,h.count(a));h=h.replace(a,c)
R_('<button data-a="">A포즈</button><button data-a="Idle">대기</button>','<button data-a="" class="on">기본자세</button><button data-a="Arms">관절: 팔</button><button data-a="Crouch">관절: 앉기</button><button data-a="Step">관절: 다리</button>')
h=re.sub(r'<button data-a="(Walk|Run)"[^>]*>[^<]*</button>','',h)
R_('<button data-m="ps1">PS1 810</button>','<button data-m="tiny">초저폴리 274</button>');R_('<button data-m="mug">맥주잔</button><button data-m="pouch">파우치</button>','<button data-m="sword">샴쉬르</button><button data-m="jambiya">잠비야</button><button data-m="dagger">단검</button>')
R_('let n=s=="mug"||s=="pouch";','let n=["sword","jambiya","dagger"].includes(s);')
i=h.index('oo.target.set(0,n?');j=h.index('}',h.index('$n.position.set(n?',i))
h=h[:j]+';if(n){let L=s=="sword"?1:s=="jambiya"?.42:.3;oo.target.set(0,-.45*L,.3*L);$n.position.set(-2.6*L,.1*L,.7*L)}'+h[j:]
open(R+'viewer.html','w').write(h)
