"""rebuilds viewer.html from ../brida/viewer.html with this character's models"""
import os,json,base64
R=os.path.dirname(os.path.abspath(__file__))+'/../';h=open(R+'../brida/viewer.html').read();
import struct,cv2,numpy as np
def b(f):
    """the GLB with its textures as JPEG, only to keep the page small"""
    d=open(R+f+'.glb','rb').read();n=struct.unpack('<I',d[12:16])[0];J=json.loads(d[20:20+n]);B=d[28+n:];im={i['bufferView']:i for i in J['images']};o=b''
    for k,v in enumerate(J['bufferViews']):
        s=B[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
        if k in im:s=cv2.imencode('.jpg',cv2.imdecode(np.frombuffer(s,np.uint8),1),[1,88])[1].tobytes();im[k]['mimeType']='image/jpeg'
        v['byteOffset']=len(o);v['byteLength']=len(s);o+=s+b'\0'*(-len(s)%4)
    J['buffers'][0]['byteLength']=len(o);j=json.dumps(J,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    return base64.b64encode(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(o),len(j),0x4E4F534A)+j+struct.pack('<II',len(o),0x4E4942)+o).decode()
M=dict(outline=b('gunslinger_outline'),plain=b('gunslinger'),mug=b('revolver'))
i=h.index('<script>const M=')+16;j=h.index('</script>',i);h=h[:i]+json.dumps(M)+h[j:]
i=h.index('<title>');j=h.index('\n<script>window.createImageBitmap')
h=h[:i]+'<title>총잡이 3D 뷰어</title>\n<meta name="claude:search" content="Interactive 3D viewer for a faceted low-poly veteran gunslinger with a hat and poncho, arms crossed with two revolvers. Drag to rotate, zoom, switch between the signature pose, walk, run and A-pose, and choose the outlined or standard model or the revolver.">'+h[j:]
def R_(a,c):
    global h
    assert h.count(a)==1,(a,h.count(a));h=h.replace(a,c)
R_('<button data-a="">A포즈</button><button data-a="Idle">대기</button>','<button data-a="Idle" class="on">기본자세</button>');R_('<button data-a="Run">달리기</button>','<button data-a="Run">달리기</button><button data-a="APose">A포즈</button>')
R_('<button data-m="ps1">PS1 810</button>','');R_('<button data-m="mug">맥주잔</button><button data-m="pouch">파우치</button>','<button data-m="mug">리볼버</button>')
R_('$h("outline");','Xc="Idle";$h("outline");');R_('n?.1:.82','n?.02:.88');R_('n?.2:1.1','n?.9:1.1')
open(R+'viewer.html','w').write(h)
