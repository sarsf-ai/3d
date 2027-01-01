"""8x upscale of the drawings in ref/sheet.png on the CPU -> ref/art_8x.webp (crop from sheet pixel 155,142)
python3 tools/upscale.py realesr-animevideov3.pth     (weights: github.com/xinntao/Real-ESRGAN, release v0.2.5.0; needs onnx, onnxruntime)"""
import os,sys,io,zipfile,pickle,cv2,numpy as np,onnx,onnxruntime as ort
from onnx import helper as H,numpy_helper as N
R=os.path.dirname(os.path.abspath(__file__))+'/../';z=zipfile.ZipFile(sys.argv[1]);root=next(n for n in z.namelist() if n.endswith('data.pkl'))[:-8]
class U(pickle.Unpickler):      # reads tensors only; anything else in the file is refused
    def find_class(s,m,n):
        if n=='_rebuild_tensor_v2':return lambda st,o,sz,sr,*a:np.lib.stride_tricks.as_strided(st[o:],sz,[i*4 for i in sr]).copy()
        if n=='OrderedDict':
            import collections;return collections.OrderedDict
        if n=='FloatStorage':return 'f'
        raise pickle.UnpicklingError(m+'.'+n)
    def persistent_load(s,p):return np.frombuffer(z.read(root+'data/'+p[2]),np.float32)
W=U(io.BytesIO(z.read(root+'data.pkl'))).load();W=W.get('params',W);ids=sorted({int(k.split('.')[1]) for k in W});nd=[];ini=[];x='x'
for i in ids:
    w=W[f'body.{i}.weight'];o=f'h{i}'
    if w.ndim==4:ini+=[N.from_array(w,f'w{i}'),N.from_array(W[f'body.{i}.bias'],f'b{i}')];nd.append(H.make_node('Conv',[x,f'w{i}',f'b{i}'],[o],pads=[1]*4))
    else:ini.append(N.from_array(w.reshape(-1,1,1),f'w{i}'));nd.append(H.make_node('PRelu',[x,f'w{i}'],[o]))
    x=o
ini.append(N.from_array(np.array([1,1,4,4],np.float32),'sc'))
nd+=[H.make_node('DepthToSpace',[x],['u'],blocksize=4,mode='CRD'),H.make_node('Resize',['x','','sc'],['n'],mode='nearest',coordinate_transformation_mode='asymmetric',nearest_mode='floor'),H.make_node('Add',['u','n'],['y'])]
f=lambda n:H.make_tensor_value_info(n,1,[1,3,None,None]);m=H.make_model(H.make_graph(nd,'g',[f('x')],[f('y')],ini),opset_imports=[H.make_opsetid('',17)],ir_version=8)
S=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
def up(im,T=480,P=16):
    """4x, in overlapping tiles"""
    h,w=im.shape[:2];o=np.zeros((h*4,w*4,3),np.uint8);q=cv2.copyMakeBorder(im,P,P,P,P,cv2.BORDER_REPLICATE)
    for y in range(0,h,T):
        for x in range(0,w,T):
            t=q[y:y+T+2*P,x:x+T+2*P,::-1].transpose(2,0,1)[None].astype(np.float32)/255;r=S.run(None,{'x':t})[0][0].clip(0,1).transpose(1,2,0)[4*P:-4*P,4*P:-4*P,::-1]*255;o[y*4:y*4+r.shape[0],x*4:x*4+r.shape[1]]=r.round()
    return o
im=cv2.imread(R+'ref/sheet.png')[142:695,155:1300];o=cv2.resize(up(up(im)),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)      # the crop that holds the three views and the weapons
cv2.imwrite(R+'ref/art_8x.webp',o,[cv2.IMWRITE_WEBP_QUALITY,94]);print(im.shape,o.shape,'mean error at 1x %.2f'%np.abs(cv2.resize(o,im.shape[1::-1],interpolation=cv2.INTER_AREA).astype(float)-im).mean())
