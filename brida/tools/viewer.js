import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
const r=new T.WebGLRenderer({antialias:true});r.setPixelRatio(Math.min(devicePixelRatio,2));document.body.prepend(r.domElement);const s=new T.Scene();s.background=new T.Color(0xf4f0e4);
const c=new T.PerspectiveCamera(30,1,.01,50);c.position.set(1.1,1.1,3.6);const o=new OrbitControls(c,r.domElement);o.target.set(0,.82,0);o.enableDamping=true;
const g=new T.GridHelper(4,20,0xb9b2a0,0xdcd6c6);s.add(g);let cur,mx,anims=[],clip='';const L=new GLTFLoader(),ck=new T.Clock();
const fit=()=>{r.setSize(innerWidth,innerHeight);c.aspect=innerWidth/innerHeight;c.fov=c.aspect<.8?42:30;c.updateProjectionMatrix()};addEventListener('resize',fit);fit();
async function load(k){const b=Uint8Array.from(atob(M[k]),x=>x.charCodeAt(0)).buffer,m=await L.parseAsync(b,'');if(cur)s.remove(cur);cur=m.scene;anims=m.animations;cur.traverse(x=>x.frustumCulled=false);s.add(cur);mx=new T.AnimationMixer(cur);if(clip)play(clip);
const p=k=='mug'||k=='pouch';o.target.set(0,p?.1:.82,0);c.position.set(p?.2:1.1,p?.25:1.1,p?.6:3.6)}
function play(n){clip=n;mx.stopAllAction();const a=anims.find(x=>x.name==n);if(a)mx.clipAction(a).play()}
for(const b of document.querySelectorAll('button'))b.onclick=()=>{for(const q of b.parentNode.children)q.className='';b.className='on';b.dataset.m?load(b.dataset.m):play(b.dataset.a)};
load('outline');r.setAnimationLoop(()=>{const d=ck.getDelta();mx&&mx.update(d);o.update();r.render(s,c)});
