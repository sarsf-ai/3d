import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
window.shot=async(b64,W,H,o)=>{const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(W,H);document.body.innerHTML='';document.body.appendChild(r.domElement);
const bin=Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer;const g=await new GLTFLoader().parseAsync(bin,'');const s=new T.Scene();s.background=new T.Color(o.bg??0xf4f0e4);s.add(g.scene);
g.scene.traverse(m=>{if(m.isMesh)m.frustumCulled=false});
r.setScissorTest(true);const n=o.v.length,w=W/n;
o.v.forEach((v,i)=>{let mx=null;if(v.a){mx=new T.AnimationMixer(g.scene);mx.clipAction(g.animations.find(c=>c.name==v.a)).play();mx.setTime(v.t)}
const h=v.h??1.75,c=new T.OrthographicCamera(-h*w/H/2,h*w/H/2,h/2,-h/2,.01,50),y=v.y*Math.PI/180,p=(v.p??0)*Math.PI/180;const q=new T.Vector3(v.cx??0,v.cy??.82,v.cz??0);
c.position.set(q.x+5*Math.sin(y)*Math.cos(p),q.y+5*Math.sin(p),q.z+5*Math.cos(y)*Math.cos(p));c.lookAt(q);r.setViewport(i*w,0,w,H);r.setScissor(i*w,0,w,H);r.render(s,c);if(mx){mx.stopAllAction()}});
return g.animations.map(a=>a.name+':'+a.duration.toFixed(2))}
