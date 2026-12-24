import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
import base64,json,zipfile,glob,os,subprocess
D=os.path.abspath(ROOT)+'/';os.chdir(D)
h=open('viewer.html').read();a=h.index('<script>const M=')+16;b=h.index('</script>',a)
m={k:base64.b64encode(open(D+f+'.glb','rb').read()).decode() for k,f in dict(outline='brida_outline',plain='brida',ps1='brida_ps1_810tris',mug='beer_mug',pouch='pouch').items()}
open('viewer.html','w').write(h[:a]+json.dumps(m)+h[b:])
import bpy
bpy.ops.wm.open_mainfile(filepath=D+'brida.blend');bpy.ops.file.pack_all();bpy.ops.wm.save_mainfile()
for f in glob.glob('*.blend1')+['brida_game_assets.zip']:
    if os.path.exists(f):os.remove(f)
z=zipfile.ZipFile('brida_game_assets.zip','w',zipfile.ZIP_DEFLATED)
for f in glob.glob('*.glb')+glob.glob('*.fbx')+['brida.blend']+glob.glob('textures/*'):z.write(f,'brida/'+f)
z.close()
