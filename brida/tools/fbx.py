import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
import bpy
for f in('brida','brida_ps1_810tris','brida_outline','beer_mug','pouch'):
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.fbx(filepath=ROOT+f+'.fbx')
    M=[o for o in bpy.data.objects if o.type=='MESH'];print('FBX',f,[(o.name,len(o.data.polygons),[round(d,2) for d in o.dimensions],len(o.vertex_groups),sum(not v.groups for v in o.data.vertices)) for o in M],[a.name for a in bpy.data.actions],[(i.name,tuple(i.size)) for i in bpy.data.images])
