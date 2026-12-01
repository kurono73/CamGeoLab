"""Factory-startup Blender child: native Movie Distortion -> inverse UV map."""
from pathlib import Path
import json
import sys
import uuid
import bpy
import numpy as np


def run(spec):
    clip=bpy.data.movieclips.load(spec['source'])
    if list(clip.size)!=spec['size']:raise ValueError('Clip dimensions changed during lens correction')
    for key,value in spec['settings'].items():setattr(clip.tracking.camera,key,value)
    w,h=spec['size']
    scene=bpy.data.scenes.new('CamGeoLab Native Lens')
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=1;scene.cycles.use_denoising=False
    scene.render.threads_mode='FIXED';scene.render.threads=2
    camera=bpy.data.objects.new('Map Camera',bpy.data.cameras.new('Map Camera'))
    scene.collection.objects.link(camera);scene.camera=camera
    scene.render.resolution_x=w;scene.render.resolution_y=h;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
    scene.render.image_settings.color_mode='RGBA';scene.render.film_transparent=True
    image=bpy.data.images.new('Source Coordinates',width=w,height=h,alpha=True,float_buffer=True)
    image.colorspace_settings.name='Non-Color'
    rgba=np.ones((h,w,4),np.float32)
    rgba[...,0]=(np.arange(w,dtype=np.float32)+.5)/w
    rgba[...,1]=1-(np.arange(h,dtype=np.float32)[:,None]+.5)/h;rgba[...,2]=0
    image.pixels.foreach_set(rgba.ravel());image.update();del rgba
    if hasattr(scene,'compositing_node_group'):
        tree=bpy.data.node_groups.new('Native Lens Map','CompositorNodeTree');scene.compositing_node_group=tree
        tree.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
        target=tree.nodes.new('NodeGroupOutput')
    else:
        scene.use_nodes=True;tree=scene.node_tree;tree.nodes.clear();target=tree.nodes.new('CompositorNodeComposite')
    source=tree.nodes.new('CompositorNodeImage');source.image=image
    distortion=tree.nodes.new('CompositorNodeMovieDistortion');distortion.clip=clip
    if hasattr(distortion,'distortion_type'):distortion.distortion_type='UNDISTORT'
    else:distortion.inputs['Type'].default_value='Undistort'
    tree.links.new(source.outputs['Image'],distortion.inputs['Image'])
    tree.links.new(distortion.outputs['Image'],target.inputs[0])
    output=Path(spec['output']);temporary=output.parent/(uuid.uuid4().hex+'.exr')
    try:
        scene.render.filepath=str(temporary)
        bpy.ops.render.render(write_still=True,scene=scene.name)
        result=bpy.data.images.load(str(temporary),check_existing=False)
        pixels=np.empty((h,w,4),np.float32)
        result.pixels.foreach_get(pixels.ravel());pixels=pixels[::-1]
        valid=(pixels[...,3]>.999)&np.isfinite(pixels).all(-1)
        # RG encodes top-down source coordinates in normalized edge units.
        coordinates=pixels[...,:2]*np.array([w,h],np.float32)
        archive=output.parent/(uuid.uuid4().hex+'.npz')
        try:
            np.savez_compressed(archive,pixels=coordinates,valid=valid)
            archive.replace(output)
        finally:archive.unlink(missing_ok=True)
    finally:temporary.unlink(missing_ok=True)


if __name__=='__main__':
    run(json.loads(Path(sys.argv[sys.argv.index('--')+1]).read_text(encoding='utf-8')))
