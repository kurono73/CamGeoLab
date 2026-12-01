"""Real native distortion maps, mask timing and safe one-way sync; no installs."""
from pathlib import Path
import importlib,json,subprocess,sys,os
import bpy,numpy as np,addon_utils

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'test_output/native_lens_masks'/bpy.app.version_string.split()[0]
OUT.mkdir(parents=True,exist_ok=True)
# Load the extension directly, preserving the production configuration.
sys.path.insert(0,str(ROOT))
addon_utils.enable('camgeolab',default_set=True)
addon=importlib.import_module('camgeolab')
tools=addon.scene_tools;lenses=tools.scene_native_lens;masks=tools.scene_masks
scene=bpy.context.scene;p=scene.camgeolab_scene
for i in range(1,8):
    image=bpy.data.images.new('Mask fixture',width=128,height=96)
    yy,xx=np.mgrid[:96,:128]
    pixels=np.ones((96,128,4),np.float32);pixels[...,:3]=(xx[...,None]>(30+i))
    image.pixels.foreach_set(pixels.ravel());image.filepath_raw=str(OUT/f'mask.{i:04d}.png')
    image.file_format='PNG';image.save();bpy.data.images.remove(image)
clip=bpy.data.movieclips.load(str(OUT/'mask.0001.png'))
mask=bpy.data.movieclips.load(str(OUT/'mask.0001.png'),check_existing=False)
clip.frame_start=101;clip.frame_offset=1
p.clip=clip;p.source_type='CLIP';p.fusion_mask_source='CLIP';p.fusion_mask_clip=mask
mask.tracking.tracks.new(name='Keep mask track',frame=1)
clip.tracking.camera.distortion_model='NUKE';clip.tracking.camera.nuke_k1=.04
if hasattr(clip.tracking.camera,'nuke_p1'):clip.tracking.camera.nuke_p1=.015
before_scene=scene.as_pointer();before_nodes=scene.use_nodes
before_camera=scene.camera.matrix_world.copy();before_tracks=len(mask.tracking.tracks)
assert len(masks.differences(clip,mask))==2
assert bpy.ops.camgeolab.sync_mask_clip()=={'FINISHED'}
assert not masks.differences(clip,mask)
assert len(mask.tracking.tracks)==before_tracks
assert lenses.camera_settings(clip)==lenses.camera_settings(mask)
baseviews=[dict(entry=dict(frame=frame)) for frame in (101,103,105)]
descriptor=masks.settings(bpy.context,tools)
maskviews=masks.views(bpy.context,baseviews,descriptor)
assert [Path(v['file'][0]).name for v in maskviews]==['mask.0002.png','mask.0004.png','mask.0006.png']
# Image masks use native ImageUser timing, including cycles, independently of
# filename numbering in the main Clip; these pixels are already undistorted.
p.fusion_mask_source='IMAGE';p.fusion_mask_image=bpy.data.images.load(str(OUT/'mask.0001.png'))
p.fusion_mask_image.source='SEQUENCE';user=p.fusion_mask_settings.image_user
user.frame_start=101;user.frame_offset=1;user.frame_duration=4;user.use_cyclic=True
descriptor=masks.settings(bpy.context,tools)
imageviews=masks.views(bpy.context,baseviews,descriptor)
assert [Path(v['file'][0]).name for v in imageviews]==['mask.0002.png','mask.0004.png','mask.0002.png']
assert all(v['lens'] is None for v in imageviews)
p.fusion_mask_source='CLIP'
cam=clip.tracking.camera
for model,coefficient in (('POLYNOMIAL','k1'),('DIVISION','division_k1'),('NUKE','nuke_k1'),('BROWN','brown_k1')):
    cam.distortion_model=model
    setattr(cam,coefficient,.07)
    if model=='BROWN':cam.brown_p1=.01
    lens=lenses.native_lens(clip,OUT/'cache')
    assert lens['backend']=='BLENDER_NATIVE'
    lenspath=Path(lens['map_path']);lenspath.unlink(missing_ok=True)
    points=np.array([[40.5,32.5],[64.5,48.5],[90.5,60.5]])
    mapped=lenses.raw_pixels(points,lens)
    assert np.isfinite(mapped).all() and np.max(abs(mapped-points))>.001,(model,mapped)
    stamp=lenspath.stat().st_mtime_ns
    np.testing.assert_allclose(lenses.raw_pixels(points,lens),mapped)
    assert lenspath.stat().st_mtime_ns==stamp
    io_python=next((arg.split('=',1)[1] for arg in sys.argv if arg.startswith('--io-python=')),None)
    if io_python:
        job=dict(snapshot=dict(source=addon.clip_source(clip),entry=dict(source_index=2),
                               intrinsics=[*lens['f'],*lens['c']],lens=lens),max_edge=64)
        request=OUT/'prepare.json';request.write_text(json.dumps(job),encoding='utf-8')
        code=('import sys,json;sys.path.insert(0,'+repr(str(ROOT/'camgeolab'))+');'
              'from scene_worker import prepare;'
              'rgb,valid,k=prepare(json.load(open(sys.argv[1])));'
              'assert rgb.shape==(48,64,3);assert valid.sum()>1000;assert k[2:]==[32,24]')
        subprocess.run([io_python,'-c',code,str(request)],check=True)
    assert scene.as_pointer()==before_scene and scene.use_nodes==before_nodes
    assert scene.camera.matrix_world==before_camera
    print('NATIVE_LENS_OK',model,flush=True)
# Zero coefficients bypass map rendering, regardless of inactive model values.
cam.distortion_model='DIVISION';cam.division_k1=cam.division_k2=0
assert 'backend' not in lenses.native_lens(clip,OUT/'cache')
# Native maps are not approximate formulas for Nuke extra/Brown coefficients.
cam.distortion_model='BROWN';first=lenses.native_lens(clip,OUT/'cache')
cam.brown_p1+=.005;second=lenses.native_lens(clip,OUT/'cache')
assert first['map_path']!=second['map_path']
mask.frame_start=100;assert 'Mask timing differs from the input Clip' in masks.differences(clip,mask)
print('NATIVE_LENS_MASKS_OK',bpy.app.version_string,flush=True)
addon_utils.disable('camgeolab',default_set=True)
