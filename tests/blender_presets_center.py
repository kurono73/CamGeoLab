"""Native popover preset roundtrips and centered calibration lens application."""
from pathlib import Path
import importlib,sys,uuid,json,io,time,shutil
from unittest.mock import Mock
import bpy,addon_utils,numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'test_output/presets_center'/bpy.app.version_string.split()[0];OUT.mkdir(parents=True,exist_ok=True)
repo=OUT/'extensions';shutil.copytree(ROOT/'camgeolab',repo/'camgeolab',dirs_exist_ok=True)
bpy.context.preferences.extensions.repos.new(name='Preset Center Test',module='preset_center_test',custom_directory=str(repo))
module='bl_ext.preset_center_test.camgeolab';addon_utils.enable(module,default_set=True)
addon=importlib.import_module(module);presets=addon.presets
scene=bpy.context.scene;p=scene.camgeolab;c=scene.camgeolab_scene
# All persisted names must correspond to live properties, including mask mode.
for name in presets.VALUES:getattr(p,name)
for name in presets.SCENE_VALUES:getattr(c,name)
for kind,props,operator,panel,values,key,expected,changed in (
        ('workflow',p,bpy.ops.camgeolab.preset_add,'CAMGEOLAB_PT_presets',presets.VALUES,'sample_count',7,3),
        ('scene',c,bpy.ops.camgeolab.scene_preset_add,'CAMGEOLAB_PT_scene_presets',presets.SCENE_VALUES,'fusion_tolerance',.08,.15)):
    name='CamGeoLab_Host_'+uuid.uuid4().hex
    setattr(props,key,expected)
    assert operator(name=name)=={'FINISHED'}
    folder=Path(bpy.utils.user_resource('SCRIPTS',path='presets/camgeolab/'+kind))
    path=folder/(presets.CAMGEOLAB_OT_preset_add.as_filename(name)+'.py')
    try:
        assert path.is_file()
        text=path.read_text();assert all('p.'+key+' =' in text for key in values)
        assert 'fusion_mask_image =' not in text and 'fusion_mask_clip =' not in text
        setattr(props,key,changed)
        assert bpy.ops.script.execute_preset(filepath=str(path),menu_idname=panel)=={'FINISHED'}
        assert abs(getattr(props,key)-expected)<1e-6
        # This is the per-entry X button used by Blender's native popover.
        assert operator(name=path.stem,remove_name=True)=={'FINISHED'}
        assert not path.exists()
    finally:
        path.unlink(missing_ok=True)
image=bpy.data.images.new('Calibration fixture',width=128,height=96)
image.pixels.foreach_set(np.ones(128*96*4,np.float32));image.filepath_raw=str(OUT/'clip.png')
image.file_format='PNG';image.save();bpy.data.images.remove(image)
clip=bpy.data.movieclips.load(str(OUT/'clip.png'));tracking=clip.tracking.camera
tracking.focal_length_pixels=100
row=dict(frame=1,width=128,height=96,fx=100,fy=100,sensor_width_mm=36,focal_mm=28.125,k1=.01,k2=0)
p.apply_pose=p.setup_background=p.set_resolution=p.apply_camera_position=False
for focal,distortion,model in ((True,False,'pinhole'),(False,True,'radial'),(False,False,'radial'),(False,True,'pinhole')):
    p.apply_lens=focal;p.apply_distortion=distortion
    tracking.principal_point=(.1,-.08)
    scene.camera.data.shift_x=.1;scene.camera.data.shift_y=-.08
    addon.apply_result(bpy.context,clip,row,p,model)
    assert tuple(tracking.principal_point)==(0,0)
    assert scene.camera.data.shift_x==scene.camera.data.shift_y==0
# Successful calculation/cache loading alone must not modify optical centers.
tracking.principal_point=(.1,-.08);tracking.k1=.05
scene.camera.data.shift_x=.1;scene.camera.data.shift_y=-.08
complete=dict(row,label='1',source_index=0,cx=64,cy=48,pitch_deg=0,roll_deg=0,hfov_deg=65,vfov_deg=51,k1=0)
document=dict(schema_version=1,source=addon.clip_source(clip),settings=dict(camera_model='pinhole'),results=[complete])
folder=OUT/'completion';folder.mkdir(exist_ok=True)
(folder/'output.json').write_text(json.dumps(document),encoding='utf-8')
addon.cache_tools.request_refresh=lambda:None
for apply in (False,True):
    addon._job=dict(action='calibrate',process=Mock(poll=Mock(return_value=0)),folder=folder,
                    owner=clip,scene=scene,camera=scene.camera,auto_apply=apply,apply_settings=p,
                    auto_export=False,log_handle=io.StringIO(),started=time.monotonic(),pipeline_started=time.perf_counter())
    addon.poll_job()
    assert not addon._live_message.startswith('Failed'),addon._live_message
    if apply:
        assert tuple(tracking.principal_point)==(0,0)
        assert scene.camera.data.shift_x==scene.camera.data.shift_y==0
    else:
        np.testing.assert_allclose(tracking.principal_point,(.1,-.08),atol=1e-6)
        assert abs(scene.camera.data.shift_x-.1)<1e-6
    assert abs(tracking.k1-.05)<1e-6,'Pinhole changed unestimated distortion'
print('PRESETS_CENTER_OK',bpy.app.version_string,flush=True)
addon_utils.disable(module,default_set=True)
