"""Scene / Mesh workflow in the 3D View. Reads live Blender data at each stage."""
import atexit
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid
from functools import wraps

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector

from .core import source_index, sequence_path, write_json
from .runtime_support import environment_python, stop_process_tree, identity
from .scene_config import MOGE_COMMIT, MODEL, MODEL_REVISION, SCENE_SCHEMA, DA3_COMMIT, DA3_MODEL, DA3_REVISION, DA3_BUILD, DA3_SCHEMA, FUSION_SCHEMA
from . import scene_tracks, scene_views, scene_inputs, scene_masks, scene_native_lens, task_logging
from .scene_geometry import fit_bundle_scale, mesh_arrays, adaptive_mesh_arrays,limited_mesh_arrays
from .scene_surfaces import surface_mesh
from .scene_limits import validate_support
from .translations import text as tr

_job = None
_message = ''
_background_choices = []
_operation = None


def finish_operation():
    global _operation
    operation=_operation;_operation=None
    if not operation or operation.get('failed'):return
    elapsed=time.perf_counter()-operation['started']
    operation['scene'].camgeolab_scene.total_seconds=elapsed
    for obj in operation['generated']:
        if obj.name in bpy.data.objects:
            data=json.loads(obj['camgeolab_scene']);data['total_processing_seconds']=elapsed
            obj['camgeolab_scene']=json.dumps(data,ensure_ascii=False)
    task_logging.record(main(),'Reconstruction total',dict(total_processing_seconds=elapsed))


def timed_scene(execute):
    @wraps(execute)
    def wrapped(self,context):
        global _operation
        if getattr(self,'repair',False):return execute(self,context)
        outer=_operation is None
        if outer:_operation=dict(started=time.perf_counter(),scene=context.scene,generated=[])
        try:
            status=execute(self,context)
            if status!={'FINISHED'} and _operation:_operation['failed']=True
            return status
        except Exception:
            if _operation:_operation['failed']=True
            raise
        finally:
            if outer and not busy():finish_operation()
    return wrapped


def main():
    return importlib.import_module(__package__)


def busy():
    return _job is not None


def current_clip(context):
    props = context.scene.camgeolab_scene
    if props.source_type=='IMAGE':return scene_inputs.image(props)
    space = context.space_data
    if space and space.type == 'CLIP_EDITOR':
        return space.clip
    if props.clip:
        return props.clip
    if context.scene.active_clip:
        return context.scene.active_clip
    camera = context.scene.camera
    if camera:
        return next((bg.clip for bg in camera.data.background_images if bg.source == 'MOVIE_CLIP' and bg.clip), None)
    return None


def scene_input_ready(context):
    clip=current_clip(context);camera=context.scene.camera
    space=getattr(context,'space_data',None)
    props=context.scene.camgeolab_scene
    explicit=clip if props.source_type=='IMAGE' else props.clip or (space and space.type=='CLIP_EDITOR' and space.clip)
    valid=(clip and clip.source in {'FILE','SEQUENCE','MOVIE'} and bool(clip.filepath)
           if props.source_type=='IMAGE' else clip and clip.size[0]>0 and clip.size[1]>0)
    return bool(explicit and valid and camera and camera.data.type=='PERSP')


def scene_idle():
    return not busy() and main()._job is None and not main().cache_tools.busy()


def needs_mesh_environment(props):
    return (props.depth_method=='DA3' and scene_inputs.animated(props) and props.frame_mode!='CURRENT'
            and props.mesh_source=='FUSED' and props.output_kind!='POINTS'
            and (props.mesh_method=='VOLUME' or props.grid_cleanup))


def scene_environment(context):
    """Inspect installation markers without launching Python or changing Blender data."""
    props=context.scene.camgeolab_scene;prefs=main().preferences()
    root=Path(bpy.path.abspath(prefs.runtime_path))
    external=props.depth_method=='EXTERNAL';da3=props.depth_method=='DA3'
    runtime=root.with_name(root.name+('-scene-io' if external else '-da3' if da3 else '-moge'))
    python=environment_python(runtime)
    if external and main().environment_ready(context,'pinhole'):
        return dict(ready=True,runtime=root,python=main().runtime_python(prefs),mesh=False)
    expected={'commit':'scene-io-v1' if external else DA3_COMMIT if da3 else MOGE_COMMIT,
              'identity':identity(runtime,main().bootstrap_python(),False if external else prefs.cuda)}
    if da3:expected['adapter']=DA3_BUILD
    marker=runtime/('scene_io.json' if external else 'da3_build.json' if da3 else 'moge_build.json')
    mesh=needs_mesh_environment(props)
    try:
        ready=python.is_file() and json.loads(marker.read_text(encoding='utf-8'))==expected
        if ready and mesh:
            from .scene_mesh_worker import MESH_PACKAGES
            mesh_root=runtime.with_name(runtime.name+'-mesh')
            mesh_expected=dict(schema=1,parent=str(runtime.resolve()),
                               python=expected['identity']['python_version'],packages=list(MESH_PACKAGES))
            ready=(environment_python(mesh_root).is_file()
                   and json.loads((mesh_root/'mesh_build.json').read_text(encoding='utf-8'))==mesh_expected)
    except (OSError,ValueError,TypeError):ready=False
    return dict(ready=bool(ready),runtime=runtime,python=python,mesh=mesh)


def camera_has_motion_source(camera):
    """Conservative UI hint; evaluated poses at Run remain authoritative."""
    while camera:
        anim=camera.animation_data
        if camera.constraints or (anim and (anim.action or anim.drivers or anim.nla_tracks)):return True
        camera=camera.parent
    return False


def lens_mismatch(context,clip):
    """Compare the current evaluated projection; do not change timeline or data."""
    if context.scene.camgeolab_scene.source_type=='IMAGE':return False
    camera=context.scene.camera
    if not clip or not camera or clip.size[0]<=0 or clip.size[1]<=0:return False
    if camera.data.type!='PERSP':return True
    tracking=scene_native_lens.tracking_parameters(clip)
    if tracking is None:return False
    deps=context.evaluated_depsgraph_get();evaluated=camera.evaluated_get(deps)
    w,h=clip.size;projection=evaluated.calc_matrix_camera(deps,x=w,y=h,scale_x=1,scale_y=1)
    scene_k=[projection[0][0]*w/2,projection[1][1]*h/2,(1-projection[0][2])*w/2,(1+projection[1][2])*h/2]
    return not np.allclose(scene_k,[*tracking['f'],*tracking['c']],rtol=1e-3,atol=.5)


def cached_scene_ready(context):
    clip=current_clip(context)
    return scene_idle() and scene_input_ready(context) and bool(clip.camgeolab_scene.result)


def camera_tracking(clip):
    return next((obj for obj in clip.tracking.objects if obj.is_camera), clip.tracking)


def snapshot(context):
    clip = current_clip(context)
    if not clip:
        raise ValueError('Choose a movie clip for Scene / Mesh')
    scene, props = context.scene, context.scene.camgeolab_scene
    camera = scene.camera
    if not camera or camera.data.type != 'PERSP':
        raise ValueError('A perspective scene camera is required')
    frame = scene.frame_current
    image_input=props.source_type=='IMAGE'
    source = scene_inputs.source(props,frame) if image_input else main().clip_source(clip)
    index = max(0,source['image_frame']-1) if image_input else source_index(frame, clip.frame_start, clip.frame_offset)
    if not image_input and (index < clip.frame_offset or index >= clip.frame_duration):
        raise ValueError('Current scene frame is outside the clip')
    w, h = clip.size
    if image_input and (not w or not h) and clip.source!='MOVIE':
        probe=bpy.data.images.load(source['frame_path'],check_existing=False)
        try:w,h=probe.size
        finally:bpy.data.images.remove(probe)
    if not w or not h:raise ValueError('Input image dimensions are unavailable')
    source.update(width=w,height=h)
    evaluated = camera.evaluated_get(context.evaluated_depsgraph_get())
    projection = evaluated.calc_matrix_camera(context.evaluated_depsgraph_get(), x=w, y=h, scale_x=1, scale_y=1)
    scene_k = [projection[0][0]*w/2, projection[1][1]*h/2, (1-projection[0][2])*w/2, (1+projection[1][2])*h/2]
    tracking = (dict(model='polynomial',k=[0,0,0],f=scene_k[:2],c=scene_k[2:],half=max(w,h)/2)
                if image_input else scene_native_lens.native_lens(clip,Path(bpy.path.abspath(main().preferences().runtime_path)).parent/'scene_cache'))
    lens = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in tracking.items()}
    clip_k = [*lens['f'], *lens['c']]
    lens_source='SCENE' if image_input else props.lens_source
    k = clip_k if lens_source == 'CLIP' else scene_k
    if abs(k[0]/k[1]-1) > 2e-3:
        raise ValueError('Scene / Mesh currently requires square pixels')
    if (lens_source == 'CLIP' or any(abs(v) > 1e-9 for v in lens['k'])) and not np.allclose(scene_k, clip_k, rtol=1e-3, atol=.5):
        raise ValueError('Scene and Clip lenses differ. Synchronize the lens settings before mesh creation')
    path = Path(source['frame_path']) if image_input else Path(source['path']) if source['type'] == 'MOVIE' else sequence_path(source['path'], index)
    stat = path.stat()
    return clip, {'source': source, 'entry': {'frame': frame, 'label': str(frame), 'source_index': index},
                  'intrinsics': k, 'lens': lens, 'file': [str(path), stat.st_size, stat.st_mtime_ns],
                  'lens_source': lens_source}, evaluated.matrix_world.normalized()


def fingerprint(shot):
    return hashlib.sha256(json.dumps(shot, sort_keys=True).encode()).hexdigest()


def raw_result(context, validate_views=False):
    clip, shot, matrix = snapshot(context)
    if not clip.camgeolab_scene.result:
        raise ValueError('Estimate or import depth first')
    data = json.loads(clip.camgeolab_scene.result)
    if data.get('da3_mode') == 'MULTI' and data.get('view_results'):
        frame = context.scene.frame_current
        view = next((view for view in data['view_results'] if view['snapshot']['entry']['frame'] == frame), None)
        if view is not None:
            data.update(view)
    if fingerprint(shot) != fingerprint(data['snapshot']):
        raise ValueError('Input frame or lens settings changed. Estimate or import depth again')
    if not Path(data['depth']).is_file() or not Path(data['texture']).is_file():
        raise ValueError('Depth cache is missing. Estimate or import depth again')
    if data.get('da3_mode') == 'MULTI':
        if not np.allclose(scene_views.camera_extrinsics(matrix), data['view_extrinsics'][data.get('target_view', 0)], rtol=1e-5, atol=1e-5):
            raise ValueError('DA3 camera pose changed; estimate depth again')
        if validate_views:
            sampling=data.get('sampling_views',data['views'])
            views, poses = scene_views.capture(context, importlib.import_module(__name__),
                                               [v['entry']['frame'] for v in sampling])
            if fingerprint(views) != fingerprint(sampling) or not np.allclose(poses, data.get('sampling_extrinsics',data['view_extrinsics']), rtol=1e-5, atol=1e-5):
                raise ValueError('DA3 sample images or cameras changed; estimate depth again')
    return data, matrix


def fusion_settings(context):
    p=context.scene.camgeolab_scene
    return {'resolution':p.fusion_resolution,'tolerance':p.fusion_tolerance,'min_views':p.fusion_min_views,
            'reject':p.fusion_reject,'motion':p.fusion_motion,'motion_pixels':p.fusion_motion_pixels,
            'confidence':p.fusion_confidence,'mask_input':scene_masks.settings(context,importlib.import_module(__name__)),
            'mask_invert':p.fusion_mask_invert,
            'mask_margin':p.fusion_mask_margin,'expand':True,'keep_borders':p.fusion_keep_borders,'mode':'SURFACES'}


def fusion_base(context,validate_views=False):
    """Resolve the middle cached camera independently of the timeline cursor."""
    clip=current_clip(context)
    if not clip or not clip.camgeolab_scene.result:return raw_result(context,validate_views)
    data=json.loads(clip.camgeolab_scene.result)
    if data.get('da3_mode')!='MULTI':return raw_result(context,validate_views)
    frame=data['views'][len(data['views'])//2]['entry']['frame']
    scene=context.scene;original,subframe=scene.frame_current,scene.frame_subframe
    try:
        scene.frame_set(frame)
        data,matrix=raw_result(context,validate_views)
        matrix=matrix.copy()
    finally:scene.frame_set(original,subframe=subframe)
    return data,matrix


def fusion_enabled(context,data):
    return context.scene.camgeolab_scene.mesh_source=='FUSED' and data.get('da3_mode')=='MULTI'


def fusion_files_present(data):
    paths=[data.get('depth',''),data.get('texture',''),data.get('surfaces','')]
    textures=data.get('surface_textures',[])
    return len(textures)==len(data.get('views',[])) and bool(textures) and all(Path(p).is_file() for p in paths+textures)


def cached_reference_data(clip):
    """Read-only UI lookup; never evaluate another timeline frame while drawing."""
    data=json.loads(clip.camgeolab_scene.result)
    if data.get('da3_mode')=='MULTI' and data.get('view_results'):
        frame=data['views'][len(data['views'])//2]['entry']['frame']
        view=next(v for v in data['view_results'] if v['snapshot']['entry']['frame']==frame)
        data.update(view)
    return data


def fused_cache_data(context,data):
    from .scene_fusion_worker import bundle_signature
    document=current_clip(context).camgeolab_scene.fusion_result
    if not document:raise ValueError('Fuse the background first')
    fused=json.loads(document);info=fused['fusion']
    if info.get('schema')!=FUSION_SCHEMA or info['source_key']!=data['key'] or info['settings']!=fusion_settings(context) or fused['snapshot']!=data['snapshot']:
        raise ValueError('Fusion inputs changed; fuse the background again')
    if info.get('bundle_stamp')!=bundle_signature(data):raise ValueError('Depth cache changed; fuse the background again')
    if info['masks']!=scene_masks.views(context,data['views'],info['settings']['mask_input']):raise ValueError('Exclusion masks changed; run fusion again')
    if not fusion_files_present(fused):raise ValueError('Depth cache is missing. Estimate or import depth again')
    return fused


def result(context,validate_views=False):
    data,matrix=(fusion_base(context,validate_views) if context.scene.camgeolab_scene.mesh_source=='FUSED'
                 else raw_result(context,validate_views))
    if fusion_enabled(context,data):
        data=fused_cache_data(context,data)
    return data,matrix


def load_depth(context, refine=False):
    data, matrix = result(context, validate_views=True)
    with np.load(data['depth'], allow_pickle=False) as archive:
        depth, valid = archive['depth'].copy(), archive['valid'].astype(bool)
    props = context.scene.camgeolab_scene
    if props.mask:
        image = props.mask
        if tuple(image.size) != (data['width'], data['height']):
            raise ValueError('Mask image dimensions must match the cached depth')
        if image.source not in ('FILE', 'GENERATED'):
            raise ValueError('Use a still image as the mesh mask')
        pixels = image_pixels(image)
        included = pixels[::-1, :, 0] > props.mask_threshold
        valid &= ~included if props.invert_mask else included
    if refine and props.source_type=='IMAGE':
        props.refinement_info=json.dumps({'status':'Image input uses manual depth scale','frame':context.scene.frame_current})
    elif refine and data.get('scene_units') and not props.da3_track_refine:
        props.refinement_info = json.dumps({'status': 'DA3 uses the supplied scene camera scale', 'frame': context.scene.frame_current})
    elif refine and props.track_refine != 'OFF':
        depth, _info = scene_tracks.apply(context, data, matrix, depth, valid, importlib.import_module(__name__))
    return data, matrix, depth, valid


def redraw():
    main().redraw()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def launch(job, python):
    global _job, _message
    if main().cache_tools.busy():raise ValueError('Wait for cache storage to finish')
    folder = Path(bpy.utils.extension_path_user(__package__, path='scene_jobs', create=True))/uuid.uuid4().hex
    folder.mkdir()
    job.update(output=str(folder/'output.json'), status=str(folder/'status.json'))
    write_json(folder/'job.json', {k: v for k, v in job.items() if k not in ('owner', 'next', 'python', 'scene', 'camera')})
    payload=json.loads((folder/'job.json').read_text(encoding='utf-8'))
    started=task_logging.begin(main(),job['action'],payload,[str(python),str(Path(__file__).with_name('scene_worker.py')),str(folder/'job.json')])
    log = (folder/'process.log').open('w', encoding='utf-8')
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DOWNLOAD_TIMEOUT='60')
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    try:
        process = subprocess.Popen([str(python), str(Path(__file__).with_name('scene_worker.py')), str(folder/'job.json')],
                                   stdout=log, stderr=subprocess.STDOUT, env=env,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                   start_new_session=os.name != 'nt')
    except Exception as exc:
        task_logging.error(main(),'Launch: '+job['action'],exc)
        log.close()
        raise
    _job = dict(job, process=process, log=log,started=started)
    _message = 'Preparing scene data'
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=.4)


def finish_mesh(context, clip, camera, fusion_ready=False):
    global _message
    if current_clip(context) != clip or context.scene.camera != camera:
        raise ValueError('Scene source or camera changed; create the mesh manually')
    data,_matrix=(fusion_base(context,validate_views=True) if context.scene.camgeolab_scene.mesh_source=='FUSED'
                  else raw_result(context,validate_views=True))
    if fusion_enabled(context,data) and not fusion_ready:
        if bpy.ops.camgeolab.scene_fuse(build=True)!={'FINISHED'}:
            raise ValueError('Background fusion failed; inspect the last log')
        return
    result(context)  # Revalidate current frame and lens before making any geometry.
    if bpy.ops.camgeolab.scene_mesh(project=context.scene.camgeolab_scene.auto_project) != {'FINISHED'}:
        raise ValueError('Mesh creation failed; adjust the geometry settings')
    if busy():return
    if context.scene.camgeolab_scene.auto_project and context.scene.camgeolab_scene.output_kind!='POINTS':
        if bpy.ops.camgeolab.scene_projection() != {'FINISHED'}:
            raise ValueError('Projection failed; apply it manually')
    _message = 'Scene / Mesh complete'


def poll():
    global _job, _message
    if not _job:
        return None
    job = _job
    try:
        status = Path(job['status'])
        if status.is_file():
            try:
                _message = json.loads(status.read_text(encoding='utf-8'))['message']
                if _message!=job.get('_logged_message'):
                    task_logging.record(main(),'Progress: '+job['action'],{'message':_message})
                    job['_logged_message']=_message
            except (OSError, ValueError):
                pass
        code = job['process'].poll()
        if code is None:
            redraw()
            return .4
        job['log'].close()
        task_logging.complete(main(),job,code,Path(job['output']).parent/'process.log')
        output = Path(job['output'])
        data = json.loads(output.read_text(encoding='utf-8')) if output.is_file() else {}
        if code or 'error' in data:
            raise ValueError(data.get('error', 'Scene worker failed; open the last log'))
        task_logging.result(main(),job['action'],data)
        main().cache_tools.request_refresh()
        _job = None
        if job['action']=='reconstruct':
            write_json(Path(job['result_dir'])/'result.json',data)
            if bpy.context.scene!=job['scene'] or current_clip(bpy.context)!=job['owner'] or bpy.context.scene.camera!=job['camera']:
                raise ValueError('Scene source or camera changed; create the mesh manually')
            live,_matrix=result(bpy.context,validate_views=True)
            props=bpy.context.scene.camgeolab_scene
            if mesh_request(bpy.context,live)['key']!=job['key']:
                raise ValueError('Mesh settings changed; create the mesh again')
            if bpy.ops.camgeolab.scene_mesh()!={'FINISHED'}:
                raise ValueError('Mesh creation failed; adjust the geometry settings')
            if job.get('project') and props.output_kind!='POINTS' and bpy.ops.camgeolab.scene_projection()!={'FINISHED'}:
                raise ValueError('Projection failed; apply it manually')
            _message='Scene / Mesh complete';redraw();return None
        if job.get('next'):
            launch(job['next'], job['python'])
            return .4
        if job['action']=='mesh_setup':
            _message='Reconstruction packages ready'
        elif job['action'] == 'setup':
            _message = 'Reconstruction packages ready'
        else:
            if job['action']=='fuse':
                job['owner'].camgeolab_scene.fusion_result=json.dumps(data,ensure_ascii=False)
            else:
                job['owner'].camgeolab_scene.result = json.dumps(data, ensure_ascii=False)
            write_json(Path(job['result_dir'])/'result.json', data)
            _message = 'Depth ready'
            if job.get('backend') == 'DA3' and bpy.context.scene == job['scene'] and current_clip(bpy.context) == job['owner'] and bpy.context.scene.camera == job['camera']:
                if bpy.context.scene.frame_current == job.get('original_frame') and bpy.context.scene.frame_current!=data['snapshot']['entry']['frame']:
                    main().set_display_frame(bpy.context,data['snapshot']['entry']['frame'])
                elif bpy.context.scene.frame_current != job.get('original_frame'):
                    job['build']=False
                    _message='Depth ready; frame changed, create the mesh manually'
            if job.get('build'):
                try:
                    if bpy.context.scene != job['scene']:
                        raise ValueError('Scene source or camera changed; create the mesh manually')
                    finish_mesh(bpy.context, job['owner'], job['camera'],fusion_ready=job['action']=='fuse')
                except Exception as exc:
                    if _operation:_operation['failed']=True
                    _message = 'Depth ready; mesh stage stopped: '+str(exc)
    except Exception as exc:
        if _operation:_operation['failed']=True
        task_logging.error(main(),'Scene worker',exc)
        _message = 'Failed: '+str(exc)
        if job['process'].poll() is None:
            stop_process_tree(job['process'])
        if not job['log'].closed:
            job['log'].close()
        _job = None
    finally:
        if not busy():finish_operation()
    redraw()
    return .4 if _job else None


@persistent
def cancel(_unused=None):
    global _job, _message, _operation
    _operation=None
    if _job:
        stop_process_tree(_job['process'])
        _job['log'].close()
        _job = None
        _message = 'Cancelled; previous depth retained'


def sync_frame_mode(self,context):
    if self.frame_mode!='CURRENT' and self.get('_single_frame_preset',False):self['_single_frame_preset']=False


class CAMGEOLAB_SceneResult(PropertyGroup):
    result: StringProperty(options={'HIDDEN'})
    fusion_result: StringProperty(options={'HIDDEN'})


def update_image_source(self,context):
    if self.image and not self.image_settings:
        self.image_settings=bpy.data.textures.new('CamGeoLab Image Timing',type='IMAGE')
        self.image_settings.image_user.use_auto_refresh=True
    if self.image_settings:self.image_settings.image=self.image


class CAMGEOLAB_SceneSettings(PropertyGroup):
    total_seconds: FloatProperty(default=0,min=0,options={'HIDDEN'})
    source_type: EnumProperty(name='Input',items=[
        ('IMAGE','Image','Use a Blender image, sequence or movie with the scene camera; assumed undistorted'),
        ('CLIP','Movie Clip','Use a movie clip or image sequence')],default='CLIP',
        description='Choose a native MovieClip or Image datablock as the reconstruction input')
    image: PointerProperty(name='Input Image',type=bpy.types.Image,update=update_image_source,
        description='Native Blender image input; sequences use ImageUser timing')
    image_settings: PointerProperty(type=bpy.types.Texture,options={'HIDDEN'})
    advanced_mode: BoolProperty(name='Advanced',default=False,description='Show detailed reconstruction settings and individual processing steps without changing their values')
    quality_preset: EnumProperty(name='Quality',items=[
        ('PREVIEW','Preview','Lower resolution, three automatic samples and a coarse mesh',0),
        ('BALANCED','Balanced','Balanced resolution, five automatic samples and standard mesh density',1),
        ('DETAILED','Detailed','Higher resolution, seven automatic samples and a finer mesh; uses more memory',2),
        ('CUSTOM','Custom','Current quality settings differ from the built-in profiles',3),
        ('CURRENT','Current Frame Only','Use only the current timeline frame and create a single-view mesh; keep the current resolution',4)],
        get=lambda self:main().presets.scene_quality_get(self),set=lambda self,value:main().presets.scene_quality_set(self,value),
        description='Change resolution, automatic sample count and mesh density together; preserve source, frame range, lens and exclusion settings')
    clip: PointerProperty(name='Source Clip', type=bpy.types.MovieClip, description='Clip used for the current scene frame, tracking lens and reconstruction points')
    lens_source: EnumProperty(name='Lens Source', items=[('SCENE', 'Scene Camera', 'Use the current evaluated scene camera intrinsics'), ('CLIP', 'Clip Lens', 'Use the clip tracking lens with the scene camera pose')], description='Choose the live intrinsics used by depth and mesh construction')
    depth_method: EnumProperty(name='Depth Source', items=[('MOGE', 'MoGe-2', 'Estimate depth with the separate MoGe model'),
        ('DA3', 'DA3', 'Estimate single-view depth or multi-view depth conditioned on the evaluated Blender cameras'),
        ('EXTERNAL', 'External Z Depth', 'Import an existing undistorted Z-depth map')], default='DA3', description='Choose neural estimation or an existing depth file for the Scene / Mesh run')
    frame_mode: EnumProperty(name='Frames',items=[('AUTO','Automatic Samples','Evenly sample a clip range'),
        ('CURRENT','Current Frame','Estimate the displayed frame'),('MARKERS','Timeline Markers','Estimate scene marker frames'),
        ('CUSTOM','Custom Frames','Comma-separated frames and inclusive ranges')],default='AUTO',update=sync_frame_mode,
        description='Choose how clip frames are selected for scene reconstruction')
    frame_range_mode: EnumProperty(name='Range',items=[('CLIP','Full Clip','Available source range'),
        ('SCENE','Scene Range','Scene range intersected with clip'),('CUSTOM','Custom Range','Custom scene frame range intersected with clip')],
        description='Choose the frame range used for automatic sampling')
    frame_count: IntProperty(name='Samples',default=5,min=3,max=15,
        description='Number of DA3 samples; additional candidates are inspected when Avoid Poor Frames is enabled')
    include_endpoints: BoolProperty(name='Include Start / End',default=False,
        description='Always include the first and last frames of the automatic sampling range, even if their image quality is poor')
    frame_start: IntProperty(name='Start',default=1,description='First scene frame in the custom sampling range')
    frame_end: IntProperty(name='End',default=250,description='Last scene frame in the custom sampling range, inclusive')
    frame_custom: StringProperty(name='Frames',default='1, 10, 20',description='Scene frame numbers and inclusive ranges, for example 1, 10, 20-25')
    frame_quality: BoolProperty(name='Avoid Poor Frames',default=True,
        description='Inspect extra candidates and prefer detailed frames away from black frames and possible cuts')
    mesh_source: EnumProperty(name='Reconstruction Source',items=[('FRAME','Selected Frame Depth','Create geometry from one cached depth image'),
        ('FUSED','Fused Background','Combine depth-image topology with world-space visibility and duplicate-surface checks')],
        default='FUSED', description='Choose selected-frame depth or filtered multi-view observations')
    mesh_method: EnumProperty(name='Meshing Method',items=[
        ('VOLUME','Volume Fusion','Refine depth with image correspondences, fuse a shared volume and remove surfaces hidden from all input cameras'),
        ('GRID','Depth Grid (Fast)','Build a fast depth-image grid with lightweight surface overlap checks')],default='VOLUME',
        description='Choose the reconstruction method for fused multi-view depth; switching methods reuses the depth cache')
    output_kind: EnumProperty(name='Generate',items=[('MESH','Mesh','Create a reconstructed mesh'),
        ('POINTS','Point Cloud','Create coloured points directly from valid depth observations without meshing'),
        ('BOTH','Mesh and Point Cloud','Create separate mesh and point-cloud objects from the same depth data')],default='MESH',
        description='Choose which objects to create in the scene; reuse depth data when switching outputs')
    point_step: IntProperty(name='Point Pixel Step',default=4,min=1,max=128,
        description='Target pixel spacing for points; distribute at most one million points across all views when the target is too dense')
    point_size: FloatProperty(name='Point Size',default=.5,min=.01,max=4,
        description='Point radius relative to the sampled pixel footprint; affects point-cloud display and rendering')
    volume_resolution: IntProperty(name='Volume Resolution',default=640,min=128,max=768,
        description='Target longest grid dimension; automatically reduce grid density above 64 million voxels while preserving coverage and cached depth')
    volume_triangles: IntProperty(name='Target Triangles',default=400000,min=10000,max=1000000,
        description='Maximum target triangle count after volume extraction; simplification may produce fewer faces')
    image_refine: BoolProperty(name='Refine Depth from Images',default=True,
        description='Use robust image matches and fixed scene cameras to correct depth locally; retain cached depth when too few matches exist')
    visibility_cleanup: BoolProperty(name='Remove Hidden Surfaces',default=True,
        description='Remove faces hidden from all input cameras; protect thin visible faces with extra rays; other viewpoints may expose small holes')
    grid_cleanup: BoolProperty(name='Remove Hidden Surfaces',default=False,
        description='Optional all-camera visibility cleanup for the fast grid; keep original polygons and UVs; uses the separate mesh environment')
    fusion_resolution: IntProperty(name='Fusion Long Edge',default=768,min=128,max=1024,
        description='Maximum input-view dimension for geometric checks and optical flow; expanded output is limited to 2048 pixels')
    fusion_expand: BoolProperty(name='Expand to All Views',default=True,options={'HIDDEN'},
        description='Extend the reference canvas to observed points in front of its camera; shift intrinsics and UVs to preserve world alignment')
    fusion_keep_borders: BoolProperty(name='Keep Occluded Observations',default=True,
        description='Keep trusted observations when other cameras are occluded or unavailable and no camera contradicts them; motion is unverified there')
    fusion_tolerance: FloatProperty(name='Depth Agreement',default=.05,min=.005,max=.3,
        description='Relative depth difference allowed between views; larger values retain more uncertain geometry')
    fusion_min_views: IntProperty(name='Minimum Supporting Views',default=2,min=2,max=15,
        description='Independent views required to support a static sample, including its source view')
    fusion_reject: BoolProperty(name='Reject Inconsistent Samples',default=True,
        description='Exclude unsupported or conflicting samples; closer occluders count as unknown rather than contradictions')
    fusion_motion: BoolProperty(name='Check Image Motion',default=True,
        description='Compare reliable bidirectional image flow with motion predicted by the known cameras and depth')
    fusion_motion_pixels: FloatProperty(name='Motion Difference',default=3,min=.5,max=30,
        description='Allowed image-flow disagreement in fusion image pixels; unreliable flow does not cast a motion vote')
    fusion_confidence: FloatProperty(name='Low Confidence (%)',default=5,min=0,max=50,
        description='Bottom confidence percentile requires agreement from multiple views rather than unconditional removal; zero disables confidence filtering')
    fusion_mask_source: EnumProperty(name='Mask Input',items=[
        ('IMAGE','Image','Use an undistorted mask with native ImageUser timing'),
        ('CLIP','Movie Clip','Undistort a mask Clip with Blender using its own lens and timing')],default='IMAGE',
        description='Choose an undistorted Image mask or a distorted Movie Clip mask')
    fusion_mask_image: PointerProperty(name='Mask Image',type=bpy.types.Image,update=scene_masks.update_image,
        description='Undistorted exclusion mask; white excludes pixels, with native sequence timing')
    fusion_mask_settings: PointerProperty(type=bpy.types.Texture,options={'HIDDEN'})
    fusion_mask_clip: PointerProperty(name='Mask Clip',type=bpy.types.MovieClip,
        description='Distorted exclusion mask using native Clip timing and Blender lens correction')
    fusion_mask_invert: BoolProperty(name='Invert Exclusion Mask',default=False,
        description='Exclude black instead of white mask pixels; invert before distortion correction and margin expansion; reuse the depth cache')
    fusion_mask_margin: IntProperty(name='Exclusion Mask Margin',default=2,min=0,max=20,
        description='Expand per-frame exclusion masks by this many fusion pixels; background can be recovered from other unmasked views')
    da3_resolution: IntProperty(name='DA3 Processing Resolution', default=504, min=224, max=1008,
        description='Target network long edge; retry lower resolutions after GPU memory exhaustion without removing views')
    da3_track_refine: BoolProperty(name='Refine DA3 with Tracks', default=False,
        description='Optionally apply track depth refinement after pose-conditioned DA3; disabled by default to preserve its shared scene scale')
    max_edge: IntProperty(name='Depth Long Edge', default=768, min=320, max=2048, description='Maximum image dimension for the cached depth grid and projection texture; DA3 network resolution is configured separately')
    resolution: IntProperty(name='Depth Quality', default=3, min=0, max=9, description='Target MoGe resolution level; retry lower levels after GPU memory exhaustion')
    reuse: BoolProperty(name='Reuse Depth Cache', default=True, description='Reuse depth only when the frame, source, lens and inference conditions match')
    depth_file: StringProperty(name='External Z Depth', subtype='FILE_PATH', description='Undistorted original-size Z-depth map: NPY, NPZ with a depth key, or float EXR; values must be positive')
    step: IntProperty(name='Mesh Pixel Step', default=8, min=1, max=128, description='Target mesh pixel spacing; reduce the depth grid density if the mesh exceeds one million vertices')
    hide_previous_results: BoolProperty(name='Hide Previous Results',default=True,
        description='Hide earlier generated geometry for the same input; keep previous objects available in the Outliner')
    scale: FloatProperty(name='Depth Scale', default=1, min=.000001, description='Positive depth scale in Blender units; changes geometry without modifying cached depth')
    track_refine: EnumProperty(name='Track Depth Refinement', items=[
        ('OFF', 'Off', 'Use cached depth with the manual depth scale only'),
        ('SCALE', 'Global Scale', 'Fit one robust multiplier from reliable reconstructed tracks'),
        ('LOCAL', 'Auto: Depth Alignment', 'Fit validated global depth alignment and a weak edge-aware local correction when enough distributed tracks are available')], default='LOCAL',
        description='Constrain depth using current reconstructed camera tracks; never modify the camera or tracking solve')
    track_alignment: EnumProperty(name='Global Depth Model', items=[
        ('AUTO', 'Auto: Scale or Scale and Offset', 'Allow a depth offset only when held-out anchors improve, depth coverage is sufficient and all valid corrected depths stay positive'),
        ('SCALE', 'Scale Only', 'Keep global alignment as a single multiplier without adding a depth offset')], default='AUTO',
        description='Choose the global depth model for automatic refinement; Global Scale mode always uses scale only')
    track_strength: FloatProperty(name='Local Correction Strength', default=.35, min=0, max=1,
        description='Blend the smooth local correction; its fitted multiplier is limited to twenty percent before blending')
    track_max_error: FloatProperty(name='Maximum Track Error', default=3, min=.1, max=20,
        description='Reject anchors above this current or average reprojection error in original image pixels')
    track_min_angle: FloatProperty(name='Minimum Track Parallax', default=.5, min=.01, max=10,
        description='Minimum angle in degrees between reconstructed viewing rays; weak triangulation is excluded')
    refinement_info: StringProperty(options={'HIDDEN'})
    edge_limit: FloatProperty(name='Depth Edge Limit', default=.15, min=0, max=2, description='Reject faces whose depth range exceeds this fraction of their nearest depth; zero disables rejection')
    mask: PointerProperty(name='Mask Image', type=bpy.types.Image,poll=lambda self,image:image.source in {'FILE','GENERATED'}, description='Optional still mask matching cached depth dimensions; white includes pixels and black excludes them')
    mask_threshold: FloatProperty(name='Mask Threshold', default=.5, min=0, max=1, description='Include mask pixels whose red-channel value exceeds this threshold')
    invert_mask: BoolProperty(name='Invert Mask', default=False, description='Exclude the white mask region instead of keeping it; cached depth is not modified')
    pack_texture: BoolProperty(name='Pack Projection Texture', default=True, description='Embed the projection texture in the blend file when creating the material')
    auto_project: BoolProperty(name='Project After Mesh Creation', default=True, description='Add camera projection to mesh outputs after geometry generation')
    add_decimate: BoolProperty(name='Add Decimate Modifier',default=True,
        description='Add an unapplied Collapse Decimate modifier with ratio 0.5 to mesh outputs; point clouds are unaffected')
    point_target: PointerProperty(name='Point Cloud Object',type=bpy.types.Object,description='Point cloud created by the latest generation')
    target: PointerProperty(name='Generated Object', type=bpy.types.Object,poll=lambda self,obj:obj.type=='MESH', description='Latest generated object; camera projection is available for mesh outputs')


class CAMGEOLAB_OT_scene_source(Operator):
    bl_idname = 'camgeolab.scene_source'
    bl_label = 'Use Clip for Reconstruction'
    bl_description = 'Use the displayed or detected clip as the explicit Scene / Mesh source without changing its calibration'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls,context):
        space=context.space_data
        clip=space.clip if space and space.type=='CLIP_EDITOR' else context.scene.camgeolab_scene.clip or context.scene.active_clip
        return scene_idle() and bool(clip)

    def execute(self, context):
        space=context.space_data
        clip=space.clip if space and space.type=='CLIP_EDITOR' else context.scene.camgeolab_scene.clip or context.scene.active_clip
        if not clip:
            return {'CANCELLED'}
        context.scene.camgeolab_scene.source_type='CLIP'
        context.scene.camgeolab_scene.clip = clip
        self.report({'INFO'}, tr('Scene Reconstruction is in the 3D View CamGeoLab tab'))
        return {'FINISHED'}


def background_items(self,context):
    global _background_choices
    camera=context.scene.camera
    if not camera:return []
    choices=[]
    for index,bg in enumerate(camera.data.background_images):
        source=(context.scene.active_clip if bg.use_camera_clip else bg.clip) if bg.source=='MOVIE_CLIP' else bg.image
        if source:choices.append((str(index),f'{index+1}: {source.name}',tr('Use this camera background as the reconstruction input')))
    # RNA retains references to dynamic enum strings beyond this callback.
    _background_choices=choices
    return _background_choices


class CAMGEOLAB_OT_scene_background(Operator):
    bl_idname='camgeolab.scene_background'
    bl_label='Use Camera Background'
    bl_description='Copy the camera background input and image timing into the reconstruction settings; click again to resynchronize'
    slot: EnumProperty(name='Camera Background',items=background_items,
        description='Select the camera background used for reconstruction')

    @classmethod
    def poll(cls,context):
        return scene_idle() and bool(background_items(None,context))

    def invoke(self,context,event):
        items=background_items(self,context)
        if len(items)==1:
            self.slot=items[0][0];return self.execute(context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self,context):
        try:
            props=context.scene.camgeolab_scene
            index=int(self.slot);bg=context.scene.camera.data.background_images[index]
            if bg.source=='IMAGE':
                if not bg.image:raise ValueError('Selected camera background is unavailable')
                props.image=bg.image
                for key in ('frame_start','frame_offset','frame_duration','use_cyclic','use_auto_refresh'):
                    setattr(scene_inputs.image_user(props),key,getattr(bg.image_user,key))
                props.source_type='IMAGE'
            else:
                clip=context.scene.active_clip if bg.use_camera_clip else bg.clip
                if not clip:raise ValueError('Selected camera background is unavailable')
                props.clip=clip;props.source_type='CLIP'
            return {'FINISHED'}
        except (ValueError,IndexError,AttributeError) as exc:
            self.report({'ERROR'},tr(str(exc)));return {'CANCELLED'}


class CAMGEOLAB_OT_scene_image_single_user(Operator):
    bl_idname='camgeolab.scene_image_single_user'
    bl_label='Make Timing Single User'
    bl_description='Make the image timing independent for this scene while keeping the same image datablock'
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        props=context.scene.camgeolab_scene
        return bool(scene_idle() and props.source_type=='IMAGE' and props.image_settings and props.image_settings.users>1)

    def execute(self,context):
        props=context.scene.camgeolab_scene
        props.image_settings=props.image_settings.copy()
        props.image_settings.name='CamGeoLab Image Timing '+context.scene.name
        return {'FINISHED'}


class CAMGEOLAB_OT_scene_setup(Operator):
    bl_idname='camgeolab.scene_setup'
    bl_label='Install Reconstruction Packages'
    bl_description='Prepare the packages for the selected depth and geometry settings before running; does not start reconstruction'

    @classmethod
    def poll(cls,context):return scene_idle()

    def execute(self,context):
        try:
            if not bpy.app.online_access:raise ValueError('Enable online access for depth environment setup')
            state=scene_environment(context);props=context.scene.camgeolab_scene
            external=props.depth_method=='EXTERNAL'
            job=dict(action='setup',runtime=str(state['runtime']),cuda=False if external else main().preferences().cuda,
                     io_only=external,backend='DA3' if props.depth_method=='DA3' else 'MOGE')
            if state['mesh']:
                job.update(next=dict(action='mesh_setup',online=True),python=state['python'])
            if external and state['ready']:
                self.report({'INFO'},tr('Reconstruction packages ready'));return {'FINISHED'}
            launch(job,main().bootstrap_python())
            return {'FINISHED'}
        except Exception as exc:
            task_logging.error(main(),'Reconstruction package setup',exc)
            self.report({'ERROR'},tr(str(exc)));return {'CANCELLED'}


class CAMGEOLAB_OT_scene_depth(Operator):
    bl_idname = 'camgeolab.scene_depth'
    bl_label = 'Estimate Depth'
    bl_description = 'Read the current clip and camera, prepare rectified images and estimate depth in the selected isolated model environment'
    external: BoolProperty(default=False, options={'HIDDEN'})
    repair: BoolProperty(default=False, options={'HIDDEN'})
    build: BoolProperty(default=False, options={'HIDDEN'})

    @classmethod
    def poll(cls,context):return scene_idle()

    @classmethod
    def description(cls, context, properties):
        message = ('Repair the selected depth model environment without modifying other model environments' if properties.repair
                   else 'Run depth preparation and generate the selected mesh and/or point cloud with the configured settings' if properties.build
                   else 'Import an undistorted Z-depth map aligned to the original clip, without running neural inference' if properties.external or context.scene.camgeolab_scene.depth_method=='EXTERNAL'
                   else cls.bl_description)
        return bpy.app.translations.pgettext_tip(message)

    @timed_scene
    def execute(self, context):
        try:
            if busy() or main()._job or main().cache_tools.busy():
                raise ValueError('A CamGeoLab task is already running')
            props = context.scene.camgeolab_scene
            external=self.external or props.depth_method=='EXTERNAL'
            prefs = main().preferences()
            root = Path(bpy.path.abspath(prefs.runtime_path))
            da3 = props.depth_method == 'DA3' and not external
            backend = 'DA3' if da3 else 'MOGE'
            if self.repair:
                if external:raise ValueError('External depth does not need a model environment')
                if not bpy.app.online_access:
                    raise ValueError('Enable online access for depth environment setup')
                launch({'action': 'setup', 'backend': backend, 'runtime': str(root.with_name(root.name+('-da3' if da3 else '-moge'))), 'cuda': prefs.cuda,
                        'repair': True}, main().bootstrap_python())
                return {'FINISHED'}
            if not scene_input_ready(context):
                if props.source_type=='IMAGE':raise ValueError('Choose an image datablock and a perspective scene camera')
                if not props.clip and not (context.space_data and context.space_data.type=='CLIP_EDITOR' and context.space_data.clip):
                    raise ValueError('Choose a movie clip for Scene / Mesh')
                raise ValueError('A loaded movie clip and a perspective scene camera are required')
            if da3:
                clip=current_clip(context)
                views,poses=scene_views.capture(context,importlib.import_module(__name__))
                shot=views[0]
            else:
                clip,shot,_=snapshot(context)
                views,poses=[shot],None
            props.track_refine = props.track_refine  # Persist the chosen mode in new files.
            da3_mode='SINGLE' if len(views)==1 else 'MULTI'
            if da3 and self.build and props.mesh_source=='FUSED' and da3_mode=='MULTI':
                count=min(props.frame_count,len(views)) if props.frame_mode=='AUTO' else len(views)
                validate_support(props.fusion_min_views,count,props.fusion_reject)
            key_data = {'snapshot': shot, 'max_edge': props.max_edge, 'resolution': props.resolution,
                        'backend': 'external' if external else DA3_MODEL if da3 else MODEL,
                        'model_revision': None if external else DA3_REVISION if da3 else MODEL_REVISION, 'schema': SCENE_SCHEMA,
                        'device': context.scene.camgeolab.device if not external else 'external'}
            if da3:
                key_data.update(views=views, view_extrinsics=poses, da3_mode=da3_mode,
                                da3_resolution=props.da3_resolution, da3_commit=DA3_COMMIT, da3_adapter=DA3_BUILD, da3_schema=DA3_SCHEMA)
                key_data.update(frame_selection=vars(scene_views.frame_settings(props)),selection_schema=2)
                key_data.pop('resolution')  # MoGe quality does not affect DA3.
            if external:
                path = Path(bpy.path.abspath(props.depth_file))
                stat = path.stat()
                key_data['depth_file'] = [str(path), stat.st_size, stat.st_mtime_ns]
            key = fingerprint(key_data)
            result_dir = root.parent/'scene_cache'/key
            cached = result_dir/'result.json'
            if props.reuse and cached.is_file():
                data = json.loads(cached.read_text(encoding='utf-8'))
                if Path(data['depth']).is_file() and Path(data['texture']).is_file():
                    clip.camgeolab_scene.result = json.dumps(data, ensure_ascii=False)
                    global _message
                    _message = 'Reused cached depth'
                    task_logging.record(main(),'Reused cached depth',dict(key=key,source=shot,depth=data['depth'],texture=data['texture']))
                    main().cache_tools.request_refresh()
                    if da3 and context.scene.frame_current!=data['snapshot']['entry']['frame']:
                        main().set_display_frame(context,data['snapshot']['entry']['frame'])
                    if self.build:
                        finish_mesh(context, clip, context.scene.camera)
                    redraw()
                    return {'FINISHED'}
            job = {'action': 'import' if external else 'infer', 'snapshot': shot, 'owner': clip,
                   'max_edge': props.max_edge, 'resolution': props.resolution, 'key': key, 'result_dir': str(result_dir),
                   'model_cache': str(root.parent/'models/moge'), 'online': bpy.app.online_access,
                   'device': context.scene.camgeolab.device}
            if da3:
                job.update(backend='DA3', views=views, view_extrinsics=poses, target_view=0,
                           da3_mode=da3_mode, da3_resolution=props.da3_resolution,
                           model_cache=str(root.parent/'models/da3'),original_frame=context.scene.frame_current,
                           reference_frame=context.scene.frame_current,quality_sampling=props.frame_mode=='AUTO' and props.frame_quality,
                           sample_count=props.frame_count,include_endpoints=props.frame_mode=='AUTO' and props.include_endpoints)
            job.update(build=self.build, scene=context.scene, camera=context.scene.camera)
            if external:
                job['depth_file'] = str(path)
                python = main().runtime_python(prefs)
                if not main().environment_ready(context, 'pinhole'):
                    # Existing-camera users can import depth without either neural model.
                    runtime = root.with_name(root.name+'-scene-io')
                    python = environment_python(runtime)
                    try:
                        ready = json.loads((runtime/'scene_io.json').read_text(encoding='utf-8')) == {
                            'commit': 'scene-io-v1', 'identity': identity(runtime, main().bootstrap_python(), False)}
                    except (OSError, ValueError):
                        ready = False
                    if not python.is_file() or not ready:
                        raise ValueError('Install reconstruction packages before running')
            else:
                runtime = root.with_name(root.name+('-da3' if da3 else '-moge'))
                python = environment_python(runtime)
                try:
                    expected = {'commit': DA3_COMMIT if da3 else MOGE_COMMIT, 'identity': identity(runtime, main().bootstrap_python(), prefs.cuda)}
                    if da3:
                        expected['adapter'] = DA3_BUILD
                    ready = json.loads((runtime/('da3_build.json' if da3 else 'moge_build.json')).read_text(encoding='utf-8')) == expected
                except (OSError, ValueError):
                    ready = False
                if not python.is_file() or not ready:
                    raise ValueError('Install reconstruction packages before running')
            if self.build and not scene_environment(context)['ready']:
                raise ValueError('Install reconstruction packages before running')
            launch(job, python)
            return {'FINISHED'}
        except Exception as exc:
            task_logging.error(main(),'Depth preparation',exc)
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_OT_scene_cancel(Operator):
    bl_idname = 'camgeolab.scene_cancel'
    bl_label = 'Cancel Task'
    bl_description = 'Stop the scene worker and preserve the previous depth result'

    def execute(self, context):
        cancel()
        redraw()
        return {'FINISHED'}


class CAMGEOLAB_OT_scene_lens(Operator):
    bl_idname = 'camgeolab.scene_lens'
    bl_label = 'Apply Clip Lens to Scene Camera'
    bl_description = 'Copy the current tracking focal length, sensor width and principal point to the scene camera without running calibration'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls,context):return scene_idle() and context.scene.camgeolab_scene.source_type=='CLIP' and scene_input_ready(context)

    def execute(self, context):
        clip, camera = current_clip(context), context.scene.camera
        if not clip or not camera or camera.data.type != 'PERSP':
            return {'CANCELLED'}
        w, h = clip.size
        tracking = scene_native_lens.tracking_parameters(clip)
        if tracking is None or w <= 0 or h <= 0:
            return {'CANCELLED'}
        cam = camera.data
        cam.sensor_fit = 'HORIZONTAL'
        cam.sensor_width = clip.tracking.camera.sensor_width
        cam.lens = tracking['f'][0]*cam.sensor_width/w
        cam.shift_x = .5-tracking['c'][0]/w
        cam.shift_y = (tracking['c'][1]-h/2)/w
        return {'FINISHED'}


class CAMGEOLAB_OT_sync_mask_clip(Operator):
    bl_idname='camgeolab.sync_mask_clip'
    bl_label='Sync Mask from Input Clip'
    bl_description='Copy input Clip timing and lens settings to the mask Clip without copying tracks'
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        p=context.scene.camgeolab_scene
        return bool(scene_idle() and p.source_type=='CLIP' and p.fusion_mask_source=='CLIP'
                    and current_clip(context) and p.fusion_mask_clip and not p.fusion_mask_clip.library)

    def execute(self,context):
        scene_masks.synchronize(current_clip(context),context.scene.camgeolab_scene.fusion_mask_clip)
        return {'FINISHED'}


class CAMGEOLAB_OT_mask_timing_single_user(Operator):
    bl_idname='camgeolab.mask_timing_single_user'
    bl_label='Make Mask Timing Single User'
    bl_description='Make exclusion mask ImageUser timing independent for this scene'
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        value=context.scene.camgeolab_scene.fusion_mask_settings
        return bool(scene_idle() and value and value.users>1)

    def execute(self,context):
        p=context.scene.camgeolab_scene;p.fusion_mask_settings=p.fusion_mask_settings.copy()
        return {'FINISHED'}


class CAMGEOLAB_OT_scene_cache(Operator):
    bl_idname = 'camgeolab.scene_cache'
    bl_label = 'Open Depth Cache'
    bl_description = 'Open the depth NPZ, projection texture and provenance JSON folder for this clip'

    def execute(self, context):
        try:
            clip = current_clip(context)
            if not clip or not clip.camgeolab_scene.result:
                raise ValueError('Estimate or import depth first')
            folder = Path(json.loads(clip.camgeolab_scene.result)['depth']).parent
            if not folder.is_dir():
                raise ValueError('Depth cache is missing. Estimate or import depth again')
            bpy.ops.wm.path_open(filepath=str(folder))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_OT_scene_scale(Operator):
    bl_idname = 'camgeolab.scene_scale'
    bl_label = 'Fit Scale to Bundle Points'
    bl_description = 'Fit one robust depth scale from reconstructed camera tracks; does not change local shape or the camera solve'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            data, _matrix, depth, valid = load_depth(context)
            clip = current_clip(context)
            frame = context.scene.frame_current-clip.frame_start+1
            tracking = camera_tracking(clip)
            reconstructed = tracking.reconstruction.cameras.find_frame(frame=frame)
            if reconstructed is None:
                raise ValueError('No reconstructed camera at this clip frame')
            camera = context.scene.camera.evaluated_get(context.evaluated_depsgraph_get())
            inverse = _matrix.inverted() @ camera.matrix_world @ reconstructed.matrix.inverted()
            points = []
            for track in tracking.tracks:
                marker = track.markers.find_frame(frame=frame, exact=True)
                if track.has_bundle and marker and not marker.mute:
                    p = inverse @ track.bundle
                    points.append([p.x, -p.y, -p.z])
            scale, count = fit_bundle_scale(depth, valid, data['intrinsics'], points)
            context.scene.camgeolab_scene.scale = scale
            self.report({'INFO'}, tr('Scale {scale}, {count} bundle points').format(scale=f'{scale:.5g}', count=count))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_OT_scene_refine(Operator):
    bl_idname = 'camgeolab.scene_refine'
    bl_label = 'Update Depth Refinement'
    bl_description = 'Recalculate track-constrained depth and diagnostics from cached depth and live Blender tracks without creating a mesh or running AI'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls,context):return cached_scene_ready(context)

    def execute(self, context):
        try:
            if context.scene.camgeolab_scene.track_refine == 'OFF':
                return {'CANCELLED'}
            if result(context)[0].get('surfaces'):raise ValueError('Per-frame track refinement is unavailable for multi-view surface fusion')
            load_depth(context, refine=True)
            redraw()
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_OT_scene_fuse(Operator):
    bl_idname='camgeolab.scene_fuse'
    bl_label='Fuse Background'
    bl_description='Validate cached DA3 observations and retain separate 3D surfaces across occlusions; no AI inference'
    build: BoolProperty(default=False,options={'HIDDEN'})

    @classmethod
    def poll(cls,context):
        if not cached_scene_ready(context):return False
        try:return json.loads(current_clip(context).camgeolab_scene.result).get('da3_mode')=='MULTI'
        except (ValueError,TypeError):return False

    @timed_scene
    def execute(self,context):
        try:
            if busy() or main()._job:raise ValueError('A CamGeoLab task is already running')
            from .scene_fusion_worker import bundle_signature
            data,_matrix=fusion_base(context,validate_views=True)
            if not data.get('scene_units') or data.get('da3_mode')!='MULTI':
                raise ValueError('Background fusion requires cached DA3 multi-view depth')
            settings=fusion_settings(context)
            validate_support(settings['min_views'],len(data['views']),settings['reject'])
            masks=scene_masks.views(context,data['views'],settings['mask_input'])
            stamp=bundle_signature(data)
            key=fingerprint({'source':data['key'],'reference':data['snapshot'],'bundle_stamp':stamp,'settings':settings,'masks':masks,'schema':FUSION_SCHEMA})
            folder=Path(data['depth']).parent/'fusion'/key
            cached=folder/'result.json'
            context.scene.camgeolab_scene.mesh_source='FUSED'
            clip=current_clip(context)
            main().set_display_frame(context,data['snapshot']['entry']['frame'])
            global _message
            if cached.is_file():
                fused=json.loads(cached.read_text(encoding='utf-8'))
                if fused.get('fusion',{}).get('schema')==FUSION_SCHEMA and fusion_files_present(fused):
                    clip.camgeolab_scene.fusion_result=json.dumps(fused,ensure_ascii=False)
                    _message='Reused cached fusion'
                    if self.build:finish_mesh(context,clip,context.scene.camera,fusion_ready=True)
                    redraw()
                    return {'FINISHED'}
            root=Path(bpy.path.abspath(main().preferences().runtime_path))
            python=next((p for p in [environment_python(root.with_name(root.name+'-da3')),environment_python(root),
                                    environment_python(root.with_name(root.name+'-scene-io'))] if p.is_file()),None)
            if python is None:raise ValueError('Run depth estimation to prepare the image processing environment')
            launch({'action':'fuse','base':data,'settings':settings,'masks':masks,'bundle_stamp':stamp,'key':key,'result_dir':str(folder),
                    'owner':clip,'scene':context.scene,'camera':context.scene.camera,'build':self.build},python)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},tr(str(exc)))
            return {'CANCELLED'}


def mesh_request(context,data):
    """A separate mesh cache lets geometry changes reuse the same depth/fusion."""
    from .scene_mesh_worker import MESH_SCHEMA
    props=context.scene.camgeolab_scene
    if props.output_kind=='POINTS':
        settings=dict(method='POINTS',refine=props.image_refine)
    elif props.mesh_method=='VOLUME':
        settings=dict(method='VOLUME',resolution=props.volume_resolution,triangles=props.volume_triangles,
                      refine=props.image_refine,cleanup=props.visibility_cleanup,device=context.scene.camgeolab.device)
    else:
        settings=dict(method='GRID',step=props.step,edge_limit=props.edge_limit,tolerance=props.fusion_tolerance)
    settings['output']=props.output_kind
    if props.output_kind!='MESH':settings.update(point_step=props.point_step,point_size=props.point_size)
    files=[]
    for name in [data['surfaces'],*data['surface_textures']]:
        path=Path(name);stat=path.stat();files.append([str(path),stat.st_size,stat.st_mtime_ns])
    mask=None
    if props.mask:
        if props.mask.source not in {'FILE','GENERATED'}:raise ValueError('Use a still image as the mesh mask')
        if tuple(props.mask.size)!=(data['width'],data['height']):raise ValueError('Mask image dimensions must match the cached depth')
        pixels=image_pixels(props.mask)
        mask=pixels[::-1,:,0]>props.mask_threshold
        if props.invert_mask:mask=~mask
        if not mask.any():raise ValueError('No mesh faces; check the mask and depth edge limit')
    key=fingerprint(dict(source=data['key'],files=files,settings=settings,schema=MESH_SCHEMA,
                         mask=hashlib.sha256(mask.tobytes()).hexdigest() if mask is not None else None))
    # Avoid stacking another hash directory below fusion/<hash> on Windows.
    # Inputs still participate in the key, so source caches remain independent.
    root=Path(bpy.path.abspath(main().preferences().runtime_path)).parent
    folder=root/'scene_mesh_cache'/key;folder.mkdir(parents=True,exist_ok=True)
    mask_path=folder/'mask.npz'
    if mask is not None and not mask_path.exists():np.savez_compressed(mask_path,mask=mask)
    return dict(action='reconstruct',base=data,settings=settings,key=key,result_dir=str(folder),allow_setup=False,
                mask=str(mask_path) if mask is not None else None,online=bpy.app.online_access)


def image_pixels(image):
    values=np.empty(len(image.pixels),np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(image.size[1],image.size[0],-1)


def point_images(paths):
    from .scene_points import srgb_to_linear
    images=[]
    for path in paths:
        image=bpy.data.images.load(path,check_existing=True)
        values=image_pixels(image)
        rgb=values[::-1,:,:3].copy()
        images.append(srgb_to_linear(rgb) if image.colorspace_settings.name=='sRGB' else rgb)
    return images


class CAMGEOLAB_OT_scene_mesh(Operator):
    bl_idname = 'camgeolab.scene_mesh'
    bl_label = 'Generate Geometry'
    bl_description = 'Create the selected mesh and/or point cloud from cached depth'
    bl_options = {'REGISTER', 'UNDO'}
    project: BoolProperty(default=False,options={'HIDDEN'})

    @classmethod
    def poll(cls,context):return cached_scene_ready(context) and context.mode=='OBJECT'

    @timed_scene
    def execute(self, context):
        try:
            data, matrix = result(context,validate_views=True)
            props = context.scene.camgeolab_scene
            face_views=None;surface_report=None;loop_uv=None;points=None;point_report={}
            make_mesh=props.output_kind!='POINTS';make_points=props.output_kind!='MESH'
            if data.get('surfaces') and (props.mesh_method=='VOLUME' or props.grid_cleanup or not make_mesh):
                request=mesh_request(context,data);cached=Path(request['result_dir'])/'result.json'
                document=json.loads(cached.read_text(encoding='utf-8')) if cached.is_file() else {}
                available=(not make_mesh or Path(document.get('mesh','')).is_file()) and (not make_points or Path(document.get('points','')).is_file())
                if document.get('key')==request['key'] and available:
                    if make_mesh:
                        with np.load(document['mesh'],allow_pickle=False) as archive:
                            vertices=archive['vertices'].copy()*props.scale;face_views=archive['face_views'].copy()
                            if 'triangles' in archive:
                                faces=archive['triangles'].copy();loop_uv=archive['loop_uv'].copy()
                            else:
                                sizes=archive['face_sizes'];indices=archive['face_indices'];ends=np.r_[0,np.cumsum(sizes)]
                                faces=[indices[a:b].copy() for a,b in zip(ends[:-1],ends[1:])];uv=archive['uv'].copy()
                    if make_points:
                        with np.load(document['points'],allow_pickle=False) as archive:points={k:archive[k].copy() for k in archive.files}
                    surface_report=document['report']
                    point_report=surface_report.get('point_sampling',{})
                else:
                    root=Path(bpy.path.abspath(main().preferences().runtime_path))
                    python=environment_python(root.with_name(root.name+'-da3'))
                    if not python.is_file():raise ValueError('Run depth estimation to prepare the image processing environment')
                    request.update(owner=current_clip(context),scene=context.scene,camera=context.scene.camera,project=self.project)
                    launch(request,python);return {'FINISHED'}
                props.refinement_info=json.dumps({'status':'DA3 uses the supplied scene camera scale','frame':data['snapshot']['entry']['frame']})
            elif data.get('surfaces'):
                mask=None
                if props.mask:
                    if props.mask.source not in {'FILE','GENERATED'}:raise ValueError('Use a still image as the mesh mask')
                    if tuple(props.mask.size)!=(data['width'],data['height']):raise ValueError('Mask image dimensions must match the cached depth')
                    pixels=image_pixels(props.mask)
                    mask=pixels[::-1,:,0]>props.mask_threshold
                    if props.invert_mask:mask=~mask
                with np.load(data['surfaces'],allow_pickle=False) as archive:
                    vertices,uv,faces,face_views,surface_report=surface_mesh(
                        archive['depth'],archive['valid'],archive['intrinsics'],archive['extrinsics'],data['target_view'],
                        props.step,props.scale,props.edge_limit,props.fusion_tolerance,mask,data['intrinsics'])
                    if make_points:
                        from .scene_points import point_arrays
                        points=point_arrays(archive['depth'],archive['valid'],archive['intrinsics'],archive['extrinsics'],
                            point_images(data['surface_textures']),data['target_view'],props.point_step,props.point_size,mask,data['intrinsics'],report=point_report)
                props.refinement_info=json.dumps({'status':'DA3 uses the supplied scene camera scale','frame':data['snapshot']['entry']['frame']})
            else:
                data, matrix, depth, valid = load_depth(context, refine=True)
                if make_mesh:
                    vertices,uv,faces,surface_report=limited_mesh_arrays(depth,valid,data['intrinsics'],
                        props.step,props.scale,props.edge_limit,adaptive=bool(data.get('fusion')))
                if make_points:
                    from .scene_points import point_arrays
                    fx,fy,cx,cy=data['intrinsics'];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
                    points=point_arrays(depth[None],valid[None],k[None],np.eye(4)[None],point_images([data['texture']]),
                                        step=props.point_step,radius=props.point_size,report=point_report)
            props.track_refine = props.track_refine
            if context.mode != 'OBJECT':
                raise ValueError('Choose a mesh in Object Mode')
            generated=[];mesh_object=None;point_object=None
            if make_mesh:
                if not len(faces):
                    raise ValueError('No mesh faces; check the mask and depth edge limit')
                if len(vertices) > 1000000:
                    raise ValueError('Increase Mesh Pixel Step to stay below one million vertices')
                mesh = bpy.data.meshes.new('CamGeoLab Depth')
                mesh.from_pydata(vertices.tolist(), [], faces.tolist() if hasattr(faces,'tolist') else faces)
                mesh.update()
                if face_views is not None:
                    attribute=mesh.attributes.new(name='camgeolab_view',type='INT',domain='FACE')
                    attribute.data.foreach_set('value',face_views)
                layer = mesh.uv_layers.new(name='CamGeoLabProjection')
                indices = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get('vertex_index', indices)
                layer.data.foreach_set('uv', (loop_uv if loop_uv is not None else uv[indices]).astype('float32').ravel())
                obj = bpy.data.objects.new('CamGeoLab_Depth_'+data['snapshot']['entry']['label'], mesh)
                if props.add_decimate:
                    decimate=obj.modifiers.new('CamGeoLab Decimate','DECIMATE')
                    decimate.decimate_type='COLLAPSE';decimate.ratio=.5
                context.collection.objects.link(obj)
                obj.matrix_world = matrix @ Matrix.Diagonal((1, -1, -1, 1))
                mesh_object=obj;generated.append(obj)
            if make_points:
                from .scene_point_objects import create_points
                point_object=create_points(points,data['snapshot']['entry']['label'],props.scale)
                context.collection.objects.link(point_object)
                point_object.matrix_world=matrix @ Matrix.Diagonal((1,-1,-1,1))
                generated.append(point_object)
            obj=mesh_object or point_object
            info = json.loads(props.refinement_info) if props.track_refine != 'OFF' and props.refinement_info else None
            for created in generated:
                created['camgeolab_scene'] = json.dumps({'depth_key': data['key'], 'scale': props.scale, 'snapshot': data['snapshot'],
                                                   'input_kind':props.source_type,
                                                   'refinement': info, 'backend': data.get('backend', 'unknown'),
                                                   'fusion':data.get('fusion'),
                                                   'surface_mesh':surface_report if make_mesh and created==mesh_object else None,
                                                   'output_kind':'MESH' if created==mesh_object else 'POINTS',
                                                   'point_count':len(points['positions']) if created==point_object else None,
                                                   'point_sampling':point_report if created==point_object else None,
                                                   'view_frames': [v['entry']['frame'] for v in data.get('views', [])]})
            if props.hide_previous_results:
                source=data['snapshot']['source']['path']
                for old in context.scene.objects:
                    if old in generated or old.type!='MESH' or old.library:continue
                    try:previous=json.loads(old.get('camgeolab_scene','{}'))
                    except (ValueError,TypeError):continue
                    if previous.get('snapshot',{}).get('source',{}).get('path')!=source:continue
                    if previous.get('input_kind','CLIP')!=props.source_type:continue
                    if old.name in context.view_layer.objects:
                        old.select_set(False);old.hide_set(True)
                    if len(old.users_scene)==1:old.hide_render=True
            for selected in context.selected_objects:
                selected.select_set(False)
            for created in generated:created.select_set(True)
            context.view_layer.objects.active = obj
            props.target = obj
            props.point_target=point_object
            if _operation:_operation['generated'].extend(generated)
            main().cache_tools.request_refresh()
            task_logging.record(main(),'Generated geometry',dict(output=props.output_kind,source=data['snapshot'],
                objects=[dict(name=item.name,vertices=len(item.data.vertices),faces=len(item.data.polygons)) for item in generated],
                depth_cache_key=data['key']))
            return {'FINISHED'}
        except Exception as exc:
            task_logging.error(main(),'Geometry generation',exc)
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


def projection_material(path,key,pack):
    image=next((im for im in bpy.data.images if im.get('camgeolab_projection')==key),None)
    if image is None:
        image=bpy.data.images.load(path,check_existing=True);image['camgeolab_projection']=key
    if pack and not image.packed_file:image.pack()
    if image.packed_file:image.filepath='//CamGeoLab_Projection_'+hashlib.sha256(key.encode()).hexdigest()[:16]+'.png'
    material=bpy.data.materials.new('CamGeoLab Projection');material.use_nodes=True
    nodes=material.node_tree.nodes;nodes.clear()
    output=nodes.new('ShaderNodeOutputMaterial');emission=nodes.new('ShaderNodeEmission')
    texture=nodes.new('ShaderNodeTexImage');texture.image=image;texture.extension='CLIP'
    mapping=nodes.new('ShaderNodeUVMap');mapping.uv_map='CamGeoLabProjection'
    links=material.node_tree.links
    links.new(mapping.outputs['UV'],texture.inputs['Vector'])
    links.new(texture.outputs['Color'],emission.inputs['Color'])
    links.new(emission.outputs['Emission'],output.inputs['Surface'])
    return material


def is_point_output(obj):
    if obj is None:return False
    try:return json.loads(obj.get('camgeolab_scene','{}')).get('output_kind')=='POINTS'
    except (ValueError,TypeError):return False


class CAMGEOLAB_OT_scene_projection(Operator):
    bl_idname = 'camgeolab.scene_projection'
    bl_label = 'Apply Camera Projection'
    bl_description = 'Apply source-view textures to a generated multi-view mesh, or project the cached image onto a single-view mesh'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls,context):
        obj=context.scene.camgeolab_scene.target or context.active_object
        return cached_scene_ready(context) and context.mode=='OBJECT' and bool(obj and obj.type=='MESH' and not is_point_output(obj))

    def execute(self, context):
        try:
            data, matrix = result(context, validate_views=True)
            props = context.scene.camgeolab_scene
            obj = props.target or context.active_object
            if is_point_output(obj):raise ValueError('Point clouds use their stored point colours')
            if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
                raise ValueError('Choose a mesh in Object Mode')
            if obj.library or obj.data.library or obj.data.users > 1:
                raise ValueError('Use a local mesh with single-user data for projection')
            if data.get('surfaces'):
                attribute=obj.data.attributes.get('camgeolab_view')
                metadata=json.loads(obj.get('camgeolab_scene','{}'))
                if attribute is None or metadata.get('depth_key')!=data['key'] or not obj.data.uv_layers.get('CamGeoLabProjection'):
                    raise ValueError('Create a multi-view mesh before applying view textures')
                views=np.empty(len(obj.data.polygons),dtype='int32');attribute.data.foreach_get('value',views)
                slots={}
                for i in np.unique(views):
                    if i<0 or i>=len(data['surface_textures']):raise ValueError('Create a multi-view mesh before applying view textures')
                    slots[int(i)]=len(obj.data.materials)
                    obj.data.materials.append(projection_material(data['surface_textures'][i],data['key']+':view:'+str(i),props.pack_texture))
                obj.data.polygons.foreach_set('material_index',np.array([slots[int(i)] for i in views],dtype='int32'))
                return {'FINISHED'}
            transform = matrix.inverted() @ obj.matrix_world
            vertices = np.array([list(transform @ v.co) for v in obj.data.vertices])
            if not len(vertices) or (vertices[:, 2] >= -1e-6).any():
                raise ValueError('Projection mesh must be entirely in front of the camera')
            fx, fy, cx, cy = data['intrinsics']
            z = -vertices[:, 2]
            uv = np.stack(((vertices[:, 0]/z*fx+cx)/data['width'],
                           1-(-vertices[:, 1]/z*fy+cy)/data['height']), -1)
            layer = obj.data.uv_layers.get('CamGeoLabProjection') or obj.data.uv_layers.new(name='CamGeoLabProjection')
            indices = np.empty(len(obj.data.loops), np.int32)
            obj.data.loops.foreach_get('vertex_index', indices)
            layer.data.foreach_set('uv', uv[indices].astype('float32').ravel())
            material=projection_material(data['texture'],data['key'],props.pack_texture)
            obj.data.materials.append(material)
            slot = len(obj.data.materials)-1
            for face in obj.data.polygons:
                face.material_index = slot
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, tr(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_PT_scene_source(Panel):
    bl_label = 'Scene Reconstruction'
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = 'CamGeoLab'
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 10

    def draw(self, context):
        self.layout.operator('camgeolab.scene_source', icon='OUTLINER_OB_MESH')
        self.layout.label(text=tr('Scene Reconstruction is in the 3D View CamGeoLab tab'))


def draw_volume_resolution(layout,surface):
    volume=surface.get('volume',{})
    if volume.get('resolution_limited'):
        layout.label(text=tr('Volume resolution: {requested} to {effective} (grid limit)').format(
            requested=volume['requested_resolution'],effective=volume['effective_resolution']),icon='INFO')
    grid=surface.get('grid_sampling',{})
    if grid.get('limited'):
        layout.label(text=tr('Grid resolution: {requested} to {effective} (vertex limit)').format(
            requested=' × '.join(map(str,grid['requested_size'])),effective=' × '.join(map(str,grid['effective_size']))),icon='INFO')


def draw_adaptive_details(layout,props,data):
    if data:
        sampling=data.get('depth_sampling',{})
        if sampling.get('limited'):
            label='DA3 resolution: {requested} to {effective}' if sampling.get('kind')=='DA3' else 'MoGe quality: {requested} to {effective}'
            layout.label(text=tr(label).format(requested=sampling['requested'],effective=sampling['effective']),icon='INFO')
    if props.target and props.target.get('camgeolab_scene'):
        refinement=json.loads(props.target['camgeolab_scene']).get('refinement') or {}
        sampling=refinement.get('anchor_sampling',{})
        if sampling.get('limited'):
            layout.label(text=tr('Track anchors: {requested} to {effective} (anchor limit)').format(
                requested=sampling['available'],effective=sampling['selected']),icon='INFO')
    if props.point_target and props.point_target.get('camgeolab_scene'):
        sampling=json.loads(props.point_target['camgeolab_scene']).get('point_sampling') or {}
        if sampling.get('limited'):
            layout.label(text=tr('Points: {requested} to {effective} (point limit)').format(
                requested=sampling['requested_points'],effective=sampling['points']),icon='INFO')


def draw_scene_environment(layout,props):
    header,body=layout.panel('geocalib_depth_environment',default_closed=True)
    header.label(text=tr('Depth Environment'))
    if body:
        body.operator('camgeolab.scene_setup',icon='IMPORT')
        repair=body.row();repair.enabled=props.depth_method!='EXTERNAL'
        repair.operator('camgeolab.scene_depth',text=tr('Repair Selected Depth Environment'),icon='FILE_REFRESH').repair=True
        body.operator('camgeolab.open_log',icon='TEXT');body.operator('camgeolab.scene_cache',icon='FILE_FOLDER')
    main().cache_tools.draw(layout)


def draw_exclusion_mask(layout,props):
    selected=props.fusion_mask_clip if props.fusion_mask_source=='CLIP' else props.fusion_mask_image
    header,body=layout.panel('camgeolab_exclusion_mask',default_closed=not bool(selected))
    header.label(text=tr('Exclusion Mask'))
    if body:
        body.row(align=True).prop(props,'fusion_mask_source',expand=True)
        if props.fusion_mask_source=='IMAGE':
            body.template_ID(props,'fusion_mask_image',open='image.open')
            if selected and props.fusion_mask_settings:
                body.label(text=tr('Use an undistorted mask'))
                head,details=body.panel('camgeolab_mask_image_details',default_closed=True)
                head.label(text=tr('Image Settings'))
                if details:
                    details.template_image(props,'fusion_mask_image',props.fusion_mask_settings.image_user,compact=True)
                    if props.fusion_mask_settings.users>1:
                        details.operator('camgeolab.mask_timing_single_user',icon='DUPLICATE')
        else:
            body.template_ID(props,'fusion_mask_clip',open='clip.open')
            main_clip=current_clip(bpy.context) if props.source_type=='CLIP' else None
            differences=scene_masks.differences(main_clip,selected)
            for difference in differences:body.label(text=tr(difference),icon='ERROR')
            if any('timing' in d or 'lens' in d for d in differences):
                body.operator('camgeolab.sync_mask_clip',icon='FILE_REFRESH')
            if selected:
                head,details=body.panel('camgeolab_mask_clip_details',default_closed=True)
                head.label(text=tr('Footage Details'))
                if details:
                    details.prop(selected,'frame_start');details.prop(selected,'frame_offset')
                    details.label(text=tr('Edit lens settings in the Clip Editor'))
        options=body.column();options.enabled=bool(selected)
        options.prop(props,'fusion_mask_invert')
        options.prop(props,'fusion_mask_margin')


def draw_scene_compact(layout,context,props,planned_mode,data,ready):
    box=layout.box();box.label(text=tr('Depth'),icon='IMAGE_ZDEPTH');box.prop(props,'depth_method')
    if props.depth_method=='DA3':
        if scene_inputs.animated(props):
            box.prop(props,'frame_mode')
            if props.frame_mode=='AUTO':
                samples=box.row(align=True);samples.prop(props,'frame_count');samples.prop(props,'include_endpoints')
                box.prop(props,'frame_range_mode')
                if props.frame_range_mode=='CUSTOM':
                    row=box.row(align=True);row.prop(props,'frame_start');row.prop(props,'frame_end')
            elif props.frame_mode=='CUSTOM':box.prop(props,'frame_custom')
            if planned_mode=='MULTI':box.prop(props,'mesh_source')
    elif props.depth_method=='EXTERNAL':box.prop(props,'depth_file')
    box=layout.box();box.label(text=tr('Geometry'),icon='MESH_GRID')
    box.prop(props,'output_kind')
    mesh_output=props.output_kind!='POINTS'
    if props.output_kind!='MESH':
        box.prop(props,'point_step');box.prop(props,'point_size')
    volume=props.depth_method=='DA3' and planned_mode=='MULTI' and props.mesh_source=='FUSED'
    if volume and mesh_output:box.prop(props,'mesh_method')
    if volume and not mesh_output:box.prop(props,'image_refine')
    if volume and props.mesh_method=='VOLUME' and mesh_output:
        header,body=box.panel('geocalib_volume_options',default_closed=True)
        header.label(text=tr('Mesh Details'))
        if body:
            body.prop(props,'volume_resolution');body.prop(props,'volume_triangles')
            body.prop(props,'image_refine');body.prop(props,'visibility_cleanup')
    elif mesh_output:
        box.prop(props,'step')
        if volume:box.prop(props,'grid_cleanup')
    if not (props.depth_method=='DA3' and planned_mode=='MULTI') or abs(props.scale-1)>1e-6:box.prop(props,'scale')
    projection=box.row();projection.enabled=mesh_output;projection.prop(props,'auto_project')
    if mesh_output:box.prop(props,'add_decimate')
    if volume:draw_exclusion_mask(layout,props)
    header,body=layout.panel('camgeolab_scene_results',default_closed=True)
    header.label(text=tr('Result Details'))
    if body:
        body.prop(props,'target')
        draw_adaptive_details(body,props,data)
        if props.point_target and props.point_target!=props.target:body.prop(props,'point_target')
        if data:
            body.label(text=tr('Cached sample frames: {frames}').format(frames=', '.join(str(v['entry']['frame']) for v in data.get('views',[]))))
        if props.target and props.target.get('camgeolab_scene'):
            surface=json.loads(props.target['camgeolab_scene']).get('surface_mesh')
            if surface:
                body.label(text=tr('Faces {kept}; duplicates removed {removed}').format(kept=surface['retained_faces'],removed=surface['duplicate_faces']))
                draw_volume_resolution(body,surface)
    draw_scene_environment(layout,props)


class CAMGEOLAB_PT_scene(Panel):
    bl_label = 'Scene Reconstruction'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'CamGeoLab'

    def draw_header_preset(self,context):
        self.layout.enabled=scene_idle()
        self.layout.emboss='NONE'
        self.layout.popover(panel='CAMGEOLAB_PT_scene_presets',icon='PRESET',text='')

    def draw(self, context):
        layout, props = self.layout, context.scene.camgeolab_scene
        if _message:
            layout.label(text=tr(_message)[:80])
        if props.total_seconds and not busy():layout.label(text=tr('Total Processing Time')+f': {props.total_seconds:.2f} s')
        if busy():
            layout.operator('camgeolab.scene_cancel', icon='CANCEL')
        controls = layout.column()
        controls.enabled = not busy() and main()._job is None
        clip = current_clip(context)
        planned_mode='SINGLE' if not scene_inputs.animated(props) or props.frame_mode=='CURRENT' else 'MULTI'
        if props.depth_method=='DA3' and clip:
            try:
                planned=scene_views.selected_frames(context,importlib.import_module(__name__))
                planned_mode='SINGLE' if len(planned)==1 else 'MULTI'
            except (ValueError,OSError):pass
        run = controls.row()
        packages_ready=scene_environment(context)['ready']
        run.enabled = scene_input_ready(context) and context.mode=='OBJECT' and packages_ready
        run.scale_y = 1.4
        op = run.operator('camgeolab.scene_depth', text=tr('Run Reconstruction'), icon='PLAY')
        op.build, op.external = True, props.depth_method == 'EXTERNAL'
        if not packages_ready:
            setup=controls.box()
            setup.label(text=tr('Install reconstruction packages before running'),icon='INFO')
            setup.label(text=tr('Only packages for the selected settings will be installed'))
            setup.label(text=tr('Depth model weights download on first estimation'))
            if not bpy.app.online_access:
                setup.label(text=tr('Enable online access for depth environment setup'),icon='INFO')
            setup.operator('camgeolab.scene_setup',icon='IMPORT')
        if props.depth_method=='DA3' and planned_mode=='MULTI' and context.scene.camera:
            if not camera_has_motion_source(context.scene.camera):
                warning=controls.box()
                warning.label(text=tr('The scene camera appears stationary'),icon='ERROR')
                warning.label(text=tr('Use a tracked camera with translation or Current Frame Only'))
        controls.prop(props,'quality_preset')
        controls.prop(props,'advanced_mode')
        controls.row(align=True).prop(props,'source_type',expand=True)
        if context.scene.camera and context.scene.camera.data.background_images:
            controls.operator('camgeolab.scene_background',icon='IMAGE_BACKGROUND')
        if props.source_type=='IMAGE':
            controls.template_ID(props,'image',open='image.open')
            user=scene_inputs.image_user(props)
            if scene_inputs.image(props) and user:
                header,body=controls.panel('camgeolab_image_settings',default_closed=True)
                header.label(text=tr('Image Settings'))
                if body:
                    if props.image_settings.users>1:
                        body.label(text=tr('Image timing is shared'),icon='LINKED')
                        body.operator('camgeolab.scene_image_single_user',icon='DUPLICATE')
                    body.template_image(props,'image',user,compact=True)
        else:
            controls.template_ID(props,'clip',open='clip.open')
            if clip:
                header,body=controls.panel('camgeolab_clip_details',default_closed=True)
                header.label(text=tr('Footage Details'))
                if body:
                    body.label(text=tr('Edit footage settings in the Clip Editor'),icon='INFO')
                    details=body.column();details.enabled=False
                    details.prop(clip,'filepath')
                    details.prop(clip,'frame_start');details.prop(clip,'frame_offset')
                    details.prop(clip,'frame_duration')
                    details.prop(clip.colorspace_settings,'name',text=tr('Color Space'))
                    details.label(text=f'{clip.size[0]} × {clip.size[1]}')
            if clip and not props.clip:
                controls.label(text=clip.name,icon='TRACKER')
                controls.operator('camgeolab.scene_source',text=tr('Use Detected Clip'),icon='IMPORT')
            elif clip and props.advanced_mode:
                controls.label(text=clip.name, icon='TRACKER')
        controls.label(text=tr('Current frame: {frame}').format(frame=context.scene.frame_current))
        controls.prop(context.scene, 'camera')
        mismatch=lens_mismatch(context,clip)
        if mismatch:
            controls.label(text=tr('A perspective scene camera is required' if context.scene.camera.data.type!='PERSP' else 'Clip and scene camera lenses differ'),icon='ERROR')
            controls.prop(props, 'lens_source')
            controls.operator('camgeolab.scene_lens', icon='CAMERA_DATA')
        ready,raw_ready,data=False,False,None
        if clip and clip.camgeolab_scene.result:
            try:
                data=cached_reference_data(clip) if props.mesh_source=='FUSED' else raw_result(context)[0]
                ready,raw_ready=True,True
                if props.advanced_mode:
                    draw_adaptive_details(controls,props,data)
                    controls.label(text=f"{data['width']} × {data['height']}", icon='IMAGE_DATA')
                    controls.label(text=tr('Cached depth: {backend}').format(backend='DA3' if data.get('da3_mode') else 'External' if data['backend'] == 'external' else 'MoGe-2'))
                if data.get('views') and props.advanced_mode:
                    controls.label(text=tr('Cached sample frames: {frames}').format(frames=', '.join(str(v['entry']['frame']) for v in data['views'])))
                backend = 'DA3' if data.get('da3_mode') else 'EXTERNAL' if data['backend'] == 'external' else 'MOGE'
                if backend != props.depth_method or (backend == 'DA3' and data['da3_mode'] != planned_mode):
                    ready = False
                    controls.label(text=tr('Run to load the selected depth backend'), icon='INFO')
                if ready and fusion_enabled(context,data):
                    try:fused_cache_data(context,data)
                    except (ValueError,OSError,KeyError) as exc:
                        ready=False
                        controls.label(text=tr(str(exc))[:80],icon='INFO')
            except (ValueError, OSError, KeyError) as exc:
                controls.label(text=tr(str(exc))[:80], icon='INFO')
        if clip and clip.size[0] and clip.size[1]:
            render = context.scene.render
            if abs((render.resolution_x*render.pixel_aspect_x)/(render.resolution_y*render.pixel_aspect_y)-clip.size[0]/clip.size[1]) > .001:
                controls.label(text=tr('Match the render aspect ratio to the clip for preview'), icon='INFO')
        if not props.advanced_mode:
            draw_scene_compact(controls,context,props,planned_mode,data,ready)
            return
        box = controls.box()
        box.label(text=tr('Depth'), icon='IMAGE_ZDEPTH')
        box.prop(props, 'depth_method')
        box.prop(props, 'max_edge')
        if props.depth_method == 'MOGE':
            box.prop(props, 'resolution')
            box.prop(context.scene.camgeolab, 'device')
        elif props.depth_method == 'DA3':
            if scene_inputs.animated(props):
                box.prop(props,'frame_mode')
                if props.frame_mode == 'AUTO':
                    samples=box.row(align=True);samples.prop(props,'frame_count');samples.prop(props,'include_endpoints')
                    box.prop(props,'frame_range_mode')
                    box.prop(props,'frame_quality')
                    if props.frame_range_mode == 'CUSTOM':
                        row=box.row(align=True)
                        row.prop(props,'frame_start');row.prop(props,'frame_end')
                elif props.frame_mode == 'CUSTOM':
                    box.prop(props,'frame_custom')
                try:
                    frames=scene_views.selected_frames(context,importlib.import_module(__name__))
                    box.label(text=tr('{count} samples from {total} candidates').format(count=min(props.frame_count,len(frames)),total=len(frames)) if props.frame_mode=='AUTO' and props.frame_quality else tr('{count} image(s)').format(count=len(frames)))
                    box.label(text=', '.join(map(str,frames))[:100])
                except (ValueError,OSError) as exc:
                    box.label(text=tr(str(exc))[:90],icon='INFO')
            box.prop(props, 'da3_resolution')
            box.prop(context.scene.camgeolab, 'device')
        else:
            box.prop(props, 'depth_file')
        box.prop(props, 'reuse')
        estimate=box.row();estimate.enabled=scene_input_ready(context)
        estimate.operator('camgeolab.scene_depth', text=tr('Import Depth' if props.depth_method == 'EXTERNAL' else 'Estimate Depth'), icon='IMAGE_DATA').external = props.depth_method == 'EXTERNAL'
        if props.depth_method=='DA3' and planned_mode=='MULTI':
            controls.prop(props,'mesh_source')
            if props.mesh_source=='FUSED':
                box=controls.box()
                box.label(text=tr('Static Background Fusion'),icon='MOD_REMESH')
                box.label(text=tr('Multi-view surfaces; occluded layers retained'))
                border=box.row();border.enabled=props.fusion_reject
                border.prop(props,'fusion_keep_borders')
                box.prop(props,'fusion_resolution')
                box.prop(props,'fusion_reject')
                filtering=box.column();filtering.enabled=props.fusion_reject
                filtering.prop(props,'fusion_tolerance')
                filtering.prop(props,'fusion_min_views')
                filtering.prop(props,'fusion_motion')
                flow=filtering.row();flow.enabled=props.fusion_motion
                flow.prop(props,'fusion_motion_pixels')
                draw_exclusion_mask(box,props)
                box.prop(props,'fusion_confidence')
                update=box.row()
                update.enabled=raw_ready and bool(data and data.get('da3_mode')=='MULTI')
                update.operator('camgeolab.scene_fuse',icon='FILE_REFRESH')
                if clip and clip.camgeolab_scene.fusion_result:
                    info=json.loads(clip.camgeolab_scene.fusion_result)
                    report=info['fusion']['report']
                    box.label(text=tr('3D surfaces from {count} views').format(count=len(info.get('views',[]))))
                    box.label(text=tr('Accepted {accepted}; rejected {rejected} samples').format(accepted=report['accepted_samples'],rejected=report['rejected_samples']))
                    if props.target and props.target.get('camgeolab_scene'):
                        metadata=json.loads(props.target['camgeolab_scene'])
                        surface=metadata.get('surface_mesh')
                        if surface and metadata.get('depth_key')==info['key']:
                            box.label(text=tr('Faces {kept}; duplicates removed {removed}').format(kept=surface['retained_faces'],removed=surface['duplicate_faces']))
                            draw_volume_resolution(box,surface)
        box = controls.box()
        box.label(text=tr('Geometry'), icon='MESH_GRID')
        box.prop(props,'output_kind')
        mesh_output=props.output_kind!='POINTS'
        if mesh_output:box.prop(props,'add_decimate')
        if props.output_kind!='MESH':
            box.prop(props,'point_step');box.prop(props,'point_size')
        scene_scale = props.depth_method == 'DA3' and planned_mode == 'MULTI'
        volume=scene_scale and props.mesh_source=='FUSED'
        if volume and mesh_output:box.prop(props,'mesh_method')
        if volume and not mesh_output:box.prop(props,'image_refine')
        volume=volume and props.mesh_method=='VOLUME' and mesh_output
        if volume:
            box.prop(props,'volume_resolution');box.prop(props,'volume_triangles')
            box.prop(props,'image_refine');box.prop(props,'visibility_cleanup')
        elif mesh_output and scene_scale and props.mesh_source=='FUSED':box.prop(props,'grid_cleanup')
        if scene_scale:
            track=box.row();track.enabled=props.mesh_source!='FUSED'
            track.prop(props, 'da3_track_refine')
        refinement = box.column()
        refinement.enabled = props.source_type!='IMAGE' and (not scene_scale or props.da3_track_refine) and not (scene_scale and props.mesh_source=='FUSED')
        refinement.prop(props, 'track_refine')
        if props.track_refine != 'OFF':
            local = refinement.row()
            local.enabled = props.track_refine == 'LOCAL'
            local.prop(props, 'track_strength')
            header, body = refinement.panel('geocalib_track_refinement', default_closed=True)
            header.label(text=tr('Track Refinement Details'))
            if body:
                model = body.row()
                model.enabled = props.track_refine == 'LOCAL'
                model.prop(props, 'track_alignment')
                body.prop(props, 'track_max_error')
                body.prop(props, 'track_min_angle')
                body.label(text=tr('Depth Scale is an additional multiplier'))
                update = body.row()
                update.enabled = ready
                update.operator('camgeolab.scene_refine', icon='FILE_REFRESH')
                if props.refinement_info:
                    info = json.loads(props.refinement_info)
                    body.label(text=tr('Last refinement: frame {frame}').format(frame=info['frame']))
                    body.label(text=tr(info['status']))
                    if 'used' in info:
                        body.label(text=tr('Anchors: {used}/{total}; scale {scale}').format(used=info['used'], total=info['total'], scale=f"{info['scale']:.5g}"))
                        if info.get('global_fit'):
                            body.label(text=tr(info['global_fit']['validation']))
                            if info['global_fit']['model'] == 'AFFINE':
                                body.label(text=tr('Depth offset: {value}').format(value=f"{info['offset']:.5g}"))
                        if info['used']:
                            body.label(text=tr('Anchor depth error: {before} to {after}').format(before=f"{info['before']:.1%}", after=f"{info['after']:.1%}"))
                            body.label(text=tr('Maximum local correction: {value}').format(value=f"{info['max_local']:.1%}"))
                        for reason, count in info['rejected'].items():
                            body.label(text=f'{tr(reason)}: {count}')
        box.prop(props, 'scale')
        fit = box.row()
        fit.enabled = props.track_refine == 'OFF' and ready and bool(clip and camera_tracking(clip).reconstruction.is_valid)
        fit.operator('camgeolab.scene_scale', icon='TRACKING')
        density=box.row();density.enabled=mesh_output and not volume;density.prop(props,'step')
        box.prop(props,'hide_previous_results')
        edge=box.row();edge.enabled=mesh_output and not volume;edge.prop(props,'edge_limit')
        box.prop(props, 'mask')
        if props.mask:
            box.prop(props, 'mask_threshold')
            box.prop(props, 'invert_mask')
        create = box.row()
        create.enabled = ready and context.mode == 'OBJECT'
        create.operator('camgeolab.scene_mesh', icon='OUTLINER_OB_MESH')
        box = controls.box()
        box.label(text=tr('Projection'), icon='MATERIAL')
        projection=box.row();projection.enabled=mesh_output;projection.prop(props,'auto_project')
        box.prop(props, 'target')
        box.prop(props, 'pack_texture')
        project = box.row()
        project.enabled = ready and context.mode == 'OBJECT'
        project.operator('camgeolab.scene_projection', icon='UV')
        draw_scene_environment(controls,props)


CLASSES = (CAMGEOLAB_SceneResult, CAMGEOLAB_SceneSettings, CAMGEOLAB_OT_scene_source, CAMGEOLAB_OT_scene_background, CAMGEOLAB_OT_scene_image_single_user, CAMGEOLAB_OT_scene_setup, CAMGEOLAB_OT_scene_depth,
           CAMGEOLAB_OT_scene_cancel, CAMGEOLAB_OT_scene_lens, CAMGEOLAB_OT_sync_mask_clip, CAMGEOLAB_OT_mask_timing_single_user, CAMGEOLAB_OT_scene_cache, CAMGEOLAB_OT_scene_scale, CAMGEOLAB_OT_scene_refine, CAMGEOLAB_OT_scene_mesh,
           CAMGEOLAB_OT_scene_projection, CAMGEOLAB_OT_scene_fuse, CAMGEOLAB_PT_scene_source, CAMGEOLAB_PT_scene)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.camgeolab_scene = PointerProperty(type=CAMGEOLAB_SceneSettings)
    bpy.types.MovieClip.camgeolab_scene = PointerProperty(type=CAMGEOLAB_SceneResult)
    bpy.types.Image.camgeolab_scene = PointerProperty(type=CAMGEOLAB_SceneResult)
    bpy.app.handlers.load_pre.append(cancel)
    atexit.register(cancel)


def unregister():
    cancel()
    atexit.unregister(cancel)
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
    if cancel in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(cancel)
    del bpy.types.MovieClip.camgeolab_scene
    del bpy.types.Image.camgeolab_scene
    del bpy.types.Scene.camgeolab_scene
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
