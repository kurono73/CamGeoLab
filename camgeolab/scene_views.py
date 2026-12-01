"""Snapshot selection and camera conventions for pose-conditioned depth."""
import numpy as np
from types import SimpleNamespace
try:
    from . import scene_inputs
    from .core import clip_frames
except ImportError:
    import scene_inputs
    from core import clip_frames


def frame_settings(props):
    return SimpleNamespace(mode='CURRENT' if not scene_inputs.animated(props) else props.frame_mode, range_mode=props.frame_range_mode, sample_count=props.frame_count,
                           quality_sampling=props.frame_quality,range_start=props.frame_start,range_end=props.frame_end,
                           frames=props.frame_custom,include_endpoints=scene_inputs.animated(props) and props.frame_mode=='AUTO' and props.include_endpoints)


def selected_frames(context, tools):
    clip=tools.current_clip(context)
    if not clip:
        raise ValueError('Choose a movie clip for Scene / Mesh')
    scene=context.scene
    props=scene.camgeolab_scene
    if props.source_type=='IMAGE':
        if not scene_inputs.animated(props) or props.frame_mode=='CURRENT':return [scene.frame_current]
        source=scene_inputs.source(props)
        source['frame_offset']=0
    else:source=tools.main().clip_source(clip)
    return clip_frames(frame_settings(props),source,scene.frame_current,
                       scene.frame_start,scene.frame_end,[m.frame for m in scene.timeline_markers])


def camera_extrinsics(matrix):
    matrix = np.asarray(matrix, float)
    rotation = matrix[:3, :3]
    if not np.isfinite(matrix).all() or not np.allclose(rotation.T@rotation, np.eye(3), atol=2e-4) or np.linalg.det(rotation) < 0:
        raise ValueError('DA3 requires non-mirrored perspective cameras with orthogonal axes')
    return np.diag([1., -1., -1., 1.])@np.linalg.inv(matrix)


def capture(context, tools, frames=None):
    props, scene = context.scene.camgeolab_scene, context.scene
    clip = tools.current_clip(context)
    if not clip:
        raise ValueError('Choose a movie clip for Scene / Mesh')
    if frames is None:
        frames = selected_frames(context,tools)
        if props.frame_mode != 'AUTO' and len(frames)>15:
            raise ValueError('Select at most 15 frames for DA3')
    original, subframe = scene.frame_current, scene.frame_subframe
    views, extrinsics = [], []
    try:
        for frame in frames:
            scene.frame_set(frame)
            _clip, shot, matrix = tools.snapshot(context)
            views.append(shot)
            extrinsics.append(camera_extrinsics(matrix).tolist())
    finally:
        scene.frame_set(original, subframe=subframe)
    if len(views) == 2:
        raise ValueError('DA3 multi-view requires at least three distinct frames')
    centers = np.array([np.linalg.inv(ext)[:3, 3] for ext in extrinsics])
    if len(views)>1 and np.max(np.linalg.norm(centers-centers[0], axis=1)) < 1e-6:
        raise ValueError('The sampled camera has no translation; use a tracked camera or Current Frame Only')
    return views, extrinsics
