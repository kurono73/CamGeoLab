"""Native Blender exclusion-mask inputs and explicit one-way Clip synchronization."""
from pathlib import Path


def update_image(self,context):
    import bpy
    if self.fusion_mask_image and not self.fusion_mask_settings:
        self.fusion_mask_settings=bpy.data.textures.new('CamGeoLab Mask Timing',type='IMAGE')
        self.fusion_mask_settings.image_user.use_auto_refresh=True
    if self.fusion_mask_settings:self.fusion_mask_settings.image=self.fusion_mask_image


def differences(main,mask):
    if not main or not mask or main==mask:return []
    from .scene_native_lens import camera_settings
    result=[]
    if (main.frame_start,main.frame_offset)!=(mask.frame_start,mask.frame_offset):result.append('Mask timing differs from the input Clip')
    if camera_settings(main)!=camera_settings(mask):result.append('Mask lens differs from the input Clip')
    if tuple(main.size)!=tuple(mask.size):result.append('Mask dimensions differ from the input Clip')
    return result


def synchronize(main,mask):
    from .scene_native_lens import camera_settings
    if main==mask:return
    if mask.library:raise ValueError('Linked mask Clips cannot be edited')
    mask.frame_start=main.frame_start;mask.frame_offset=main.frame_offset
    for key,value in camera_settings(main).items():setattr(mask.tracking.camera,key,value)


def settings(context,tools):
    """Stable descriptor; per-view paths are resolved by Blender for ImageUser."""
    from types import SimpleNamespace
    import bpy
    from . import scene_inputs
    from .scene_native_lens import native_lens
    p=context.scene.camgeolab_scene
    if p.fusion_mask_source=='CLIP':
        clip=p.fusion_mask_clip
        if not clip:return None
        root=Path(bpy.path.abspath(tools.main().preferences().runtime_path)).parent/'scene_cache'
        return dict(kind='CLIP',source=tools.main().clip_source(clip),lens=native_lens(clip,root))
    if not p.fusion_mask_image:return None
    proxy=SimpleNamespace(image=p.fusion_mask_image,image_settings=p.fusion_mask_settings)
    data=scene_inputs.source(proxy)
    # Resolve animated Image paths with ImageUser itself (handles numbering,
    # cyclic/clamped frames and offsets exactly as the input does).
    return dict(kind='IMAGE',source=data)


def views(context,base_views,descriptor):
    if not descriptor:return []
    from types import SimpleNamespace
    from . import scene_inputs
    from .core import source_index,sequence_path
    p=context.scene.camgeolab_scene;result=[]
    for view in base_views:
        frame=view['entry']['frame']
        if descriptor['kind']=='IMAGE':
            source=scene_inputs.source(SimpleNamespace(image=p.fusion_mask_image,image_settings=p.fusion_mask_settings),frame)
            index=max(0,source['image_frame']-1)
        else:
            source=dict(descriptor['source']);index=source_index(frame,source['frame_start'],source['frame_offset'])
            if index<source['frame_offset'] or index>=source['duration']:raise ValueError('Mask Clip does not cover the selected frames')
        path=Path(source.get('frame_path') or (source['path'] if source['type']=='MOVIE' else sequence_path(source['path'],index)))
        stamp=path.stat()
        result.append(dict(source=source,entry=dict(frame=frame,source_index=index),file=[str(path),stamp.st_size,stamp.st_mtime_ns],
                           lens=descriptor.get('lens')))
    return result
