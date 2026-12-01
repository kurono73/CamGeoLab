"""Native Image/ImageUser inputs, including camera background timing."""
from pathlib import Path


def image(props):
    return props.image


def image_user(props):
    return props.image_settings.image_user if props.image_settings else None


def animated(props):
    source=image(props) if props.source_type=='IMAGE' else None
    return props.source_type=='CLIP' or bool(source and source.source in {'SEQUENCE','MOVIE'})


def native_frame(user,frame):
    """Match Blender BKE_image_user_frame_get, including clamp then offset."""
    length=user.frame_duration
    if not length:return 0
    value=frame-user.frame_start+1
    if user.use_cyclic:value=(value-1)%length+1
    return min(max(value,0),length)+user.frame_offset


def source(props,frame=None):
    import bpy
    value=image(props);user=image_user(props)
    if not value or not user:raise ValueError('Choose an image datablock')
    if value.source not in {'FILE','SEQUENCE','MOVIE'}:
        raise ValueError('Use a saved image, image sequence or movie')
    path=bpy.path.abspath(value.filepath,library=value.library)
    result=dict(path=str(Path(path).resolve()),type='MOVIE' if value.source=='MOVIE' else 'SEQUENCE',
                frame_start=user.frame_start,frame_offset=user.frame_offset,duration=user.frame_duration,
                width=value.size[0],height=value.size[1],image_name=value.name,
                image_source=value.source,cyclic=user.use_cyclic)
    if frame is not None:
        number=native_frame(user,frame) if value.source!='FILE' else 0
        previous=user.frame_current
        try:
            user.frame_current=number
            path=value.filepath_from_user(image_user=user)
        finally:user.frame_current=previous
        result['frame_path']=str(Path(path).resolve())
        result['image_frame']=number
    return result
