"""Cache-only background fusion worker, including per-frame exclusion masks."""
from pathlib import Path
import re
import uuid
import numpy as np
try:
    from .core import write_json,sequence_path
    from .scene_fusion import fuse
    from .scene_geometry import raw_pixels
    from .scene_config import FUSION_SCHEMA
except ImportError:
    from core import write_json,sequence_path
    from scene_fusion import fuse
    from scene_geometry import raw_pixels
    from scene_config import FUSION_SCHEMA


def input_frame(view):
    """Match sequence file numbers, or one-based decoded movie frames."""
    source=view['source'];index=view['entry']['source_index']
    if source['type']!='MOVIE':
        path=source.get('frame_path')
        if not path:
            path=view['file'][0] if view.get('file') else sequence_path(source['path'],index)
        match=re.search(r'(\d+)(\D*)$',Path(path).stem)
        if match:return int(match[1])
    return index+1


def mask_path(pattern,view,sequence=True):
    if not sequence:return Path(pattern)
    frame=input_frame(view)
    def replace(match):
        width=int(match[1] or 0)
        if width>12:raise ValueError('Mask frame padding must be at most 12 digits')
        return str(frame).zfill(width)
    result=re.sub(r'\{frame(?::0?(\d+)d)?\}',replace,pattern)
    if '{' in result or '}' in result:
        raise ValueError('Use {frame} or {frame:04d} in the exclusion mask path')
    path=Path(result)
    if result==pattern:
        match=re.search(r'(\d+)(\D*)$',path.stem)
        if match:
            stem=path.stem[:match.start(1)]+str(frame).zfill(len(match[1]))+match[2]
            path=path.with_name(stem+path.suffix)
    return path


def mask_signature(pattern,views,sequence=True):
    if not pattern:return []
    result=[]
    for view in views:
        path=mask_path(pattern,view,sequence)
        stat=path.stat()
        result.append([str(path),stat.st_size,stat.st_mtime_ns])
    return result


def bundle_signature(base):
    path=Path(base['view_depths']);stat=path.stat()
    return [str(path),stat.st_size,stat.st_mtime_ns]


def run(job,status,prepare):
    import cv2
    base=job['base']
    settings=job['settings']
    if bundle_signature(base)!=job['bundle_stamp']:
        raise ValueError('Depth cache changed; fuse the background again')
    with np.load(base['view_depths'],allow_pickle=False) as archive:
        depths=archive['depth'].copy()
        valid=archive['valid'].astype(bool)
        ks=archive['intrinsics'].copy()
        poses=archive['extrinsics'].copy()
        confidence=archive['confidence'].copy() if 'confidence' in archive else None
    n,oh,ow=depths.shape
    ratio=min(1,settings['resolution']/max(oh,ow))
    w,h=round(ow*ratio),round(oh*ratio)
    images=[]
    native='mask_input' in settings
    masks=job['masks'] if native else mask_signature(settings['mask_pattern'],base['views'],settings['mask_sequence'])
    if native:
        for item in masks:
            path=Path(item['file'][0]);stamp=path.stat()
            if item['file']!=[str(path),stamp.st_size,stamp.st_mtime_ns]:
                raise ValueError('Exclusion masks changed; run fusion again')
    if masks != job['masks']:
        raise ValueError('Exclusion masks changed; run fusion again')
    resized,good,trust=[],[],[]
    for i,view in enumerate(base['views']):
        status(job,'Preparing fusion views',.05+.1*i/n)
        result=base.get('view_results',[])
        if result:
            rgb=cv2.imdecode(np.fromfile(result[i]['texture'],np.uint8),cv2.IMREAD_COLOR)
            rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        else:
            rgb=prepare(dict(job,snapshot=view,max_edge=max(ow,oh)))[0]
        images.append(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA))
        z=cv2.resize(depths[i],(w,h),interpolation=cv2.INTER_NEAREST)
        v=cv2.resize(valid[i].astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        strong=np.ones_like(v)
        if confidence is not None and settings['confidence']>0:
            c=cv2.resize(confidence[i],(w,h))
            v &= np.isfinite(c)
            if v.any():strong = c>=np.percentile(c[v],settings['confidence'])
        if masks:
            if native:
                try:from .scene_worker import read_source
                except ImportError:from scene_worker import read_source
                raw=read_source(masks[i])
            else:raw=cv2.imdecode(np.fromfile(masks[i][0],np.uint8),cv2.IMREAD_UNCHANGED)
            if raw is None or raw.shape[:2]!=(view['source']['height'],view['source']['width']):
                raise ValueError('Exclusion masks must match the original clip dimensions')
            channel=raw[...,2] if raw.ndim==3 else raw
            if not np.isfinite(channel).all():raise ValueError('Non-finite exclusion mask pixels')
            threshold=np.iinfo(channel.dtype).max*.5 if channel.dtype.kind in 'iu' else .5
            yy,xx=np.mgrid[:h,:w]
            fx,fy,cx,cy=view['intrinsics']
            ideal=np.stack(((xx+.5)*view['source']['width']/w+cx-view['source']['width']/2,
                            (yy+.5)*view['source']['height']/h+cy-view['source']['height']/2),-1)
            lens=masks[i]['lens'] if native else view['lens']
            distorted=(raw_pixels(ideal,lens) if lens else ideal)-.5
            binary=channel>threshold
            if settings['mask_invert']:binary=~binary
            excluded=cv2.remap(binary.astype('uint8'),np.nan_to_num(distorted[...,0],nan=-1).astype('float32'),
                               np.nan_to_num(distorted[...,1],nan=-1).astype('float32'),cv2.INTER_NEAREST)
            if settings['mask_margin']:
                r=settings['mask_margin']
                excluded=cv2.dilate(excluded,np.ones((2*r+1,2*r+1),np.uint8))
            v &= excluded==0
        resized.append(z);good.append(v);trust.append(strong)
    ks[:,0,:]*=w/ow;ks[:,1,:]*=h/oh
    surface_valid=np.zeros((n,h,w),bool)
    depth,valid,rgb,source,report=fuse(np.stack(resized),np.stack(good),ks,poses,images,target=base.get('target_view',0),
        tolerance=settings['tolerance'],min_views=settings['min_views'],reject=settings['reject'],
        motion=settings['motion'],motion_pixels=settings['motion_pixels'],
        expand=settings.get('expand',False),keep_borders=settings.get('keep_borders',True),
        trusted=np.stack(trust),
        surface_valid=surface_valid,
        progress=lambda p:status(job,'Fusing static background',.2+.7*p))
    if not surface_valid.any():raise ValueError('No consistent background; adjust fusion tolerance, masks or sample frames')
    folder=Path(job['result_dir']);folder.mkdir(parents=True,exist_ok=True)
    # Publish immutable generation files. Another Blender process can still be
    # reading the previous generation while this result is being produced.
    generation=uuid.uuid4().hex
    surface_path=folder/(generation+'-surfaces.npz')
    temporary=folder/(uuid.uuid4().hex+'.npz')
    np.savez_compressed(temporary,depth=np.stack(resized),valid=surface_valid,intrinsics=ks,extrinsics=poses)
    temporary.replace(surface_path)
    textures=[]
    for i,image in enumerate(images):
        ok,png=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('Could not create projection texture')
        texture=folder/f'{generation}-view_{i}.png';temporary=folder/(uuid.uuid4().hex+'.png')
        png.tofile(temporary);temporary.replace(texture);textures.append(str(texture))
    h,w=depth.shape
    k=np.asarray(report['output_intrinsics'])
    intrinsics=list(map(float,[k[0,0],k[1,1],k[0,2],k[1,2]]))
    temporary=folder/(uuid.uuid4().hex+'.npz')
    np.savez_compressed(temporary,depth=depth,valid=valid,intrinsics=intrinsics,source_view=source)
    depth_path=folder/(generation+'-depth.npz');temporary.replace(depth_path)
    ok,png=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:raise ValueError('Could not create projection texture')
    image_path=folder/(generation+'-image.png')
    temporary=folder/(uuid.uuid4().hex+'.png');png.tofile(temporary);temporary.replace(image_path)
    if bundle_signature(base)!=job['bundle_stamp']:
        raise ValueError('Depth cache changed; fuse the background again')
    data={k:v for k,v in base.items() if k!='view_results'}
    data.update(key=job['key'],depth=str(depth_path),texture=str(image_path),intrinsics=intrinsics,
                surfaces=str(surface_path),surface_textures=textures,
                width=w,height=h,valid_pixels=int(valid.sum()),normal_available=False,
                fusion={'schema':FUSION_SCHEMA,'source_key':base['key'],'bundle_stamp':job['bundle_stamp'],'settings':settings,'masks':masks,'report':report})
    write_json(job['output'],data)
    status(job,'Fusion ready',1)
