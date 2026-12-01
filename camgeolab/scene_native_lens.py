"""Blender-owned lens models and cached native compositor sampling maps."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from functools import lru_cache
import numpy as np

COEFFICIENTS = ('k1','k2','k3','division_k1','division_k2','nuke_k1','nuke_k2',
                'nuke_p1','nuke_p2','brown_k1','brown_k2','brown_k3','brown_k4','brown_p1','brown_p2')
LENS_FIELDS = ('distortion_model','sensor_width','pixel_aspect','focal_length_pixels','principal_point',*COEFFICIENTS)


def camera_settings(clip):
    camera=clip.tracking.camera
    return {key:list(getattr(camera,key)) if key=='principal_point' else getattr(camera,key)
            for key in LENS_FIELDS if hasattr(camera,key)}


def tracking_parameters(clip):
    cam=clip.tracking.camera;w,h=clip.size;cx,cy=cam.principal_point_pixels
    return dict(model=cam.distortion_model.lower(),k=[getattr(cam,key,0) for key in COEFFICIENTS],
                c=[cx,h-cy],f=[cam.focal_length_pixels,cam.focal_length_pixels*cam.pixel_aspect],half=max(w,h)/2)


def native_lens(clip,cache_root):
    """Describe a map without doing I/O/rendering during UI/cache validation."""
    import bpy
    lens=tracking_parameters(clip)
    settings=camera_settings(clip)
    active={'POLYNOMIAL':('k1','k2','k3'),'DIVISION':('division_k1','division_k2'),
            'NUKE':('nuke_k1','nuke_k2','nuke_p1','nuke_p2'),
            'BROWN':('brown_k1','brown_k2','brown_k3','brown_k4','brown_p1','brown_p2')}[settings['distortion_model']]
    lens['k']=[settings.get(key,0) for key in active]
    if not any(abs(value)>1e-12 for value in lens['k']):
        # All models reduce to identity; avoid a child process for ideal lenses.
        lens.update(model='polynomial',k=[0,0,0])
        return lens
    path=Path(bpy.path.abspath(clip.filepath,library=clip.library)).resolve()
    stat=path.stat()
    spec=dict(schema=1,settings=settings,size=list(clip.size),source=str(path),
              stamp=[stat.st_size,stat.st_mtime_ns],blender=list(bpy.app.version))
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    lens.update(backend='BLENDER_NATIVE',spec=spec,blender_binary=bpy.app.binary_path,
                map_path=str(Path(cache_root)/'native_lens'/key/'map.npz'))
    return lens


def ensure_map(lens):
    if lens.get('backend')!='BLENDER_NATIVE':return
    destination=Path(lens['map_path'])
    if destination.is_file():return
    destination.parent.mkdir(parents=True,exist_ok=True)
    request=destination.parent/(uuid.uuid4().hex+'.json')
    request.write_text(json.dumps(dict(lens['spec'],output=str(destination))),encoding='utf-8')
    try:
        subprocess.run([lens['blender_binary'],'--background','--factory-startup','--disable-autoexec',
                        '--python-exit-code','1','--python',str(Path(__file__).with_name('scene_native_map_worker.py')),
                        '--',str(request)],check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    finally:request.unlink(missing_ok=True)
    if not destination.is_file():raise ValueError('Blender did not create the lens correction map')


@lru_cache(maxsize=2)
def load_map(path,mtime):
    with np.load(path,allow_pickle=False) as data:return data['pixels'].copy(),data['valid'].copy()


def raw_pixels(pixels,lens):
    """Sample Blender's mapping; never reimplement its distortion equations."""
    ensure_map(lens)
    path=Path(lens['map_path']);mapping,valid=load_map(str(path),path.stat().st_mtime_ns)
    h,w=valid.shape
    p=np.asarray(pixels,float)-.5
    inside=np.isfinite(p).all(-1)&(p[...,0]>=0)&(p[...,0]<=w-1)&(p[...,1]>=0)&(p[...,1]<=h-1)
    p=np.clip(np.nan_to_num(p),[0,0],[w-1,h-1]);lo=np.floor(p).astype(int);hi=np.minimum(lo+1,[w-1,h-1])
    x,y=lo[...,0],lo[...,1];u,v=hi[...,0],hi[...,1];a,b=(p-lo)[...,0],(p-lo)[...,1]
    result=(mapping[y,x]*(1-a)[...,None]*(1-b)[...,None]+mapping[y,u]*a[...,None]*(1-b)[...,None]
            +mapping[v,x]*(1-a)[...,None]*b[...,None]+mapping[v,u]*a[...,None]*b[...,None])
    inside &= valid[y,x]&valid[y,u]&valid[v,x]&valid[v,u]
    return np.where(inside[...,None],result,np.nan)
