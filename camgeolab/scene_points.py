"""Depth observations as coloured oriented points; no Blender dependency."""
import numpy as np
try:
    from .scene_ownership import depth_normals
except ImportError:
    from scene_ownership import depth_normals


def srgb_to_linear(rgb):
    rgb=np.asarray(rgb,np.float32)
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def point_arrays(depths,valid,ks,poses,images,reference=0,step=4,radius=.5,mask=None,mask_intrinsics=None):
    """Return reference-CV positions; images contain top-down linear RGB."""
    chunks=[];ref=poses[reference]
    for index,(d,good,k,e,image) in enumerate(zip(depths,valid,ks,poses,images)):
        y,x=np.mgrid[:d.shape[0]:step,:d.shape[1]:step]
        keep=good[y,x]&np.isfinite(d[y,x])&(d[y,x]>0);y,x=y[keep],x[keep]
        if mask is None and sum(len(c['positions']) for c in chunks)+len(x)>1000000:
            raise ValueError('Increase Point Pixel Step to stay below one million points')
        z=d[y,x];p=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
        transform=ref@np.linalg.inv(e);p=p@transform[:3,:3].T+transform[:3,3]
        normal=depth_normals(d,good,k)[y,x]@transform[:3,:3].T
        if mask is not None:
            fx,fy,cx,cy=mask_intrinsics;zz=p[:,2]
            u=p[:,0]/np.maximum(zz,1e-12)*fx+cx;v=p[:,1]/np.maximum(zz,1e-12)*fy+cy
            inside=(zz>0)&(u>=0)&(v>=0)&(u<mask.shape[1])&(v<mask.shape[0])
            ids=np.flatnonzero(inside);inside[ids]&=mask[np.floor(v[ids]).astype(int),np.floor(u[ids]).astype(int)]
        else:inside=np.ones(len(p),bool)
        chunks.append(dict(positions=p[inside],normals=normal[inside],colors=image[y,x,:3][inside],
            radius=(z*step/min(k[0,0],k[1,1])*radius)[inside],views=np.full(int(inside.sum()),index,np.int32)))
    count=sum(len(c['positions']) for c in chunks)
    if not count:raise ValueError('No valid depth points; check the mask and point spacing')
    if count>1000000:raise ValueError('Increase Point Pixel Step to stay below one million points')
    return {key:np.concatenate([c[key] for c in chunks]).astype(np.int32 if key=='views' else np.float32) for key in chunks[0]}
