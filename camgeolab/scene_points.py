"""Depth observations as coloured oriented points; no Blender dependency."""
import numpy as np
try:
    from .scene_ownership import depth_normals
    from .scene_limits import sample_allocations,MAX_POINTS
except ImportError:
    from scene_ownership import depth_normals
    from scene_limits import sample_allocations,MAX_POINTS


def srgb_to_linear(rgb):
    rgb=np.asarray(rgb,np.float32)
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def point_arrays(depths,valid,ks,poses,images,reference=0,step=4,radius=.5,mask=None,mask_intrinsics=None,report=None,max_points=MAX_POINTS):
    """Return reference-CV positions; images contain top-down linear RGB."""
    chunks=[];ref=poses[reference]
    def samples(index):
        d,good,k,e=depths[index],valid[index],ks[index],poses[index]
        y,x=np.mgrid[:d.shape[0]:step,:d.shape[1]:step]
        keep=good[y,x]&np.isfinite(d[y,x])&(d[y,x]>0);y,x=y[keep],x[keep]
        z=d[y,x];p=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
        transform=ref@np.linalg.inv(e);p=p@transform[:3,:3].T+transform[:3,3]
        if mask is not None:
            fx,fy,cx,cy=mask_intrinsics;zz=p[:,2]
            u=p[:,0]/np.maximum(zz,1e-12)*fx+cx;v=p[:,1]/np.maximum(zz,1e-12)*fy+cy
            inside=(zz>0)&(u>=0)&(v>=0)&(u<mask.shape[1])&(v<mask.shape[0])
            ids=np.flatnonzero(inside);inside[ids]&=mask[np.floor(v[ids]).astype(int),np.floor(u[ids]).astype(int)]
        else:inside=np.ones(len(p),bool)
        return y[inside],x[inside],p[inside]
    allocations=None
    potential=sum(len(range(0,d.shape[0],step))*len(range(0,d.shape[1],step)) for d in depths)
    if potential>max_points:
        counts=[len(samples(i)[0]) for i in range(len(depths))]
        allocations=sample_allocations(counts,max_points)
    requested=0
    for index,(d,good,k,e,image) in enumerate(zip(depths,valid,ks,poses,images)):
        y,x,p=samples(index);original=len(y);requested+=original
        if allocations is not None and allocations[index]<original:
            chosen=np.linspace(0,original-1,int(allocations[index])).astype(np.int64)
            y,x,p=y[chosen],x[chosen],p[chosen]
        transform=ref@np.linalg.inv(e)
        normal=depth_normals(d,good,k)[y,x]@transform[:3,:3].T
        density=np.sqrt(original/max(len(y),1))
        chunks.append(dict(positions=p,normals=normal,colors=image[y,x,:3],
            radius=d[y,x]*step/min(k[0,0],k[1,1])*radius*density,views=np.full(len(y),index,np.int32)))
    count=sum(len(c['positions']) for c in chunks)
    if not count:raise ValueError('No valid depth points; check the mask and point spacing')
    if report is not None:report.update(requested_points=requested,points=count,point_limit=max_points,limited=requested>count)
    return {key:np.concatenate([c[key] for c in chunks]).astype(np.int32 if key=='views' else np.float32) for key in chunks[0]}
