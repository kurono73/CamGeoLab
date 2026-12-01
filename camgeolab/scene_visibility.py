"""All-camera first-hit visibility; no dependency on Blender or Clip tracks."""
import time
import numpy as np
import open3d as o3d

def camera_rays(k,e,shape,size):
    h,w=shape;ow,oh=size
    yy,xx=np.meshgrid((np.arange(oh)+.5)*h/oh,(np.arange(ow)+.5)*w/ow,indexing='ij')
    inv=np.linalg.inv(e);rays=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(xx)),-1)@inv[:3,:3].T
    return np.concatenate((np.broadcast_to(inv[:3,3],rays.shape),rays),-1).astype(np.float32)

def prune_fused(v,t,ks,poses,shape,scale=2,probe_faces=True,protect_ring=False,include_native=False,return_mask=False):
    start=time.monotonic();h,w=shape
    caster=o3d.t.geometry.RaycastingScene()
    caster.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v.astype(np.float32)),o3d.core.Tensor(t.astype(np.int64))))
    visible=np.zeros(len(t),bool)
    for k,e in zip(ks,poses):
        for factor in sorted({1,scale} if include_native else {scale}):
            rays=camera_rays(k,e,shape,(w*factor,h*factor))
            for row in range(0,len(rays),64):
                ids=caster.cast_rays(o3d.core.Tensor(rays[row:row+64]))['primitive_ids'].numpy().ravel()
                visible[np.unique(ids[ids<len(t)])]=True
    pixel_visible=int(visible.sum())
    if probe_faces:
        centers=v[t].mean(1)
        # Pixel rays may never sample a narrow, subpixel triangle. Probe its
        # interior explicitly, while still requiring a FIRST hit from a camera.
        for k,e in zip(ks,poses):
            inverse=np.linalg.inv(e);origin=inverse[:3,3]
            for bary in ((1/3,1/3,1/3),(.6,.2,.2),(.2,.6,.2),(.2,.2,.6)):
                ids=np.flatnonzero(~visible)
                target=centers[ids] if bary[0]==1/3 else (v[t[ids]]*np.array(bary)[None,:,None]).sum(1)
                p=target@e[:3,:3].T+e[:3,3];z=p[:,2]
                uv=p[:,:2]/np.maximum(z[:,None],1e-10)*np.array([k[0,0],k[1,1]])+k[:2,2]
                inside=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
                ids=ids[inside];target=target[inside]
                direction=target-origin
                direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
                rays=np.c_[np.broadcast_to(origin,direction.shape),direction].astype(np.float32)
                for begin in range(0,len(ids),100000):
                    hit=caster.cast_rays(o3d.core.Tensor(rays[begin:begin+100000]))['primitive_ids'].numpy()
                    face=ids[begin:begin+100000]
                    visible[face[hit==face]]=True
    probed_visible=int(visible.sum())
    if protect_ring:
        touched=np.zeros(len(v),bool);touched[np.unique(t[visible])]=True
        visible|=touched[t].any(1)
    info=dict(seconds=time.monotonic()-start,input_triangles=len(t),
        removed=int((~visible).sum()),pixel_visible=pixel_visible,probed_visible=probed_visible,
        render_scale=scale,face_probes=probe_faces,protected_ring=protect_ring,
        camera_count=len(ks),positions_unchanged=True,include_native_pixel_centers=include_native)
    if return_mask:return visible,info
    retained=t[visible];used=np.unique(retained)
    remap=np.full(len(v),-1,np.int32);remap[used]=np.arange(len(used))
    return v[used],remap[retained],info
