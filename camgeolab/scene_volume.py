"""Shared log-contracted distance field for all observing cameras."""
import time
import numpy as np
import torch,torch.nn.functional as F
from skimage.measure import marching_cubes
try:
    from .scene_ownership import depth_normals
    from .scene_volume_grid import volume_grid
except ImportError:
    from scene_ownership import depth_normals
    from scene_volume_grid import volume_grid

def point_cloud(depths,valid,ks,poses,stride=2):
    """Oriented observations in world units; normals face the observing camera."""
    points=[];normals=[];footprints=[]
    for d,v,k,e in zip(depths,valid,ks,poses):
        normal=depth_normals(d,v,k);yy,xx=np.mgrid[:d.shape[0]:stride,:d.shape[1]:stride]
        good=v[yy,xx]&(np.linalg.norm(normal[yy,xx],axis=-1)>.5)
        y,x=yy[good],xx[good];z=d[y,x];inv=np.linalg.inv(e)
        p=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
        points.append(p@inv[:3,:3].T+inv[:3,3]);normals.append(normal[y,x]@inv[:3,:3].T)
        footprints.append(z/min(k[0,0],k[1,1]))
    return np.concatenate(points),np.concatenate(normals),np.concatenate(footprints)


def contract_points(points,center,scale,inverse=False):
    """Isotropic log-radius warp; experimental adaptive reconstruction space."""
    p=np.asarray(points)-center;r=np.linalg.norm(p,axis=1)
    radius=scale*np.expm1(r/scale) if inverse else scale*np.log1p(r/scale)
    factor=np.divide(radius,r,out=np.ones_like(r),where=r>1e-12)
    return center+p*factor[:,None]


@torch.inference_mode()
def extract(depth,valid,ks,poses,resolution=320,band=.05,mode='mean',soft=False,completion=False,sigma=0.,surface_center=False,projective_support=False,support_margin=0,depth_nearest=False,free_space_reject=False,device=None,progress=None):
    torch.set_num_threads(4);start=time.monotonic();n,h,w=depth.shape
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    points,normals,footprint=point_cloud(depth,valid,ks,poses,stride=8)
    if len(points)<8:raise ValueError('Too few valid depth samples for volume fusion; use Depth Grid (Fast)')
    center=np.linalg.inv(poses)[:,:3,3].mean(0);scale=float(np.median(np.linalg.norm(points-center,axis=1)))
    if surface_center:
        center=np.median(points,axis=0);scale=float(np.median(np.linalg.norm(points-center,axis=1)))
    warped=contract_points(points,center,scale)
    lo,spacing,shape,grid_info=volume_grid(warped.min(0),warped.max(0),resolution)
    count=grid_info['voxel_count']
    if grid_info['resolution_limited'] and progress:
        progress('Volume resolution reduced to stay within the grid limit')
    field=np.ones(count,np.float32);support=np.zeros(count,bool)
    d=torch.as_tensor(depth,device=device);mask=torch.as_tensor(valid.astype(np.float32),device=device)
    k=torch.as_tensor(ks,device=device,dtype=torch.float32);e=torch.as_tensor(poses,device=device,dtype=torch.float32)
    origin=torch.tensor(lo,device=device,dtype=torch.float32);c=torch.tensor(center,device=device,dtype=torch.float32)
    for begin in range(0,count,400000):
        ids=torch.arange(begin,min(begin+400000,count),device=device);z=ids%int(shape[2]);y=(ids//int(shape[2]))%int(shape[1]);x=ids//int(shape[2]*shape[1])
        cp=torch.stack((x,y,z),-1).float()*spacing+origin
        p=cp-c;r=torch.linalg.vector_norm(p,dim=-1);radius=scale*torch.expm1(r/scale);world=c+p*(radius/r.clamp_min(1e-8))[:,None]
        values=[];weights=[];near=[]
        for j in range(n):
            p=world@e[j,:3,:3].T+e[j,:3,3];pz=p[:,2]
            u=p[:,0]/pz.clamp_min(1e-8)*k[j,0,0]+k[j,0,2];v=p[:,1]/pz.clamp_min(1e-8)*k[j,1,1]+k[j,1,2]
            grid=torch.stack((u/w*2-1,v/h*2-1),-1)[None,None]
            sampling='nearest' if depth_nearest else 'bilinear'
            obs=F.grid_sample(d[j:j+1,None],grid,align_corners=False,mode=sampling)[0,0,0]
            vm=F.grid_sample(mask[j:j+1,None],grid,align_corners=False,mode=sampling)[0,0,0]>.99
            signed=(obs-pz)/obs.clamp_min(1e-8)
            ok=vm&(pz>0)&(signed>=-2*band)
            ww=ok.float()
            if soft:ww*=torch.exp(-.5*(signed/band)**2)
            values.append(signed.clamp(-band,band)/band);weights.append(ww);near.append(ok&(abs(signed)<band*.75))
        values=torch.stack(values);weight=torch.stack(weights);close=torch.stack(near).any(0)
        if mode=='median':
            sorted_values=values.masked_fill(weight==0,3.).sort(0).values
            number=weight.sum(0).long();index=((number-1)//2).clamp_min(0)
            f=sorted_values.gather(0,index[None])[0]
        else:
            total=weight.sum(0)
            f=(values*weight).sum(0)/total.clamp_min(1e-8 if completion else 1)
            if completion:f=torch.where(total>.05,f,torch.ones_like(f))
        if completion:close=weight.sum(0)>.05
        field[begin:begin+len(ids)]=f.cpu().numpy();support[begin:begin+len(ids)]=close.cpu().numpy()
    volume=field.reshape(shape);valid_volume=support.reshape(shape)
    if sigma:
        from scipy.ndimage import gaussian_filter
        volume=gaussian_filter(volume,sigma=sigma)
    vertices,faces,_,_=marching_cubes(volume,level=0,spacing=(spacing,)*3,mask=valid_volume,allow_degenerate=False)
    vertices=vertices+lo;vertices=contract_points(vertices,center,scale,inverse=True)
    if completion:
        from scipy.spatial import cKDTree
        origins=np.linalg.inv(poses)[:,:3,3]
        source_depth=[]
        # point_cloud concatenates view blocks, so the source depth footprint
        # provides a scene-scale-invariant bound without a fixed world unit.
        source_depth=np.asarray(footprint)*float(np.median(ks[:,0,0]))
        centers=vertices[faces].mean(1)
        if projective_support:
            try:
                from .scene_correspondence import sample
            except ImportError:
                from scene_correspondence import sample
            supported=np.zeros(len(centers),bool)
            contradicted=np.zeros(len(centers),bool)
            for j in range(n):
                p=centers@poses[j,:3,:3].T+poses[j,:3,3];z=p[:,2]
                uv=p[:,:2]/np.maximum(z[:,None],1e-10)*np.array([ks[j,0,0],ks[j,1,1]])+ks[j,:2,2]
                if support_margin:
                    import cv2
                    kernel=np.ones((2*support_margin+1,)*2,np.uint8)
                    minimum=cv2.erode(np.where(valid[j],depth[j],np.inf).astype(np.float32),kernel)
                    maximum=cv2.dilate(np.where(valid[j],depth[j],-np.inf).astype(np.float32),kernel)
                    x=np.floor(uv[:,0]).astype(np.int64);y=np.floor(uv[:,1]).astype(np.int64)
                    inside=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h);ids=np.flatnonzero(inside)
                    a=minimum[y[ids],x[ids]];b=maximum[y[ids],x[ids]]
                    ok=(np.isfinite(a)&(abs(a-z[ids])<band*a*1.25))|(np.isfinite(b)&(abs(b-z[ids])<band*b*1.25))
                    supported[ids[ok]]=True
                else:
                    obs=sample(depth[j],uv);known=sample(valid[j],uv)>.99
                    supported|=known&(z>0)&(abs(obs-z)<band*obs*1.25)
                if free_space_reject:
                    import cv2
                    minimum=cv2.erode(np.where(valid[j],depth[j],np.inf).astype(np.float32),np.ones((3,3),np.uint8))
                    inner=cv2.erode(valid[j].astype(np.uint8),np.ones((3,3),np.uint8))
                    x=np.floor(uv[:,0]).astype(np.int64);y=np.floor(uv[:,1]).astype(np.int64)
                    ids=np.flatnonzero((z>0)&(x>=0)&(x<w)&(y>=0)&(y<h))
                    closest=minimum[y[ids],x[ids]];known=inner[y[ids],x[ids]]>0
                    conflict=known&np.isfinite(closest)&((closest-z[ids])>.25*closest)
                    contradicted[ids[conflict]]=True
            faces=faces[supported&~contradicted]
        else:
            tree=cKDTree(points);distance,near=tree.query(centers,workers=4)
            faces=faces[distance<band*source_depth[near]*1.25]
        used=np.unique(faces);remap=np.full(len(vertices),-1,np.int32);remap[used]=np.arange(len(used));vertices=vertices[used];faces=remap[faces]
    area=np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)
    faces=faces[area>1e-12*scale*scale]
    info=dict(seconds=time.monotonic()-start,resolution=resolution,grid_shape=shape.tolist(),band=band,mode=mode,soft=soft,completion=completion,sigma=sigma,surface_center=surface_center,projective_support=projective_support,support_margin=support_margin,depth_sampling='nearest' if depth_nearest else 'bilinear',free_space_reject=free_space_reject,center=center.tolist(),scale=scale,vertices=len(vertices),triangles=len(faces),peak_vram_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0)
    info.update(grid_info)
    return vertices,faces.astype(np.int32),info
