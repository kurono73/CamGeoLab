"""Hybrid depth-topology/world-space surface fusion; no Blender dependency."""
import numpy as np
try:
    from .scene_geometry import adaptive_mesh_arrays
    from .scene_limits import VertexBudgetError,bounded_image_size,MAX_VERTICES
    from .scene_ownership import depth_normals,owned_samples,covered_face_count
except ImportError:
    from scene_geometry import adaptive_mesh_arrays
    from scene_limits import VertexBudgetError,bounded_image_size,MAX_VERTICES
    from scene_ownership import depth_normals,owned_samples,covered_face_count


def coverage_pyramid(depth,valid):
    """Conservative coverage/depth ranges for entire projected face footprints."""
    low=np.where(valid,depth,np.inf);high=np.where(valid,depth,-np.inf);good=valid.copy()
    levels=[(low,high,good)]
    while max(good.shape)>1:
        ph,pw=good.shape[0]%2,good.shape[1]%2
        shape=((0,ph),(0,pw))
        low=np.pad(low,shape,constant_values=np.inf)
        high=np.pad(high,shape,constant_values=-np.inf)
        good=np.pad(good,shape,constant_values=False)
        hh,ww=good.shape
        low=low.reshape(hh//2,2,ww//2,2).min((1,3))
        high=high.reshape(hh//2,2,ww//2,2).max((1,3))
        good=good.reshape(hh//2,2,ww//2,2).all((1,3))
        levels.append((low,high,good))
    return levels


def surface_mesh(depths, valid, intrinsics, extrinsics, reference, step=8, scale=1., edge_limit=.15,
                 tolerance=.05, mask=None, mask_intrinsics=None):
    try:
        return _surface_mesh(depths,valid,intrinsics,extrinsics,reference,step,scale,edge_limit,tolerance,mask,mask_intrinsics)
    except VertexBudgetError:
        n,h,w=depths.shape
        if n*h*w<=MAX_VERTICES:raise
    # Retry outside the exception scope so the failed mesh/traceback is freed.
    nw,nh=bounded_image_size(w,h,n,MAX_VERTICES)
    ys=np.floor(np.arange(nh)*h/nh).astype(int);xs=np.floor(np.arange(nw)*w/nw).astype(int)
    resized=depths[:,ys[:,None],xs];good=valid[:,ys[:,None],xs]
    ks=np.asarray(intrinsics).copy();ks[:,0,:]*=nw/w;ks[:,1,:]*=nh/h
    output=_surface_mesh(resized,good,ks,extrinsics,reference,step,scale,edge_limit,tolerance,mask,mask_intrinsics)
    output[-1]['grid_sampling']=dict(requested_size=[w,h],effective_size=[nw,nh],limited=True)
    return output


def _surface_mesh(depths, valid, intrinsics, extrinsics, reference, step=8, scale=1., edge_limit=.15,
                  tolerance=.05, mask=None, mask_intrinsics=None):
    """Retain distinct layers; remove only faces covered by an earlier surface.

    Depth-image neighbors define topology. Correspondence/visibility in world
    space determines duplicate coverage, never a reference-camera z-buffer.
    UVs remain in the observing camera; face_view selects that camera's image.
    """
    n,h,w=depths.shape
    poses=np.asarray(extrinsics,float);ref=poses[reference];ref_inverse=np.linalg.inv(ref)
    vertices_all=[];uv_all=[];faces_all=[];face_views=[];previous=[];offset=0
    report={'source_faces':0,'duplicate_faces':0,'retained_faces':0,'views':[], 'ownership_samples_removed':0,'plane_matched_samples':0}
    normals=[depth_normals(depths[i],valid[i],intrinsics[i]) for i in range(n)]
    order=sorted(range(n),key=lambda i:(abs(i-reference),i))
    for i in order:
        selected=np.asarray(valid[i],bool).copy()
        if mask is not None:
            yy,xx=np.nonzero(selected);z=depths[i,yy,xx];k=intrinsics[i]
            p=np.stack(((xx+.5-k[0,2])/k[0,0]*z,(yy+.5-k[1,2])/k[1,1]*z,z),-1)
            transform=ref@np.linalg.inv(poses[i]);p=p@transform[:3,:3].T+transform[:3,3]
            fx,fy,cx,cy=mask_intrinsics
            u=p[:,0]/np.maximum(p[:,2],1e-10)*fx+cx;v=p[:,1]/np.maximum(p[:,2],1e-10)*fy+cy
            inside=np.isfinite(u)&np.isfinite(v)&(p[:,2]>0)&(u>=0)&(v>=0)&(u<mask.shape[1])&(v<mask.shape[0])
            keep=np.zeros(len(z),bool)
            keep[inside]=mask[np.floor(v[inside]).astype(int),np.floor(u[inside]).astype(int)]
            selected[yy[~keep],xx[~keep]]=False
        k=intrinsics[i]
        points,uv,faces=adaptive_mesh_arrays(depths[i],selected,[k[0,0],k[1,1],k[0,2],k[1,2]],step,edge_limit=edge_limit)
        if not faces:continue
        source_count=len(faces);report['source_faces']+=source_count
        if previous:
            trimmed,covered,stats=owned_samples(depths,valid,intrinsics,poses,normals,i,selected,previous,tolerance)
            report['duplicate_faces']+=covered_face_count(uv,faces,selected,covered)
            for key,value in stats.items():report[key]+=value
            points,uv,faces=adaptive_mesh_arrays(depths[i],trimmed,[k[0,0],k[1,1],k[0,2],k[1,2]],step,edge_limit=edge_limit)
            if not faces:
                report['views'].append({'view':i,'source_faces':source_count,'retained_faces':0});continue
        transform=ref@np.linalg.inv(poses[i])
        points=points@transform[:3,:3].T+transform[:3,3]
        lengths=np.array([len(f) for f in faces]);starts=np.r_[0,np.cumsum(lengths)[:-1]]
        loops=np.concatenate(faces)
        centers=np.add.reduceat(points[loops],starts,axis=0)/lengths[:,None]
        samples=np.concatenate((points,centers))
        duplicate=np.zeros(len(faces),bool)
        for j,coverage,pyramid in previous:
            transform=poses[j]@ref_inverse
            p=samples@transform[:3,:3].T+transform[:3,3]
            k=intrinsics[j];z=p[:,2]
            u=p[:,0]/np.maximum(z,1e-10)*k[0,0]+k[0,2]
            v=p[:,1]/np.maximum(z,1e-10)*k[1,1]+k[1,2]
            inside=np.isfinite(u)&np.isfinite(v)&(z>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
            match=np.zeros(len(samples),bool);ids=np.flatnonzero(inside)
            xx,yy=np.floor(u[ids]).astype(int),np.floor(v[ids]).astype(int)
            observed=depths[j,yy,xx]
            match[ids]=(coverage[yy,xx]>0)&valid[j,yy,xx]&np.isfinite(observed)&(np.abs(z[ids]-observed)<=tolerance*np.maximum(z[ids],observed))
            covered=np.logical_and.reduceat(match[:len(points)][loops],starts)&match[len(points):]
            # Corners and center alone miss narrow occluders/holes. Only remove
            # a face when a conservative box around its whole footprint is
            # covered by the same depth layer in the previous view.
            candidates=np.flatnonzero(covered)
            if len(candidates):
                minimum=np.stack((np.minimum.reduceat(u[:len(points)][loops],starts),np.minimum.reduceat(v[:len(points)][loops],starts)),-1)
                maximum=np.stack((np.maximum.reduceat(u[:len(points)][loops],starts),np.maximum.reduceat(v[:len(points)][loops],starts)),-1)
                lo=np.floor(minimum[candidates]).astype(int);hi=np.floor(maximum[candidates]).astype(int)
                levels=np.ceil(np.log2(np.maximum((hi-lo+1).max(1),1))).astype(int)
                zmin=np.minimum.reduceat(z[:len(points)][loops],starts)
                zmax=np.maximum.reduceat(z[:len(points)][loops],starts)
                safe=np.ones(len(candidates),bool)
                for level in np.unique(levels):
                    group=np.flatnonzero(levels==level);a=lo[group]//(2**level);b=hi[group]//(2**level)
                    lower,upper,complete=pyramid[min(int(level),len(pyramid)-1)]
                    for x,y in ((a[:,0],a[:,1]),(a[:,0],b[:,1]),(b[:,0],a[:,1]),(b[:,0],b[:,1])):
                        safe[group] &= complete[y,x]&(lower[y,x]>=zmin[candidates[group]]*(1-tolerance))&(upper[y,x]<=zmax[candidates[group]]*(1+tolerance))
                covered[candidates]&=safe
            duplicate |= covered
        kept=np.flatnonzero(~duplicate)
        report['views'].append({'view':i,'source_faces':source_count,'retained_faces':len(kept)})
        if not len(kept):continue
        kept_faces=[faces[f] for f in kept]
        # Coverage comes from retained polygons, not merely valid depth points.
        coverage=np.zeros((h,w),np.uint8)
        pixels=uv*[w,-h]+[0,h]-.5
        # Depth topology consists of axis-aligned rectangles with stitched edge
        # vertices, plus one-pixel boundary triangles. All later matches also
        # require valid depth, including the missing corner of such triangles.
        for face in kept_faces:
            xy=np.rint(pixels[face]).astype(int);x0,y0=xy.min(0);x1,y1=xy.max(0)
            coverage[y0:y1+1,x0:x1+1]=255
        previous.append((i,coverage,coverage_pyramid(depths[i],(coverage>0)&valid[i])))
        used=np.unique(np.concatenate(kept_faces));remap=np.full(len(points),-1,int);remap[used]=np.arange(len(used))+offset
        vertices_all.append(points[used]*scale);uv_all.append(uv[used])
        faces_all.extend(remap[f].tolist() for f in kept_faces);face_views.extend([i]*len(kept_faces))
        offset+=len(used)
        if offset>MAX_VERTICES:raise VertexBudgetError('Multi-view mesh exceeds one million vertices; reduce Fusion Long Edge or increase Mesh Pixel Step')
    report['retained_faces']=len(faces_all)
    return (np.concatenate(vertices_all) if vertices_all else np.empty((0,3)),
            np.concatenate(uv_all) if uv_all else np.empty((0,2)),faces_all,np.asarray(face_views,dtype='int32'),report)
