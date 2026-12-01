"""Per-observation ownership of already reconstructed surfaces; no Blender."""
import numpy as np


def depth_normals(depth,valid,k,radius=2):
    h,w=depth.shape;result=np.zeros((h,w,3),np.float32)
    r=radius
    if min(h,w)<=2*r:return result
    yy,xx=np.mgrid[:h,:w]
    xyz=np.stack(((xx+.5-k[0,2])/k[0,0]*depth,(yy+.5-k[1,2])/k[1,1]*depth,depth),-1)
    dx=xyz[r:-r,2*r:]-xyz[r:-r,:-2*r]
    dy=xyz[2*r:,r:-r]-xyz[:-2*r,r:-r]
    n=np.cross(dy,dx);length=np.linalg.norm(n,axis=-1)
    z=depth[r:-r,r:-r]
    good=valid[r:-r,r:-r]&(length>1e-12)
    for neighbor,ok in ((depth[r:-r,2*r:],valid[r:-r,2*r:]),(depth[r:-r,:-2*r],valid[r:-r,:-2*r]),
                        (depth[2*r:,r:-r],valid[2*r:,r:-r]),(depth[:-2*r,r:-r],valid[:-2*r,r:-r])):
        good &= ok&np.isfinite(neighbor)&(np.abs(neighbor-z)<=.15*np.maximum(z,1e-10))
    result[r:-r,r:-r]=np.where(good[...,None],n/np.maximum(length[...,None],1e-12),0)
    return result


def owned_samples(depths,valid,ks,poses,normals,i,selected,previous,tolerance):
    """Trim covered interiors, retaining one pixel of seam vertices for topology."""
    h,w=selected.shape;y,x=np.nonzero(selected);z=depths[i,y,x];k=ks[i]
    points=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
    inverse=np.linalg.inv(poses[i]);world=points@inverse[:3,:3].T+inverse[:3,3]
    duplicate=np.zeros(len(z),bool);plane_count=0
    for j,coverage,_pyramid in previous:
        remaining=np.flatnonzero(~duplicate)
        if not len(remaining):break
        p=world[remaining]@poses[j,:3,:3].T+poses[j,:3,3];zz=p[:,2];k=ks[j]
        u=p[:,0]/np.maximum(zz,1e-10)*k[0,0]+k[0,2];v=p[:,1]/np.maximum(zz,1e-10)*k[1,1]+k[1,2]
        inside=np.isfinite(u)&np.isfinite(v)&(zz>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
        q=np.flatnonzero(inside);px=np.floor(u[q]).astype(int);py=np.floor(v[q]).astype(int)
        observed=depths[j,py,px]
        available=(coverage[py,px]>0)&valid[j,py,px]&np.isfinite(observed)&(observed>0)
        other=normals[j][py,px]
        current=normals[i][y[remaining[q]],x[remaining[q]]]@(poses[j,:3,:3]@inverse[:3,:3]).T
        dot=np.sum(other*current,axis=-1)
        known=(np.linalg.norm(other,axis=-1)>.5)&(np.linalg.norm(current,axis=-1)>.5)
        band=tolerance*np.maximum(observed,zz[q])
        near=(np.abs(observed-zz[q])<=band)&(~known|(dot>.5))
        observed_point=np.stack(((px+.5-k[0,2])/k[0,0]*observed,(py+.5-k[1,2])/k[1,1]*observed,observed),-1)
        separation=np.abs(np.sum((p[q]-observed_point)*other,axis=-1))
        same_plane=known&(dot>.85)&(separation<=2*observed/min(k[0,0],k[1,1]))&(np.abs(observed-zz[q])<=3*band)
        matched=available&(near|same_plane)
        plane_count+=int((available&same_plane&~near).sum())
        duplicate[remaining[q[matched]]]=True
    covered=np.zeros((h,w),bool);covered[y[duplicate],x[duplicate]]=True
    owned=selected&~covered
    # Only a one-pixel seam remains eligible for shared boundary triangles.
    padded=np.pad(owned,1);rim=np.zeros_like(owned)
    for dy in range(3):
        for dx in range(3):rim |= padded[dy:dy+h,dx:dx+w]
    trimmed=selected&rim
    return trimmed,covered,{'ownership_samples_removed':int((selected&~trimmed).sum()),'plane_matched_samples':plane_count}


def covered_face_count(uv,faces,selected,covered):
    h,w=selected.shape
    xy=np.rint(uv*[w,-h]+[0,h]-.5).astype(int)
    lengths=[len(f) for f in faces];starts=np.r_[0,np.cumsum(lengths)[:-1]];loops=np.concatenate(faces)
    lo=np.minimum.reduceat(xy[loops],starts);hi=np.maximum.reduceat(xy[loops],starts)
    def sums(mask):
        s=np.pad(mask.astype('int32').cumsum(0).cumsum(1),((1,0),(1,0)))
        x0,y0=lo.T;x1,y1=(hi+1).T
        return s[y1,x1]-s[y0,x1]-s[y1,x0]+s[y0,x0]
    return int((sums(selected&covered)==sums(selected)).sum())
