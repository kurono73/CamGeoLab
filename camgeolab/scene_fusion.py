"""Reference-view fusion from known cameras. No bpy or neural inference."""
import numpy as np


def fuse(depths, valid, intrinsics, extrinsics, images, target=0, tolerance=.05, min_views=2,
         reject=True, motion=True, motion_pixels=3., progress=None, expand=False, keep_borders=True, trusted=None, surface_valid=None):
    import cv2
    n,h,w=depths.shape
    if n<3 or n>15 or n*h*w>16000000:
        raise ValueError('Fusion requires 3 to 15 views and at most sixteen million depth samples')
    valid=valid & np.isfinite(depths) & (depths>0)
    trusted=np.ones_like(valid) if trusted is None else np.asarray(trusted,bool)
    poses=np.asarray(extrinsics,float)
    cameras=np.linalg.inv(poses)
    # Preserve the reference camera orientation but expand its raster to observed rays.
    # Intrinsics shift with the canvas origin; changing image size alone would crop
    # the geometry or move it in world space.
    output_k=np.array(intrinsics[target],float,copy=True)
    left,top,right,bottom=0,0,w,h
    if expand:
        for i in range(n):
            y,x=np.nonzero(valid[i]);z=depths[i,y,x].astype(float);k=intrinsics[i]
            p=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
            world=p@cameras[i,:3,:3].T+cameras[i,:3,3]
            p=world@poses[target,:3,:3].T+poses[target,:3,3]
            p=p[np.isfinite(p).all(1)&(p[:,2]>1e-6)]
            if not len(p):continue
            uv=p[:,:2]/p[:,2,None]*[output_k[0,0],output_k[1,1]]+[output_k[0,2],output_k[1,2]]
            left=min(left,int(np.floor(uv[:,0].min()-.5)))
            top=min(top,int(np.floor(uv[:,1].min()-.5)))
            right=max(right,int(np.ceil(uv[:,0].max()+.5)))
            bottom=max(bottom,int(np.ceil(uv[:,1].max()+.5)))
        if right-left>16*w or bottom-top>16*h:
            if surface_valid is None:raise ValueError('Fusion coverage is too wide; select a narrower frame range')
            # This raster is diagnostic only for 3D surface mode. A very wide
            # camera sweep must not prevent retaining the world-space surfaces.
            left,top,right,bottom=0,0,w,h
    ratio_out=min(1.,2048/max(right-left,bottom-top))
    out_w,out_h=max(1,int(np.ceil((right-left)*ratio_out))),max(1,int(np.ceil((bottom-top)*ratio_out)))
    output_k[0,2]-=left;output_k[1,2]-=top
    output_k[:2,:]*=ratio_out
    layers=np.full((n,out_h,out_w),np.nan,dtype='float32')
    colors=np.zeros((n,out_h,out_w,3),dtype='uint8')
    flows={}
    ratio=min(1,384/max(h,w))
    fw,fh=max(8,round(w*ratio)),max(8,round(h*ratio))
    gray=[cv2.cvtColor(cv2.resize(im,(fw,fh)),cv2.COLOR_RGB2GRAY) for im in images]
    texture=[cv2.Laplacian(im,cv2.CV_32F) for im in gray]

    def flow(a,b):
        if (a,b) not in flows:
            estimator=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            flows[a,b]=estimator.calc(gray[a],gray[b],None)
        return flows[a,b]

    report={'input_samples':int(valid.sum()),'accepted_samples':0,'rejected_samples':0,'motion_disagreements':0,'views':n,
            'output_intrinsics':output_k.tolist(),'canvas_bounds':[left,top,right,bottom],
            'output_size':[out_w,out_h],'single_view_border_samples':0,'unverified_samples':0,'recovered_low_confidence_samples':0}
    yy,xx=np.mgrid[:out_h,:out_w]
    for i in range(n):
        if progress:progress(i/n)
        y,x=np.nonzero(valid[i])
        z=depths[i,y,x].astype(float)
        k=intrinsics[i]
        points=np.stack(((x+.5-k[0,2])/k[0,0]*z,(y+.5-k[1,2])/k[1,1]*z,z),-1)
        world=points@cameras[i,:3,:3].T+cameras[i,:3,3]
        supports=np.ones(len(z),dtype='int16')
        conflicts=np.zeros(len(z),dtype='int16')
        for j in range(n):
            if i==j:continue
            p=world@poses[j,:3,:3].T+poses[j,:3,3]
            zj=p[:,2]
            k=intrinsics[j]
            u=p[:,0]/np.maximum(zj,1e-10)*k[0,0]+k[0,2]
            v=p[:,1]/np.maximum(zj,1e-10)*k[1,1]+k[1,2]
            inside=np.isfinite(u)&np.isfinite(v)&(zj>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
            ids=np.flatnonzero(inside)
            px,py=np.floor(u[ids]).astype(int),np.floor(v[ids]).astype(int)
            good=valid[j,py,px]
            ids,px,py=ids[good],px[good],py[good]
            observed=depths[j,py,px]
            band=tolerance*np.maximum(observed,zj[ids])
            agree=np.abs(observed-zj[ids])<=band
            # Closer measurements occlude this sample: unknown, not a motion vote.
            free_space=observed-zj[ids]>band
            bad_motion=np.zeros(len(ids),bool)
            if motion and reject and len(ids):
                f=flow(i,j);b=flow(j,i)
                sx=np.clip(((x[ids]+.5)*fw/w).astype(int),0,fw-1)
                sy=np.clip(((y[ids]+.5)*fh/h).astype(int),0,fh-1)
                measured=f[sy,sx]
                bx=np.rint(sx+measured[:,0]).astype(int)
                by=np.rint(sy+measured[:,1]).astype(int)
                ok=(bx>=0)&(bx<fw)&(by>=0)&(by<fh)
                bx,by=np.clip(bx,0,fw-1),np.clip(by,0,fh-1)
                fb=np.linalg.norm(measured+b[by,bx],axis=1)
                photo=np.abs(gray[i][sy,sx].astype(float)-gray[j][by,bx].astype(float))
                reliable=ok&(fb<1.5)&(photo<30)&(np.abs(texture[i][sy,sx])>5)
                expected=np.stack(((u[ids]-x[ids]-.5)*fw/w,(v[ids]-y[ids]-.5)*fh/h),-1)
                error=np.linalg.norm((measured-expected)*[w/fw,h/fh],axis=1)
                bad_motion=reliable&(error>motion_pixels)&agree
                report['motion_disagreements']+=int(bad_motion.sum())
            supports[ids]+=agree&~bad_motion
            conflicts[ids]+=free_space|bad_motion
        reference=world@poses[target,:3,:3].T+poses[target,:3,3]
        rk=intrinsics[target]
        ru=reference[:,0]/np.maximum(reference[:,2],1e-10)*rk[0,0]+rk[0,2]
        rv=reference[:,1]/np.maximum(reference[:,2],1e-10)*rk[1,1]+rk[1,2]
        outside=(ru<0)|(ru>=w)|(rv<0)|(rv>=h)
        border=expand and keep_borders
        # Occlusion is unknown, not evidence that an observed surface is absent.
        # Keep trusted lone observations when all other views are occluded or
        # unavailable. Conflicts and explicit masks still reject moving objects.
        unshared=(supports==1)&(conflicts==0)&trusted[i,y,x] if border else np.zeros(len(z),bool)
        accepted=((supports>=min_views)&(conflicts<supports))|unshared if reject else np.ones(len(z),bool)
        if reject:accepted &= trusted[i,y,x]|(supports>=min_views)
        if surface_valid is not None:surface_valid[i,y[accepted],x[accepted]]=True
        report['single_view_border_samples']+=int((unshared&outside).sum())
        report['unverified_samples']+=int(unshared.sum())
        report['recovered_low_confidence_samples']+=int((accepted&~trusted[i,y,x]).sum())
        report['accepted_samples']+=int(accepted.sum())
        report['rejected_samples']+=int((~accepted).sum())
        p=world[accepted]@poses[target,:3,:3].T+poses[target,:3,3]
        k=output_k
        u=p[:,0]/np.maximum(p[:,2],1e-10)*k[0,0]+k[0,2]
        v=p[:,1]/np.maximum(p[:,2],1e-10)*k[1,1]+k[1,2]
        inside=np.isfinite(u)&np.isfinite(v)&(p[:,2]>0)&(u>=0)&(u<out_w)&(v>=0)&(v<out_h)
        px,py=np.floor(u[inside]).astype(int),np.floor(v[inside]).astype(int)
        zz=p[inside,2]
        source_colors=images[i][y[accepted],x[accepted]][inside]
        ids=py*out_w+px
        if expand and len(zz):
            # Rasterize each observed pixel's local surface footprint, rather
            # than one point. This fills magnification cracks without bridging
            # missing source pixels or unrelated depth boundaries.
            transform=poses[target]@cameras[i]
            source_z=z[accepted][inside]
            dx=source_z[:,None]/intrinsics[i][0,0]*transform[:3,0]
            dy=source_z[:,None]/intrinsics[i][1,1]*transform[:3,1]
            source_x,source_y=x[accepted][inside],y[accepted][inside]
            ray=points[accepted][inside]/source_z[:,None]
            ray=ray@transform[:3,:3].T
            # Follow smooth depth slopes. A fronto-parallel footprint leaves
            # cracks on oblique ground even though every source pixel exists.
            for axis,delta in ((0,dx),(1,dy)):
                gradients=[];available=[]
                for direction in (-1,1):
                    nx=source_x+direction*(axis==0);ny=source_y+direction*(axis==1)
                    ok=(nx>=0)&(nx<w)&(ny>=0)&(ny<h)
                    nx,ny=np.clip(nx,0,w-1),np.clip(ny,0,h-1)
                    neighbor=depths[i,ny,nx]
                    ok &= valid[i,ny,nx]&np.isfinite(neighbor)&(np.abs(neighbor-source_z)<=.15*source_z)
                    gradients.append(np.where(ok,(neighbor-source_z)*direction,0));available.append(ok)
                gradient=(gradients[0]+gradients[1])/np.maximum(available[0].astype(int)+available[1],1)
                delta+=ray*gradient[:,None]
            center=p[inside]
            jx=(dx[:,:2]*zz[:,None]-center[:,:2]*dx[:,2,None])/zz[:,None]**2*[k[0,0],k[1,1]]
            jy=(dy[:,:2]*zz[:,None]-center[:,:2]*dy[:,2,None])/zz[:,None]**2*[k[0,0],k[1,1]]
            det=jx[:,0]*jy[:,1]-jx[:,1]*jy[:,0]
            half=(np.abs(jx)+np.abs(jy))*.5
            safe=np.isfinite(half).all(1)&(half.max(1)<16)&(np.abs(det)>1e-8)
            points=np.flatnonzero(safe)
            starts=np.floor(np.stack((u[inside],v[inside]),-1)[safe]-half[safe]).astype(int)
            ends=np.ceil(np.stack((u[inside],v[inside]),-1)[safe]+half[safe]).astype(int)
            all_ids=[ids];all_z=[zz];all_owners=[np.arange(len(zz))]
            if len(points):
                su,sv=u[inside][safe],v[inside][safe]
                sjx,sjy,sdet=jx[safe],jy[safe],det[safe]
                # A few large grazing-angle footprints must not make every
                # ordinary pixel scan a 32x32 box. Bin by footprint dimensions.
                bins=np.ceil(np.log2(np.maximum(ends-starts+1,1))).astype(int)
                codes=bins[:,0]*8+bins[:,1]
                for code in np.unique(codes):
                    group=np.flatnonzero(codes==code)
                    span=(ends[group]-starts[group]).max(0)
                    for oy in range(span[1]+1):
                        for ox in range(span[0]+1):
                            tx=starts[group,0]+ox;ty=starts[group,1]+oy
                            du=tx+.5-su[group];dv=ty+.5-sv[group]
                            sx=(du*sjy[group,1]-dv*sjy[group,0])/sdet[group]
                            sy=(dv*sjx[group,0]-du*sjx[group,1])/sdet[group]
                            covered=(np.abs(sx)<=.50001)&(np.abs(sy)<=.50001)&(tx>=0)&(tx<out_w)&(ty>=0)&(ty<out_h)
                            if not covered.any():continue
                            owners=points[group[covered]]
                            surface_z=zz[owners]+dx[owners,2]*sx[covered]+dy[owners,2]*sy[covered]
                            all_ids.append(ty[covered]*out_w+tx[covered]);all_z.append(surface_z);all_owners.append(owners)
            ids=np.concatenate(all_ids);zz=np.concatenate(all_z);owners=np.concatenate(all_owners)
        else:owners=np.arange(len(zz))
        order=np.lexsort((zz,ids))
        _,first=np.unique(ids[order],return_index=True)
        chosen=order[first]
        dst=ids[chosen]
        layers[i].ravel()[dst]=zz[chosen]
        colors[i].reshape(-1,3)[dst]=source_colors[owners[chosen]]
    count=np.isfinite(layers).sum(0)
    # Avoid nanmedian warnings for genuinely unobserved background.
    ordered=np.sort(np.where(np.isfinite(layers),layers,np.inf),axis=0)
    median=ordered[np.maximum(count-1,0)//2,yy,xx]
    known=count>0
    agreement=np.isfinite(layers)&(np.abs(layers-median)<=tolerance*np.maximum(layers,median))
    distance=np.where(agreement,np.abs(layers-median),np.inf)
    source=np.argmin(distance,axis=0)
    output=np.where(known,median,0).astype('float32')
    rgb=colors[source,yy,xx]
    reference_layer=np.isfinite(layers[target])
    report.update(output_pixels=int(known.sum()),filled_pixels=int((known&~reference_layer).sum()),
                  reference_pixels=int(reference_layer.sum()))
    return output,known,rgb,np.where(known,source,-1).astype('int16'),report
