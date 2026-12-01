"""Fixed-camera image anchors and robust local depth correction; no Blender imports."""
import time,itertools
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import lsmr

def sample(a,xy):
    # xy in canonical image coordinates; array samples at half integer centres.
    if not len(xy):return np.empty(0,np.float32)
    if len(xy)>16000:return np.concatenate([sample(a,xy[k:k+16000]) for k in range(0,len(xy),16000)])
    return cv2.remap(a.astype(np.float32),(xy[:,0]-.5).astype(np.float32).reshape(-1,1),
                     (xy[:,1]-.5).astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT).reshape(-1)


def triangulate(uv1,uv2,k1,k2,e1,e2):
    p1,p2=k1@e1[:3],k2@e2[:3]
    x=cv2.triangulatePoints(p1,p2,uv1.T,uv2.T).T
    world=x[:,:3]/np.where(abs(x[:,3:])>1e-12,x[:,3:],np.nan)
    a=world@e1[:3,:3].T+e1[:3,3];b=world@e2[:3,:3].T+e2[:3,3]
    qa=a@k1.T;qb=b@k2.T
    pa=qa[:,:2]/qa[:,2:];pb=qb[:,:2]/qb[:,2:]
    err=np.maximum(np.linalg.norm(pa-uv1,axis=1),np.linalg.norm(pb-uv2,axis=1))
    c1=np.linalg.inv(e1)[:3,3];c2=np.linalg.inv(e2)[:3,3]
    r1=world-c1;r2=world-c2
    cosine=np.sum(r1*r2,axis=1)/np.maximum(np.linalg.norm(r1,axis=1)*np.linalg.norm(r2,axis=1),1e-12)
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    return world,a[:,2],b[:,2],err,angle


def basis(depth,valid,gw):
    n,h,w=depth.shape;gh=round(gw*h/w);yy,xx=np.mgrid[:h,:w]
    gx=(xx+.5)/w*(gw-1);gy=(yy+.5)/h*(gh-1)
    x=np.floor(gx).astype(int);y=np.floor(gy).astype(int)
    ix=np.clip(np.rint(np.linspace(0,w-1,gw)).astype(int),0,w-1)
    iy=np.clip(np.rint(np.linspace(0,h-1,gh)).astype(int),0,h-1)
    nodes=depth[:,iy[:,None],ix[None,:]];node_valid=valid[:,iy[:,None],ix[None,:]]
    rows=[];cols=[];values=[]
    for i in range(n):
        weights=[];indices=[]
        for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
            cx=np.clip(x+dx,0,gw-1);cy=np.clip(y+dy,0,gh-1)
            ww=(1-abs(gx-(x+dx)))*(1-abs(gy-(y+dy)))
            ww*=node_valid[i,cy,cx]&valid[i]&(abs(nodes[i,cy,cx]-depth[i])<.15*depth[i])
            weights.append(ww);indices.append(i*gh*gw+cy*gw+cx)
        den=np.maximum(sum(weights),1e-10)
        for ww,idx in zip(weights,indices):
            good=ww>0;rows.append(i*h*w+np.flatnonzero(good));cols.append(idx[good]);values.append((ww/den)[good])
    B=sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n*h*w,n*gh*gw)).tocsr()
    edges=[]
    for i in range(n):
        for y in range(gh):
            for x in range(gw):
                for dy,dx in ((0,1),(1,0)):
                    if y+dy>=gh or x+dx>=gw:continue
                    a=nodes[i,y,x];b=nodes[i,y+dy,x+dx]
                    if node_valid[i,y,x] and node_valid[i,y+dy,x+dx] and abs(a-b)<.1*max(a,b):
                        edges.append((i*gh*gw+y*gw+x,i*gh*gw+(y+dy)*gw+x+dx))
    edges=np.asarray(edges);rr=np.repeat(np.arange(len(edges)),2)
    L=sparse.coo_matrix((np.tile([1.,-1.],len(edges)),(rr,edges.ravel())),shape=(len(edges),B.shape[1])).tocsr()
    return B,L


def point_basis(B,uv,views,shape):
    h,w=shape
    # Bilinear pixel interpolation of the edge-aware field basis.
    xy=uv-.5;ij=np.floor(xy).astype(int);blocks=[]
    result=sparse.csr_matrix((len(uv),B.shape[1]))
    for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
        x=np.clip(ij[:,0]+dx,0,w-1);y=np.clip(ij[:,1]+dy,0,h-1)
        weight=(1-abs(xy[:,0]-(ij[:,0]+dx)))*(1-abs(xy[:,1]-(ij[:,1]+dy)))
        result+=B[views*h*w+y*w+x].multiply(weight[:,None])
    return result.tocsr()


def optimize(depth,valid,ks,poses,matches,grid=24,prior=.03,smooth=.3,joint=True,iterations=5,conditioned=False,limit=.2):
    start=time.monotonic();n,h,w=depth.shape;B,L=basis(depth,valid,grid)
    i,j=matches['i'],matches['j'];u,v=matches['uv1'],matches['uv2']
    d1=np.zeros(len(i));d2=np.zeros(len(i))
    for a in range(n):d1[i==a]=sample(depth[a],u[i==a]);d2[j==a]=sample(depth[a],v[j==a])
    ba,bb=point_basis(B,u,i,(h,w)),point_basis(B,v,j,(h,w))
    inv=np.linalg.inv(poses)
    ray1=np.einsum('nij,nj->ni',np.linalg.inv(ks[i]),np.c_[u,np.ones(len(u))])
    ray2=np.einsum('nij,nj->ni',np.linalg.inv(ks[j]),np.c_[v,np.ones(len(v))])
    a=np.einsum('nij,nj->ni',inv[i,:3,:3],ray1)*d1[:,None]
    b=np.einsum('nij,nj->ni',inv[j,:3,:3],ray2)*d2[:,None]
    offset=inv[i,:3,3]-inv[j,:3,3]
    scale=np.sqrt(d1*d2)
    if conditioned:scale*=np.maximum(np.sin(np.radians(matches['angle'])),.03)
    # Relative depth field d' = d*(1+c); physical point equality is linear.
    if joint:
        A=sparse.vstack([ba.multiply((a[:,k]/scale)[:,None])-bb.multiply((b[:,k]/scale)[:,None]) for k in range(3)]).tocsr()
        target=np.concatenate([-(a[:,k]-b[:,k]+offset[:,k])/scale for k in range(3)])
    else:
        A=sparse.vstack([ba,bb]).tocsr();target=np.r_[matches['z1']/d1-1,matches['z2']/d2-1]
    # Balance image-cell sampling density: repeated SIFT features in one textured
    # region must not dominate low-texture regions with fewer correspondences.
    cells=np.c_[i,np.floor(u[:,0]/32),np.floor(u[:,1]/32)]
    _,indices,count=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    angle=np.sin(np.radians(matches['angle']))
    base=np.clip(angle/.1,.05,1)/np.sqrt(count[indices])
    if joint:base=np.tile(base,3)
    else:base=np.tile(base,2)
    regular=sparse.vstack([sparse.eye(B.shape[1],format='csr')*np.sqrt(prior),L*np.sqrt(smooth)]).tocsr()
    coef=np.zeros(B.shape[1]);hist=[]
    for iteration in range(iterations):
        residual=A@coef-target
        if joint:
            err=np.linalg.norm(residual.reshape(3,-1),axis=0)
            robust=np.tile(np.minimum(1,.015/np.maximum(err,1e-8)),3)
        else:robust=np.minimum(1,.03/np.maximum(abs(residual),1e-8))
        ww=np.sqrt(base*robust)
        system=sparse.vstack([A.multiply(ww[:,None]),regular]).tocsr()
        rhs=np.r_[target*ww,np.zeros(regular.shape[0])]
        solution=lsmr(system,rhs,atol=1e-6,btol=1e-6,maxiter=160)
        coef=np.clip(solution[0],-limit,limit)
        hist.append(dict(iteration=iteration,lsmr_iterations=solution[2],median_residual=float(np.median(abs(A@coef-target)))))
    correction=(B@coef).reshape(depth.shape)
    refined=np.where(valid,depth*(1+correction),depth).astype(np.float32)
    delta=abs(correction[valid])
    return refined,dict(seconds=time.monotonic()-start,grid=grid,prior=prior,smooth=smooth,joint=joint,conditioned=conditioned,
                        mean_change=float(delta.mean()),p95_change=float(np.percentile(delta,95)),max_change=float(delta.max()),iterations=hist)



def image_correspondences(images,depth,valid,ks,poses):
    start=time.monotonic()
    cv2.setNumThreads(4);cv2.setRNGSeed(1234)
    start=time.monotonic();sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.015)
    features=[sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None) for im in images];matcher=cv2.BFMatcher()
    rows={k:[] for k in ('i','j','uv1','uv2','world','z1','z2','error','angle')};reports=[]
    for i,j in itertools.combinations(range(len(images)),2):
        ka,da=features[i];kb,db=features[j]
        if da is None or db is None or len(da)<2 or len(db)<2:continue
        ab=matcher.knnMatch(da,db,k=2);ba=matcher.knnMatch(db,da,k=2)
        reverse={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.65*n.distance}
        matched=[m for m,n in ab if m.distance<.65*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
        if not matched:continue
        u=np.float64([ka[m.queryIdx].pt for m in matched])+.5;v=np.float64([kb[m.trainIdx].pt for m in matched])+.5
        world,z1,z2,error,angle=triangulate(u,v,ks[i],ks[j],poses[i],poses[j])
        good=np.isfinite(world).all(1)&(z1>0)&(z2>0)&(angle>1)&(angle<80)&(error<.5)
        good&=(sample(valid[i],u)>.99)&(sample(valid[j],v)>.99)
        r1=sample(depth[i],u)/np.maximum(z1,1e-10);r2=sample(depth[j],v)/np.maximum(z2,1e-10)
        good&=(r1>.4)&(r1<2.5)&(r2>.4)&(r2<2.5)
        count=int(good.sum());reports.append(dict(i=i,j=j,accepted=count))
        for k,val in [('i',np.full(count,i)),('j',np.full(count,j)),('uv1',u[good]),('uv2',v[good]),('world',world[good]),('z1',z1[good]),('z2',z2[good]),('error',error[good]),('angle',angle[good])]:rows[k].append(val)
    result={k:np.concatenate(v) for k,v in rows.items()} if sum(len(v) for v in rows['i'])>0 else None
    return result,dict(seconds=time.monotonic()-start,pairs=reports,points=0 if result is None else len(result['i']))
