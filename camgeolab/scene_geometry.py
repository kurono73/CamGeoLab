"""Numerical scene construction; independent of Blender and neural models."""
import numpy as np
try:from .scene_limits import VertexBudgetError
except ImportError:from scene_limits import VertexBudgetError
try:
    from .geometry import forward, inverse
except ImportError:
    from geometry import forward, inverse


def raw_pixels(pixels, lens):
    if lens.get('backend')=='BLENDER_NATIVE':
        try:from .scene_native_lens import raw_pixels as native_pixels
        except ImportError:from scene_native_lens import raw_pixels as native_pixels
        return native_pixels(pixels,lens)
    pixels = np.asarray(pixels, dtype=float)
    c, f = np.array(lens['c']), np.array(lens['f'])
    model, k = lens['model'], lens['k']
    if model == 'nuke':
        if any(abs(v) > 1e-10 for v in k[2:]):
            raise ValueError('Scene / Mesh does not support Nuke anamorphic coefficients')
        return inverse((pixels-c)/lens['half'], 'division', k[:2])*lens['half']+c
    return forward((pixels-c)/f, model, k)*f+c


def limited_mesh_arrays(depth,valid,intrinsics,step=8,scale=1.,edge_limit=.15,adaptive=False):
    try:from .scene_limits import bounded_image_size,MAX_VERTICES
    except ImportError:from scene_limits import bounded_image_size,MAX_VERTICES
    build=adaptive_mesh_arrays if adaptive else mesh_arrays
    try:
        arrays=build(depth,valid,intrinsics,step,scale,edge_limit)
        if len(arrays[0])>MAX_VERTICES:raise VertexBudgetError('Mesh vertex limit exceeded')
        return (*arrays,None)
    except VertexBudgetError:
        h,w=depth.shape
        if h*w<=MAX_VERTICES:raise
    arrays=None
    nw,nh=bounded_image_size(w,h,1,MAX_VERTICES)
    ys=np.floor(np.arange(nh)*h/nh).astype(int);xs=np.floor(np.arange(nw)*w/nw).astype(int)
    k=np.asarray(intrinsics)*[nw/w,nh/h,nw/w,nh/h]
    arrays=build(depth[ys[:,None],xs],valid[ys[:,None],xs],k,step,scale,edge_limit)
    report=dict(method='GRID',retained_faces=len(arrays[2]),duplicate_faces=0,
                grid_sampling=dict(requested_size=[w,h],effective_size=[nw,nh],limited=True))
    return (*arrays,report)


def mesh_arrays(depth, valid, intrinsics, step=8, scale=1., edge_limit=.15):
    """Z depth -> CV camera coordinates, pixel-center UVs and discontinuity-safe quads."""
    depth = np.asarray(depth)
    h, w = depth.shape
    xs = np.unique(np.r_[np.arange(0, w, step), w-1])
    ys = np.unique(np.r_[np.arange(0, h, step), h-1])
    xx, yy = np.meshgrid(xs, ys)
    z = depth[yy, xx]*scale
    good = np.asarray(valid, bool)[yy, xx] & np.isfinite(z) & (z > 0)
    fx, fy, cx, cy = intrinsics
    xyz = np.stack(((xx+.5-cx)/fx*z, (yy+.5-cy)/fy*z, z), -1)
    uv = np.stack(((xx+.5)/w, 1-(yy+.5)/h), -1)
    index = np.full(good.shape, -1, dtype=int)
    index[good] = np.arange(np.count_nonzero(good))
    corners = np.stack((index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), -1)
    finite_z = np.where(np.isfinite(z), z, 0)
    depths = np.stack((finite_z[:-1, :-1], finite_z[1:, :-1], finite_z[1:, 1:], finite_z[:-1, 1:]), -1)
    keep = (corners >= 0).all(-1)
    if edge_limit > 0:
        keep &= depths.max(-1)-depths.min(-1) <= edge_limit*np.maximum(depths.min(-1), 1e-8)
    faces = corners[keep]
    used = np.unique(faces)
    remap = np.full(np.count_nonzero(good), -1, dtype=int)
    remap[used] = np.arange(len(used))
    return xyz[good][used], uv[good][used], remap[faces]


def adaptive_mesh_arrays(depth, valid, intrinsics, step=8, scale=1., edge_limit=.15):
    """Refine mask/depth boundaries to pixels and stitch coarse neighbors."""
    from bisect import bisect_left,bisect_right
    from collections import defaultdict
    depth=np.asarray(depth)
    h,w=depth.shape
    valid=np.asarray(valid,bool)&np.isfinite(depth)&(depth>0)
    integral=np.pad(valid.astype('int32').cumsum(0,dtype='int32').cumsum(1,dtype='int32'),((1,0),(1,0)))
    xs=np.unique(np.r_[np.arange(0,w,step),w-1]);ys=np.unique(np.r_[np.arange(0,h,step),h-1])
    pending=[(int(x0),int(y0),int(x1),int(y1)) for y0,y1 in zip(ys[:-1],ys[1:]) for x0,x1 in zip(xs[:-1],xs[1:])]
    leaves=[];coordinates=set()
    while pending:
        x0,y0,x1,y1=pending.pop()
        count=integral[y1+1,x1+1]-integral[y0,x1+1]-integral[y1+1,x0]+integral[y0,x0]
        if count==0:continue
        corners=((x0,y0),(x0,y1),(x1,y1),(x1,y0))
        full=count==(x1-x0+1)*(y1-y0+1)
        if full:
            tile=depth[y0:y1+1,x0:x1+1]
            continuous=edge_limit<=0 or tile.max()-tile.min()<=edge_limit*tile.min()
            if continuous:
                leaves.append(corners);coordinates.update(corners)
                if len(coordinates)>1000000:raise VertexBudgetError('Increase Mesh Pixel Step to stay below one million vertices')
                continue
        if x1-x0==1 and y1-y0==1:
            triangle=tuple((x,y) for x,y in corners if valid[y,x])
            if len(triangle)==3:
                z=np.array([depth[y,x] for x,y in triangle])
                if edge_limit<=0 or z.max()-z.min()<=edge_limit*z.min():
                    leaves.append(triangle);coordinates.update(triangle)
                    if len(coordinates)>1000000:raise VertexBudgetError('Increase Mesh Pixel Step to stay below one million vertices')
            continue
        xx=[x0,x1] if x1-x0==1 else [x0,(x0+x1)//2,x1]
        yy=[y0,y1] if y1-y0==1 else [y0,(y0+y1)//2,y1]
        pending.extend((a,c,b,d) for a,b in zip(xx[:-1],xx[1:]) for c,d in zip(yy[:-1],yy[1:]))
    if len(coordinates)>1000000:raise VertexBudgetError('Increase Mesh Pixel Step to stay below one million vertices')
    coordinates=sorted(coordinates,key=lambda p:(p[1],p[0]))
    index={p:i for i,p in enumerate(coordinates)}
    horizontal,vertical=defaultdict(list),defaultdict(list)
    for x,y in coordinates:horizontal[y].append(x);vertical[x].append(y)
    for row in horizontal.values():row.sort()
    for column in vertical.values():column.sort()
    faces=[]
    for leaf in leaves:
        if len(leaf)==3:
            faces.append([index[p] for p in leaf]);continue
        (x0,y0),(_,y1),(x1,_),_=leaf
        left=vertical[x0][bisect_left(vertical[x0],y0):bisect_right(vertical[x0],y1)]
        bottom=horizontal[y1][bisect_left(horizontal[y1],x0):bisect_right(horizontal[y1],x1)]
        right=vertical[x1][bisect_left(vertical[x1],y0):bisect_right(vertical[x1],y1)]
        top=horizontal[y0][bisect_left(horizontal[y0],x0):bisect_right(horizontal[y0],x1)]
        ring=[(x0,y) for y in left[:-1]]+[(x,y1) for x in bottom[:-1]]
        ring += [(x1,y) for y in right[:0:-1]]+[(x,y0) for x in top[:0:-1]]
        faces.append([index[p] for p in ring])
    pixels=np.asarray(coordinates,dtype=int).reshape(-1,2)
    z=depth[pixels[:,1],pixels[:,0]]*scale
    fx,fy,cx,cy=intrinsics
    xyz=np.stack(((pixels[:,0]+.5-cx)/fx*z,(pixels[:,1]+.5-cy)/fy*z,z),-1)
    uv=np.stack(((pixels[:,0]+.5)/w,1-(pixels[:,1]+.5)/h),-1)
    return xyz,uv,faces


def fit_bundle_scale(depth, valid, intrinsics, camera_points):
    """Robust positive scale only. No claim of local shape or camera refinement."""
    fx, fy, cx, cy = intrinsics
    points = np.asarray(camera_points, float).reshape(-1, 3)
    points = points[np.isfinite(points).all(1) & (points[:, 2] > 0)]
    h, w = depth.shape
    x = np.floor(points[:, 0]/points[:, 2]*fx+cx).astype(int)
    y = np.floor(points[:, 1]/points[:, 2]*fy+cy).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    points, x, y = points[inside], x[inside], y[inside]
    good = valid[y, x] & np.isfinite(depth[y, x]) & (depth[y, x] > 0)
    ratios = points[good, 2]/depth[y[good], x[good]]
    if len(ratios) < 3:
        raise ValueError('At least three visible reconstructed bundle points are required')
    center = np.median(np.log(ratios))
    residual = np.abs(np.log(ratios)-center)
    keep = residual <= max(.05, 3*1.4826*np.median(residual))
    if np.count_nonzero(keep) < 3:
        raise ValueError('Not enough consistent bundle points for scale fitting')
    return float(np.exp(np.median(np.log(ratios[keep])))), int(np.count_nonzero(keep))
