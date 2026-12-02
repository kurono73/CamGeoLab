"""Bounded, isotropic volume grids without cropping reconstruction coverage."""
import math
import numpy as np

MAX_VOXELS=64_000_000


def volume_grid(lower,upper,resolution,max_voxels=MAX_VOXELS):
    lower=np.asarray(lower,dtype=np.float64);upper=np.asarray(upper,dtype=np.float64)
    resolution=int(resolution);max_voxels=int(max_voxels)
    if lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite([lower,upper]).all() or np.any(upper<lower):
        raise ValueError('Invalid volume bounds')
    extent=float(np.max(upper-lower))
    if extent<=0 or resolution<1:raise ValueError('Volume bounds or resolution are empty')

    def layout(value):
        spacing=extent/value
        origin=lower-2*spacing
        shape=np.ceil((upper+2*spacing-origin)/spacing).astype(np.int64)+1
        return origin,spacing,shape,math.prod(map(int,shape))

    origin,spacing,shape,requested_count=layout(resolution)
    effective=resolution
    if requested_count>max_voxels:
        if layout(1)[3]>max_voxels:raise ValueError('Volume grid limit is too small')
        low,high=1,resolution-1
        while low<high:
            middle=(low+high+1)//2
            if layout(middle)[3]<=max_voxels:low=middle
            else:high=middle-1
        effective=low;origin,spacing,shape,_count=layout(effective)
    info=dict(requested_resolution=resolution,effective_resolution=effective,
              resolution_limited=effective!=resolution,voxel_limit=max_voxels,
              requested_voxel_count=requested_count,voxel_count=math.prod(map(int,shape)))
    return origin,spacing,shape,info
