"""Shared capacity planning; keep all views and change density only."""
import math
import numpy as np

MAX_VERTICES=1_000_000
MAX_POINTS=1_000_000


class VertexBudgetError(ValueError):
    pass


def validate_support(minimum,views,reject=True):
    if reject and minimum>views:
        raise ValueError('Minimum Supporting Views exceeds the frame count; lower it or select more frames')


def bounded_image_size(width,height,views,budget):
    ratio=min(1.,math.sqrt(budget/(views*width*height)))
    w,h=max(1,math.floor(width*ratio)),max(1,math.floor(height*ratio))
    if views*w*h>budget:raise ValueError('Image budget is too small')
    return w,h


def sample_allocations(counts,budget=MAX_POINTS):
    counts=np.asarray(counts,dtype=np.int64)
    if np.any(counts<0) or budget<np.count_nonzero(counts):raise ValueError('Point budget is too small')
    if int(counts.sum())<=budget:return counts.copy()
    base=(counts>0).astype(np.int64);weights=counts-base
    exact=weights*(budget-int(base.sum()))/int(weights.sum())
    extra=np.floor(exact).astype(np.int64)
    ids=np.argsort(-(exact-extra),kind='stable')[:budget-int((base+extra).sum())]
    extra[ids]+=1
    return base+extra


def anchor_indices(positions,errors,limit=10_000):
    if len(positions)<=limit:return np.arange(len(positions))
    xy=np.clip(np.nan_to_num(np.asarray(positions),nan=0,posinf=1,neginf=0),0,1)
    cell=(xy*31).astype(int);cell=cell[:,0]+32*cell[:,1]
    error=np.asarray(errors,float);error=np.where(np.isfinite(error),error,np.inf)
    order=np.lexsort((np.arange(len(cell)),error,cell))
    starts=np.r_[0,np.flatnonzero(np.diff(cell[order]))+1]
    ranks=np.arange(len(cell))-np.repeat(starts,np.diff(np.r_[starts,len(cell)]))
    chosen=np.lexsort((order,error[order],ranks))[:limit]
    return np.sort(order[chosen])


def memory_retry(call,requested,minimum,reduce,oom_error,cleanup,on_retry):
    """Retry only OOM, after releasing its traceback; never drop views/devices."""
    effective=requested;attempts=[]
    while True:
        attempts.append(effective)
        try:
            value=call(effective)
            return value,dict(requested=requested,effective=effective,attempts=attempts,limited=effective!=requested)
        except oom_error:
            if effective<=minimum:
                raise ValueError('GPU memory is insufficient at minimum depth resolution; reduce sample frames or close GPU applications') from None
            effective=max(minimum,min(effective-1,int(reduce(effective))))
        cleanup()
        on_retry(effective)
