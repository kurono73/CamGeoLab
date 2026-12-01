"""Conservative track-constrained depth fitting. NumPy only; never changes a solve."""
import numpy as np


def sample_anchors(depth, valid, pixels, z, weights=None, edge_limit=.15):
    """Median 3x3 samples; reject masks, missing data and mixed-depth boundaries."""
    pixels, z = np.asarray(pixels, float).reshape(-1, 2), np.asarray(z, float)
    h, w = depth.shape
    weights = np.ones(len(z)) if weights is None else np.asarray(weights, float)
    samples = np.zeros(len(z))
    reasons = ['']*len(z)
    for i, (p, target) in enumerate(zip(pixels, z)):
        if not np.isfinite(p).all() or not np.isfinite(target) or target <= 0 or not np.isfinite(weights[i]) or weights[i] <= 0:
            reasons[i] = 'Invalid track'
            continue
        x, y = np.floor(p).astype(int)
        if not (0 <= x < w and 0 <= y < h):
            reasons[i] = 'Outside depth'
            continue
        if not valid[y, x]:
            reasons[i] = 'Masked or invalid depth'
            continue
        patch = depth[max(0, y-1):y+2, max(0, x-1):x+2]
        good = valid[max(0, y-1):y+2, max(0, x-1):x+2] & np.isfinite(patch) & (patch > 0)
        values = patch[good]
        if len(values) < 3:
            reasons[i] = 'Masked or invalid depth'
        elif (values.max()-values.min())/np.median(values) > edge_limit:
            reasons[i] = 'Depth boundary'
        else:
            samples[i] = np.median(values)
    return samples, reasons


def _affine_fit(x, z, weights):
    """Robust Z = a*depth+b, normalized to make scene units immaterial."""
    xm, zm = np.median(x), np.median(z)
    design = np.stack((x/xm, np.ones_like(x)), -1)
    target = z/zm
    ww = weights.copy()
    for _ in range(12):
        root = np.sqrt(ww)
        a, b = np.linalg.lstsq(design*root[:, None], target*root, rcond=None)[0]
        residual = design@[a, b]-target
        mad = max(.005, 1.4826*np.median(np.abs(residual-np.median(residual))))
        ww = weights*np.minimum(1, 1.5*mad/np.maximum(np.abs(residual), 1e-10))
    return float(a*zm/xm), float(b*zm)


def _scale_fit(x, z, weights):
    ratios = np.log(z)-np.log(x)
    middle = np.median(ratios)
    threshold = max(np.log(1.25), 3*1.4826*np.median(np.abs(ratios-middle)))
    keep = np.abs(ratios-middle) <= threshold
    order = np.argsort(ratios[keep])
    values, ww = ratios[keep][order], weights[keep][order]
    return float(np.exp(values[np.searchsorted(np.cumsum(ww), ww.sum()/2)]))


def choose_global_model(depth, valid, sampled, z, weights, scale, alignment):
    """Choose an affine correction only with anchor-only held-out evidence.

    No reference mesh enters fitting or model selection. Reject extrapolations
    that become nonpositive anywhere in the valid depth map.
    """
    result = {'model': 'SCALE', 'offset': 0., 'validation': 'Scale model retained'}
    good = sampled > 0
    if alignment != 'AUTO' or good.sum() < 8:
        return scale, result
    x, target, ww = sampled[good], z[good], weights[good]
    # Bound cost at 64 validation anchors, spanning the measured depth range.
    order = np.argsort(x)
    order = order[np.linspace(0, len(order)-1, min(64, len(order))).astype(int)]
    x, target, ww = x[order], target[order], ww[order]
    if np.percentile(x, 90)/np.percentile(x, 10) < 1.5 or np.percentile(target, 90)/np.percentile(target, 10) < 1.5:
        return scale, result
    affine_errors, scale_errors = [], []
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        a, b = _affine_fit(x[train], target[train], ww[train])
        s = _scale_fit(x[train], target[train], ww[train])
        affine_errors.append(abs(a*x[i]+b-target[i])/target[i])
        scale_errors.append(abs(s*x[i]-target[i])/target[i])
    median_scale, median_affine = np.median(scale_errors), np.median(affine_errors)
    result.update(cv_scale=float(median_scale), cv_affine=float(median_affine))
    if median_scale < .02 or median_affine >= .7*median_scale or np.percentile(affine_errors, 90) > np.percentile(scale_errors, 90):
        return scale, result
    a, b = _affine_fit(sampled[good], z[good], weights[good])
    if a <= 0 or not np.isfinite([a, b]).all():
        return scale, result
    extremes = np.array([depth[valid].min(), depth[valid].max()])
    prediction = a*extremes+b
    ratio = prediction/(scale*extremes)
    if (prediction <= 0).any() or (ratio < .25).any() or (ratio > 4).any():
        result['validation'] = 'Unsafe depth offset rejected'
        return scale, result
    result.update(model='AFFINE', offset=b, validation='Depth offset validated on held-out anchors')
    return a, result


def refine_depth(depth, valid, pixels, z, weights=None, mode='LOCAL', strength=.35, limit=.2, alignment='SCALE'):
    """Validated global depth alignment, then screened edge-blocked diffusion.

    Local fitting requires spatially distributed anchors. Unobserved components stay
    at zero correction. The original array is retained, including invalid samples.
    """
    depth = np.asarray(depth)
    valid = np.asarray(valid, bool) & np.isfinite(depth) & (depth > 0)
    pixels, z = np.asarray(pixels, float).reshape(-1, 2), np.asarray(z, float)
    weights = np.ones(len(z)) if weights is None else np.asarray(weights, float)
    sampled, reasons = sample_anchors(depth, valid, pixels, z, weights)
    used = sampled > 0
    log_ratio = np.zeros(len(z))
    log_ratio[used] = np.log(z[used])-np.log(sampled[used])
    scale, local_status = 1., 'Insufficient anchors'
    if used.sum() >= 3:
        center = np.median(log_ratio[used])
        mad = np.median(np.abs(log_ratio[used]-center))
        inliers = used & (np.abs(log_ratio-center) <= max(np.log(1.25), 3*1.4826*mad))
        for i in np.flatnonzero(used & ~inliers):
            reasons[i] = 'Depth ratio outlier'
        used = inliers
        if used.sum() >= 3:
            order = np.argsort(log_ratio[used])
            values, ww = log_ratio[used][order], weights[used][order]
            scale = float(np.exp(values[np.searchsorted(np.cumsum(ww), ww.sum()/2)]))
            local_status = 'Global scale only'
        else:
            used[:] = False
    else:
        used[:] = False
    for i in np.flatnonzero((sampled > 0) & ~used):
        reasons[i] = reasons[i] or 'Insufficient anchors'
    model = {'model': 'SCALE', 'offset': 0., 'validation': 'Scale model retained'}
    if used.sum() >= 3:
        scale, model = choose_global_model(depth, valid, sampled, z, weights, scale, alignment)
        if model['model'] == 'AFFINE':
            local_status = 'Global depth alignment only'
            candidate = sampled > 0
            log_ratio[candidate] = np.log(z[candidate])-np.log(scale*sampled[candidate]+model['offset'])
            middle = np.median(log_ratio[candidate])
            threshold = max(np.log(1.25), 3*1.4826*np.median(np.abs(log_ratio[candidate]-middle)))
            used = candidate & (np.abs(log_ratio-middle) <= threshold)
            for i in np.flatnonzero(candidate):
                reasons[i] = '' if used[i] else 'Depth ratio outlier'
    baseline = depth*scale+model['offset']
    residual_ratio = np.zeros(len(z))
    residual_ratio[used] = np.log(z[used])-np.log(scale*sampled[used]+model['offset'])
    h, w = depth.shape
    correction = np.zeros((h, w), np.float32)
    if mode == 'LOCAL' and used.sum() >= 6 and strength > 0:
        # At most 64x64 cells. Fixed iteration budget keeps memory and work bounded.
        step = max(4, int(np.ceil(max(h, w)/64)))
        gh, gw = (h+step-1)//step, (w+step-1)//step
        cell = np.full((gh, gw), np.nan)
        for yy in range(gh):
            for xx in range(gw):
                patch = depth[yy*step:(yy+1)*step, xx*step:(xx+1)*step]
                good = valid[yy*step:(yy+1)*step, xx*step:(xx+1)*step]
                values = patch[good]
                # Mixed/partly masked cells form barriers, rather than bridges.
                if good.all() and len(values) and (values.max()-values.min())/np.median(values) <= .15:
                    cell[yy, xx] = np.log(np.median(values))
        xy = np.floor(pixels[used]/step).astype(int)
        residual = np.clip(residual_ratio[used], -np.log1p(limit), np.log1p(limit))
        ww = weights[used]
        good = np.isfinite(cell[xy[:, 1], xy[:, 0]])
        xy, residual, ww = xy[good], residual[good], ww[good]
        spread = np.ptp(pixels[used], axis=0)/[w, h]
        if len(xy) >= 6 and len(np.unique(xy, axis=0)) >= 4 and (spread >= .15).all():
            support, target = np.zeros_like(cell), np.zeros_like(cell)
            np.add.at(support, (xy[:, 1], xy[:, 0]), ww*8)
            np.add.at(target, (xy[:, 1], xy[:, 0]), ww*8*residual)
            horizontal = (np.abs(np.diff(cell, axis=1)) <= np.log1p(.15)).astype(float)
            vertical = (np.abs(np.diff(cell, axis=0)) <= np.log1p(.15)).astype(float)
            total = support+.04
            total[:, :-1] += horizontal
            total[:, 1:] += horizontal
            total[:-1] += vertical
            total[1:] += vertical
            field = np.zeros_like(cell)
            for _ in range(160):
                rhs = target.copy()
                rhs[:, :-1] += horizontal*field[:, 1:]
                rhs[:, 1:] += horizontal*field[:, :-1]
                rhs[:-1] += vertical*field[1:]
                rhs[1:] += vertical*field[:-1]
                field = rhs/total
            # Depth-guided interpolation avoids bleeding across cell boundaries.
            yy, xx = np.mgrid[:h, :w]
            gx, gy = (xx+.5)/step-.5, (yy+.5)/step-.5
            ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
            numerator, denominator = np.zeros((h, w)), np.zeros((h, w))
            log_depth = np.log(np.where(valid, depth, 1))
            for dy in (0, 1):
                for dx in (0, 1):
                    cx, cy = np.clip(ix+dx, 0, gw-1), np.clip(iy+dy, 0, gh-1)
                    weight = (1-np.abs(gx-(ix+dx)))*(1-np.abs(gy-(iy+dy)))
                    weight *= valid & (np.abs(cell[cy, cx]-log_depth) <= np.log1p(.15))
                    numerator += weight*field[cy, cx]
                    denominator += weight
            correction = (strength*numerator/np.maximum(denominator, 1e-8)).astype('float32')
            local_status = 'Local correction applied'
        else:
            local_status = 'Local anchors too sparse'
    refined = depth.copy()
    refined[valid] = baseline[valid]*np.exp(correction[valid])
    before = float(np.median(np.abs(np.expm1(-residual_ratio[used])))) if used.any() else 0.
    after = before
    if used.any():
        ij = np.floor(pixels[used]).astype(int)
        after = float(np.median(np.abs(np.expm1(correction[ij[:, 1], ij[:, 0]]-residual_ratio[used]))))
    info = {'scale': scale, 'used': int(used.sum()), 'total': len(z), 'status': local_status,
            'before': before, 'after': after, 'max_local': float(np.max(np.abs(np.expm1(correction)))),
            'reasons': reasons, 'accepted': used.tolist(), 'global_fit': model, 'offset': model['offset']}
    return refined, correction, info
