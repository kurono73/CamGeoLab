"""Camera geometry for overlays, without PyTorch or Blender dependencies."""
import math
import numpy as np


def gravity(row):
    if 'gravity_up_cv' in row:
        return np.asarray(row['gravity_up_cv'], dtype=float)
    r, p = math.radians(row['roll_deg']), math.radians(row['pitch_deg'])
    return np.array([-math.sin(r)*math.cos(p), -math.cos(r)*math.cos(p), math.sin(p)])


def forward(xy, model, k):
    xy = np.asarray(xy, dtype=float)
    r2 = np.sum(xy*xy, axis=-1, keepdims=True)
    if model == 'pinhole':
        return xy.copy()
    if model == 'simple_divisional':
        disc = 1 - 4*k[0]*r2
        factor = np.where(disc >= 0, 2/(1+np.sqrt(np.maximum(disc, 0))), np.nan)
    elif model == 'division':
        denom = 1 + k[0]*r2 + k[1]*r2*r2
        factor = np.where(denom > 1e-9, 1/denom, np.nan)
    else:
        factor = 1 + k[0]*r2 + k[1]*r2*r2 + k[2]*r2**3
    return xy*factor


def inverse(xy, model, k):
    xy = np.asarray(xy, dtype=float)
    if model == 'pinhole':
        return xy.copy()
    if model == 'simple_divisional':
        denom = 1 + k[0]*np.sum(xy*xy, axis=-1, keepdims=True)
        return np.where(denom > 1e-9, xy/np.maximum(denom, 1e-9), np.nan)
    # Radial models preserve direction. Solve the radius instead of a 2D system.
    rd = np.linalg.norm(xy, axis=-1)
    ru = rd.copy()
    valid = np.ones(rd.shape, dtype=bool)
    for _ in range(35):
        r2 = ru*ru
        if model == 'division':
            den = 1+k[0]*r2+k[1]*r2*r2
            derivative = (1-k[0]*r2-3*k[1]*r2*r2)/(den*den)
            predicted = ru/np.maximum(den, 1e-10)
            valid &= den > 0
        else:
            predicted = ru*(1+k[0]*r2+k[1]*r2*r2+k[2]*r2**3)
            derivative = 1+3*k[0]*r2+5*k[1]*r2*r2+7*k[2]*r2**3
        valid &= derivative > 1e-8
        step = np.clip((predicted-rd)/np.maximum(derivative, 1e-8), -.25, .25)
        ru = np.maximum(0, ru-step)
    result = xy*(ru/np.maximum(rd, 1e-12))[..., None]
    result[rd < 1e-12] = 0
    valid &= np.abs(np.linalg.norm(forward(result, model, k), axis=-1)-rd) < 1e-5
    result[~valid] = np.nan
    return result


def raw_projection(uv, row, model):
    distorted = forward(uv, model, (row['k1'], row['k2'], 0))
    return distorted*np.array([row['fx'], row['fy']])+np.array([row['cx'], row['cy']])


def display_projection(raw_pixels, tracking):
    """Raw CV pixels -> pixels in Blender's current undistorted clip display."""
    xy = (np.asarray(raw_pixels)-tracking['c'])/tracking['f']
    model, k = tracking['model'], tracking['k']
    if model == 'nuke':
        half = tracking['half']
        n = (np.asarray(raw_pixels)-tracking['c'])/half
        r2 = np.sum(n*n, axis=-1)
        dx = 1+k[0]*r2+k[1]*r2*r2+k[2]*n[..., 1]**2
        dy = 1+k[0]*r2+k[1]*r2*r2+k[3]*n[..., 0]**2
        return np.stack((np.where(dx > 0, n[..., 0]/dx, np.nan),
                         np.where(dy > 0, n[..., 1]/dy, np.nan)), axis=-1)*half+tracking['c']
    return inverse(xy, model, k)*tracking['f']+tracking['c']


def overlay_segments(row, model, tracking=None, density=10):
    w, h = row['width'], row['height']
    g = gravity(row)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    limits = inverse((corners-[row['cx'], row['cy']])/[row['fx'], row['fy']], model,
                     (row['k1'], row['k2'], 0))
    finite = limits[np.isfinite(limits).all(axis=-1)]
    extent = max(2, np.max(np.abs(finite))*2) if len(finite) else 5
    t = np.linspace(-extent, extent, 600)
    horizon = np.empty((0, 2))
    if abs(g[1]) > abs(g[0]) and abs(g[1]) > 1e-9:
        horizon = raw_projection(np.stack((t, (-g[2]-g[0]*t)/g[1]), axis=-1), row, model)
    elif abs(g[0]) > 1e-9:
        horizon = raw_projection(np.stack(((-g[2]-g[1]*t)/g[0], t), axis=-1), row, model)
    ny = max(3, round(density*h/w))
    xs, ys = np.meshgrid(np.linspace(.06*w, .94*w, density), np.linspace(.06*h, .94*h, ny))
    start = np.stack((xs.ravel(), ys.ravel()), axis=-1)
    uv = inverse((start-[row['cx'], row['cy']])/[row['fx'], row['fy']], model, (row['k1'], row['k2'], 0))
    target = (uv+.005*g[:2])/(1+.005*g[2])
    direction = raw_projection(target, row, model)-start
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-10)
    end = start+direction*(.035*h)
    if tracking is not None:
        horizon = display_projection(horizon, tracking)
        start, end = display_projection(start, tracking), display_projection(end, tracking)

    def inside(p):
        return np.isfinite(p).all(axis=-1) & (p[..., 0] >= 0) & (p[..., 0] <= w) & (p[..., 1] >= 0) & (p[..., 1] <= h)

    hs = np.stack((horizon[:-1], horizon[1:]), axis=1)
    hs = hs[inside(hs).all(axis=-1)]
    arrows = np.stack((start, end), axis=1)
    arrows = arrows[inside(arrows).all(axis=-1)]
    return hs, arrows


def outlier_flags(rows, shared=False):
    if len(rows) < 3 or shared:
        return [False]*len(rows)
    values = np.asarray([r['focal_mm'] for r in rows])
    median = np.median(values)
    mad = np.median(np.abs(values-median))
    # Use a practical relative floor so tiny numerical differences aren't outliers.
    threshold = max(3*1.4826*mad, abs(median)*.08)
    return (np.abs(values-median) > threshold).tolist()
