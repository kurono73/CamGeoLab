"""Read live Blender tracking anchors and cache derived depth independently."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from .geometry import display_projection
from .scene_geometry import raw_pixels
from .scene_refinement import refine_depth
from .scene_limits import anchor_indices


def collect_anchors(clip, tracking, reconstructed, data, max_error=3., min_angle=.5,report=None):
    frame = data['snapshot']['entry']['frame']-clip.frame_start+1
    source = data['snapshot']['source']
    width, height = source['width'], source['height']
    lens = data['snapshot']['lens']
    camera = np.array(reconstructed.matrix, float)
    inverse = np.linalg.inv(camera)
    fx, fy, cx, cy = data['snapshot']['intrinsics']
    output_fx,output_fy,output_cx,output_cy=data['intrinsics']
    sx, sy = output_fx/fx, output_fy/fy
    rows = [];candidates=[]
    for track in tracking.tracks:
        marker = track.markers.find_frame(frame=frame, exact=True)
        if not track.has_bundle or marker is None or marker.mute:
            continue
        candidates.append((track,marker))
    selected=anchor_indices([m.co for t,m in candidates],[t.average_error if t.weight>0 else np.inf for t,m in candidates])
    if report is not None:report.update(available=len(candidates),selected=len(selected),limited=len(selected)<len(candidates))
    for index in selected:
        track,marker=candidates[index]
        point = inverse@np.r_[track.bundle, 1.]
        cv = point[:3]*[1, -1, -1]
        raw = np.array([marker.co[0]*width, (1-marker.co[1])*height])
        ideal = display_projection(raw[None], lens)[0]
        pixel = (ideal-[cx, cy])*[sx, sy]+[output_cx,output_cy]
        predicted = raw_pixels((cv[:2]/max(cv[2], 1e-10))*[fx, fy]+[cx, cy], lens)
        error = float(np.linalg.norm(predicted-raw))
        observations = [m for m in track.markers if not m.mute]
        rays = []
        for i in np.unique(np.linspace(0, max(0, len(observations)-1), min(16, len(observations))).astype(int)):
            view = tracking.reconstruction.cameras.find_frame(frame=observations[i].frame)
            if view is not None:
                ray = np.asarray(track.bundle)-np.array(view.matrix)[:3, 3]
                length = np.linalg.norm(ray)
                if length > 1e-9:
                    rays.append(ray/length)
        angle = float(np.degrees(np.arccos(np.clip(np.min(np.array(rays)@np.array(rays).T), -1, 1)))) if len(rays) > 1 else 0.
        reason = ('Invalid track' if cv[2] <= 0 or not np.isfinite(cv).all() or not np.isfinite(pixel).all() or not np.isfinite(track.weight)
                  else 'High reprojection error' if not np.isfinite(error) or error > max_error or track.average_error > max_error
                  else 'Too few observations' if len(observations) < 3 or len(rays) < 3
                  else 'Insufficient parallax' if angle < min_angle
                  else 'Disabled track weight' if track.weight <= 0 else '')
        finite = lambda value: float(value) if np.isfinite(value) else None
        weight = float(track.weight)/(1+(error/max_error)**2) if np.isfinite(error) and np.isfinite(track.weight) else 0.
        rows.append({'name': track.name, 'pixel': [finite(v) for v in pixel], 'z': finite(cv[2]),
                     'error': finite(error), 'angle': finite(angle), 'observations': len(observations),
                     'weight': weight, 'reason': reason})
    return rows


def apply(context, data, matrix, depth, valid, tools):
    props = context.scene.camgeolab_scene
    clip = tools.current_clip(context)
    tracking = tools.camera_tracking(clip)
    frame = data['snapshot']['entry']['frame']-clip.frame_start+1
    reconstructed = tracking.reconstruction.cameras.find_frame(frame=frame)
    if reconstructed is None:
        props.refinement_info = json.dumps({'status': 'No reconstructed camera at this clip frame', 'frame': context.scene.frame_current})
        return depth, None
    # Reconstruction coordinates are metric only up to the solve's scene scale.
    scene=context.scene;original,subframe=scene.frame_current,scene.frame_subframe
    try:
        scene.frame_set(data['snapshot']['entry']['frame'])
        evaluated = scene.camera.evaluated_get(context.evaluated_depsgraph_get())
        transform = matrix.inverted() @ evaluated.matrix_world
    finally:scene.frame_set(original,subframe=subframe)
    basis = np.array(transform)[:3, :3]
    singular = np.linalg.svd(basis, compute_uv=False)
    if not np.allclose(singular, singular[0], rtol=1e-4) or singular[0] <= 1e-8:
        raise ValueError('Track refinement requires a uniformly scaled camera transform')
    anchor_sampling={}
    rows = collect_anchors(clip, tracking, reconstructed, data, props.track_max_error, props.track_min_angle,report=anchor_sampling)
    eligible = [row for row in rows if not row['reason']]
    pixels = np.array([r['pixel'] for r in eligible]).reshape(-1, 2)
    z = np.array([r['z']*singular[0] for r in eligible])
    weights = np.array([r['weight'] for r in eligible])
    settings = {'mode': props.track_refine, 'strength': props.track_strength, 'limit': .2,
                'max_error': props.track_max_error, 'min_angle': props.track_min_angle,
                'alignment': props.track_alignment if props.track_refine == 'LOCAL' else 'SCALE'}
    signature = {'schema': 4, 'depth': data['key'], 'rows': rows, 'settings': settings,
                 'camera_scale': float(singular[0]), 'mask': tools.hashlib.sha256(valid.tobytes()).hexdigest()}
    key = tools.fingerprint(signature)
    folder = Path(data['depth']).parent/'refinement'/key
    npz, report = folder/'depth.npz', folder/'report.json'
    if npz.is_file() and report.is_file():
        with np.load(npz, allow_pickle=False) as archive:
            refined = archive['depth'].copy()
        info = json.loads(report.read_text(encoding='utf-8'))
    else:
        refined, correction, info = refine_depth(depth, valid, pixels, z, weights,
                                                mode=props.track_refine, strength=props.track_strength,
                                                alignment=settings['alignment'])
        for row, accepted, reason in zip(eligible, info.pop('accepted'), info.pop('reasons')):
            row['accepted'] = accepted
            row['reason'] = reason
        rejected = Counter(r['reason'] for r in rows if r['reason'])
        info.update(frame=context.scene.frame_current, total=len(rows), rejected=dict(rejected),
                    anchors=rows,anchor_sampling=anchor_sampling,settings=settings,key=key,depth_key=data['key'],camera_scale=float(singular[0]))
        folder.mkdir(parents=True, exist_ok=True)
        # Only derived files are written; original NPZ and solve remain unchanged.
        temporary = folder/('depth.'+tools.uuid.uuid4().hex+'.tmp.npz')
        np.savez_compressed(temporary, depth=refined, log_correction=correction)
        temporary.replace(npz)
        tools.write_json(report, info)
    info.setdefault('camera_scale', float(singular[0]))
    props.refinement_info = json.dumps(info, ensure_ascii=False)
    return refined, info
