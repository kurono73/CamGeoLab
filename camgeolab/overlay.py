"""GPU overlay and thumbnail resources for the Movie Clip Editor."""
import base64
import json
import os
from pathlib import Path

import bpy
from .translations import text as ui_text
import bpy.utils.previews
import numpy as np

from .core import signature
from .geometry import overlay_segments

_handler = None
_geometry = {}
_icons = None
_documents = {}


def clear():
    _geometry.clear()
    _documents.clear()
    if _icons is not None:
        _icons.clear()


def thumbnail_icon(row):
    global _icons
    if not row.thumbnail_rgb:
        return 0
    if _icons is None:
        _icons = bpy.utils.previews.new()
    key = str(hash(row.thumbnail_rgb))
    if key not in _icons:
        rgb = np.frombuffer(base64.b64decode(row.thumbnail_rgb), dtype=np.uint8)
        w, h = row.thumbnail_width, row.thumbnail_height
        if len(rgb) != w*h*3 or not w or not h:
            return 0
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = rgb.reshape(h, w, 3)[::-1]/255
        preview = _icons.new(key)
        preview.image_size = (w, h)
        preview.image_pixels_float = rgba.ravel()
    return _icons[key].icon_id


def document(state):
    key = state.as_pointer()
    cached = _documents.get(key)
    if cached is None:
        cached = json.loads(state.document)
        _documents[key] = cached
    return cached


def tracking_parameters(clip):
    cam = clip.tracking.camera
    w, h = clip.size
    cx, cy = cam.principal_point_pixels
    model = cam.distortion_model
    if model == 'NUKE':
        k = (cam.nuke_k1, cam.nuke_k2, getattr(cam, 'nuke_p1', 0), getattr(cam, 'nuke_p2', 0))
    elif model == 'DIVISION':
        k = (cam.division_k1, cam.division_k2, 0)
    elif model == 'POLYNOMIAL':
        k = (cam.k1, cam.k2, cam.k3)
    else:
        return None
    return {'model': model.lower(), 'k': k, 'c': np.array([cx, h-cy]),
            'f': np.array([cam.focal_length_pixels, cam.focal_length_pixels*cam.pixel_aspect]), 'half': max(w, h)/2}


def result_for_view(context):
    space = context.space_data
    clip = space.clip
    if not clip:
        return None, 'Open a clip or view a folder image'
    if abs(clip.tracking.camera.pixel_aspect-1) > 1e-5:
        return None, 'Square-pixel calibration required'
    props = context.scene.camgeolab
    state = props.folder_results if props.mode == 'FOLDER' else clip.camgeolab
    if not state.document:
        return None, 'No calibration result'
    data = document(state)
    frame = space.clip_user.frame_current
    if data['source']['type'] == 'FOLDER':
        path = os.path.normcase(str(Path(bpy.path.abspath(clip.filepath)).resolve()))
        row = next((r for r in data['results'] if os.path.normcase(str(Path(r['source_path']).resolve())) == path), None)
    else:
        current = {'path': str(Path(bpy.path.abspath(clip.filepath, library=clip.library)).resolve()),
                   'type': clip.source, 'frame_start': clip.frame_start, 'frame_offset': clip.frame_offset,
                   'width': clip.size[0], 'height': clip.size[1]}
        if signature(current) != signature(data['source']):
            return None, 'Clip settings changed; recalibrate'
        row = next((r for r in data['results'] if r['frame'] == frame), None)
    if row is None:
        return None, f'No result for frame {frame}'
    if space.show_stable:
        return None, 'Disable Stabilized view for overlay'
    return (data, row, state), ''


def draw_lines(points, color, width):
    if not len(points):
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    points = np.asarray(points, dtype=np.float32)
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
    shader.uniform_float('lineWidth', width)
    shader.uniform_float('color', color)
    batch_for_shader(shader, 'LINES', {'pos': points}).draw(shader)


def draw_graph(context):
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    props = context.scene.camgeolab
    clip = context.space_data.clip
    state = props.folder_results if props.mode == 'FOLDER' else clip.camgeolab if clip else None
    if not state or len(state.rows) < 2:
        return
    field = props.graph_value
    rows = list(state.rows)
    values = np.array([getattr(row, field) for row in rows])
    frames = np.array([row.frame for row in rows]) if props.mode != 'FOLDER' else np.arange(len(rows))
    low, high = values.min(), values.max()
    padding = max((high-low)*.12, abs(low)*.005, .1)
    low, high = low-padding, high+padding
    width, height = min(340, context.region.width*.42), 115
    x, y = context.region.width-width-25, 35
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('color', (.025, .025, .035, .8))
    batch_for_shader(shader, 'TRIS', {'pos': [(x-10, y-20), (x+width+10, y-20), (x+width+10, y+height+25),
                                           (x-10, y-20), (x+width+10, y+height+25), (x-10, y+height+25)]}).draw(shader)
    px = x+(frames-frames.min())/max(float(frames.max()-frames.min()), 1)*width
    py = y+(values-low)/(high-low)*height
    points = np.stack((px, py), axis=-1)
    segments = np.stack((points[:-1], points[1:]), axis=1).reshape(-1, 2)
    draw_lines(segments, (.3, .65, 1, 1), 1.5)
    for i, point in enumerate(points):
        color = (1, .45, .1, 1) if rows[i].suspect else (.3, 1, .6, 1) if rows[i].enabled else (.5, .5, .5, 1)
        size = 5 if i == state.active_index else 3
        cross = [point+(-size, 0), point+(size, 0), point+(0, -size), point+(0, size)]
        draw_lines(cross, color, 1.5)
    unit = 'mm' if field == 'focal_mm' else 'deg'
    label = ui_text({'focal_mm': 'Focal', 'pitch_deg': 'Pitch', 'roll_deg': 'Roll'}[field])
    blf.size(0, 11)
    blf.color(0, .9, .9, .95, 1)
    blf.position(0, x, y+height+7, 0)
    blf.draw(0, f'{label}: {values.min():.2f} .. {values.max():.2f} {unit}')
    blf.position(0, x, y-15, 0)
    blf.draw(0, f'{int(frames.min())}                                      {int(frames.max())}')


def draw():
    context = bpy.context
    space = context.space_data
    if not space or space.type != 'CLIP_EDITOR' or space.view != 'CLIP':
        return
    props = context.scene.camgeolab
    if not props.show_overlay and not props.show_graph:
        return
    import blf
    import gpu
    try:
        if not props.show_overlay:
            if props.show_graph:
                gpu.state.blend_set('ALPHA')
                try:
                    draw_graph(context)
                finally:
                    gpu.state.blend_set('NONE')
            return
        found, message = result_for_view(context)
        if found:
            data, row, state = found
            clip = space.clip
            undistorted = space.clip_user.use_render_undistorted
            tracking = tracking_parameters(clip) if undistorted else None
            if undistorted and tracking is None:
                message = 'Unsupported display lens model'
            else:
                model = data['settings']['camera_model']
                tracking_key = None if tracking is None else (tracking['model'], tracking['k'], *tracking['c'], *tracking['f'])
                key = (state.as_pointer(), row['label'], model, tracking_key, props.overlay_density)
                if key not in _geometry:
                    if len(_geometry) > 40:
                        _geometry.clear()
                    _geometry[key] = overlay_segments(row, model, tracking, props.overlay_density)
                horizon, arrows = _geometry[key]
                v2d = context.region.view2d
                w, h = row['width'], row['height']

                def screen_points(segments):
                    return np.array([v2d.view_to_region(float(p[0]/w), float(1-p[1]/h), clip=False)
                                     for p in segments.reshape(-1, 2)], dtype=np.float32)

                gpu.state.blend_set('ALPHA')
                try:
                    if props.overlay_horizon:
                        draw_lines(screen_points(horizon), (*props.horizon_color, props.overlay_opacity), props.overlay_width)
                    if props.overlay_up:
                        points = screen_points(arrows)
                        draw_lines(points, (*props.up_color, props.overlay_opacity), props.overlay_width)
                        # Screen-space arrow heads keep their size while zooming.
                        heads = []
                        for a, b in points.reshape(-1, 2, 2):
                            delta = b-a
                            norm = np.linalg.norm(delta)
                            if norm > 4:
                                direction = delta/norm
                                side = np.array([-direction[1], direction[0]])
                                heads.extend((b, b-direction*5+side*3, b, b-direction*5-side*3))
                        draw_lines(heads, (*props.up_color, props.overlay_opacity), props.overlay_width)
                finally:
                    gpu.state.blend_set('NONE')
                message = f"CamGeoLab {row['label']} | {'Undistorted' if undistorted else 'Original'}"
        blf.size(0, 12)
        blf.color(0, 1, .8, .35, 1)
        blf.position(0, 24, context.region.height-45, 0)
        blf.draw(0, ui_text(message))
        if props.show_graph:
            gpu.state.blend_set('ALPHA')
            try:
                draw_graph(context)
            finally:
                gpu.state.blend_set('NONE')
    except (ReferenceError, ValueError, KeyError, TypeError):
        return


def register():
    global _handler
    if _handler is None:
        _handler = bpy.types.SpaceClipEditor.draw_handler_add(draw, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _handler, _icons
    if _handler is not None:
        bpy.types.SpaceClipEditor.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    clear()
    if _icons is not None:
        bpy.utils.previews.remove(_icons)
        _icons = None
