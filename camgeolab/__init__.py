"""CamGeoLab Blender Extension. All machine learning runs outside Blender."""
import atexit
import copy
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from bpy.types import AddonPreferences, Operator, Panel, PropertyGroup, UIList
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector
from . import overlay, presets, translations, scene_tools, cache_tools, task_logging
from .translations import text as ui_text
from .runtime_support import identity, default_runtime_path, environment_python, find_blender_python, stop_process_tree
from .geometry import outlier_flags

from .core import (IMAGE_SUFFIXES, UPSTREAM_COMMIT, auto_frames, check_document, export_csv, division_to_nuke_k1, natural_key,
                   parse_frames, signature, source_index, write_json, clip_frames)

PACKAGE = __package__
HERE = Path(__file__).parent
_job = None
_live_message = ""
_live_progress = 0.0
_suppress_selection = 0
APPLY_FIELDS = ("apply_lens", "apply_distortion", "apply_pose", "setup_background", "set_resolution",
                "apply_camera_position", "camera_height", "subject_distance")
MODEL_DETAILS = {
    "pinhole": ("Pinhole", (), "Distortion: not estimated"),
    "simple_radial": ("Simple Radial", ("k1",), "Distortion: k1 (polynomial)"),
    "radial": ("Radial", ("k1", "k2"), "Distortion: k1, k2 (polynomial)"),
    "simple_divisional": ("Simple Divisional", ("k1",), "Distortion: k1 (division)"),
}


def uses_distortion(settings, camera_model):
    return settings.apply_distortion and camera_model != "pinhole"


def default_runtime():
    return str(default_runtime_path(blender_version=bpy.app.version[:2]))


def preferences(context=None):
    return (context or bpy.context).preferences.addons[PACKAGE].preferences


def runtime_python(prefs):
    return environment_python(bpy.path.abspath(prefs.runtime_path))


def bootstrap_python():
    return find_blender_python(sys.prefix)


def clip_from(context):
    space = context.space_data
    return space.clip if space and space.type == "CLIP_EDITOR" else None


def state_from(context):
    props = context.scene.camgeolab
    if props.mode == "FOLDER":
        return props.folder_results
    clip = clip_from(context)
    return clip.camgeolab if clip else None


def clip_source(clip):
    path = str(Path(bpy.path.abspath(clip.filepath, library=clip.library)).resolve())
    if not Path(path).is_file():
        raise ValueError(f"Clip file is missing: {path}")
    w, h = clip.size
    if w < 1 or h < 1:
        raise ValueError("Clip image size is unavailable")
    if abs(clip.tracking.camera.pixel_aspect - 1) > 1e-5:
        raise ValueError("Only square-pixel clips are supported. Convert anamorphic footage to square pixels first")
    return {"path": path, "type": clip.source, "frame_start": clip.frame_start,
            "frame_offset": clip.frame_offset, "width": w, "height": h,
            "duration": clip.frame_duration, "clip_name": clip.name}


def selected_entries(context):
    props = context.scene.camgeolab
    if props.mode == "FOLDER":
        folder = Path(bpy.path.abspath(props.folder))
        if not folder.is_dir():
            raise ValueError("Select an image folder")
        paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        if not paths:
            raise ValueError("No supported images in folder")
        return {"type": "FOLDER", "path": str(folder.resolve())}, [
            {"label": p.name, "frame": None, "source_index": None, "path": str(p)} for p in paths]
    clip = clip_from(context)
    if clip is None:
        raise ValueError("Open a movie clip first")
    source = clip_source(clip)
    frames = clip_frames(props, source, context.scene.frame_current, context.scene.frame_start, context.scene.frame_end,
                         [m.frame for m in context.scene.timeline_markers])
    entries = []
    for frame in frames:
        index = source_index(frame, clip.frame_start, clip.frame_offset)
        if index >= clip.frame_duration or frame < clip.frame_start:
            raise ValueError(f"Frame {frame} is outside the available clip")
        entries.append({"label": str(frame), "frame": frame, "source_index": index})
    return source, entries


def document_for(state):
    if not state or not state.document:
        raise ValueError("Run calibration first")
    return check_document(json.loads(state.document))


def store_document(state, data):
    check_document(data)
    data = copy.deepcopy(data)
    for entry in data['results']:
        entry.pop('visualization_png', None)
        entry.pop('visualization_file', None)
    state.document = json.dumps(data, ensure_ascii=False, allow_nan=False)
    state.camera_model = data["settings"]["camera_model"]
    state.rows.clear()
    flags = outlier_flags(data['results'], data['settings'].get('shared_intrinsics', False))
    for index, entry in enumerate(data["results"]):
        row = state.rows.add()
        row.label = entry["label"]
        row.frame = entry.get("frame") or 0
        row.enabled = True
        row.source_path = entry.get('source_path', '')
        row.source_index = entry.get('source_index') if entry.get('source_index') is not None else -1
        row.thumbnail_rgb = entry.get('thumbnail_rgb', '')
        row.thumbnail_width, row.thumbnail_height = entry.get('thumbnail_size', [0, 0])
        high_uncertainty = any(entry.get(key) is not None and entry[key] > 20 for key in ('pitch_uncertainty_deg', 'roll_uncertainty_deg'))
        row.suspect = flags[index] or bool(entry.get('quality_flags')) or high_uncertainty
        notes = list(entry.get('quality_flags', []))
        if flags[index]:
            notes.append('Focal length differs from median')
        if high_uncertainty:
            notes.append('High orientation uncertainty')
        row.quality_note = '; '.join(notes)
        for field in ("focal_mm", "hfov_deg", "vfov_deg", "pitch_deg", "roll_deg", "k1", "k2"):
            setattr(row, field, entry[field])
        for field in ("focal_uncertainty_mm", "pitch_uncertainty_deg", "roll_uncertainty_deg"):
            setattr(row, field, entry.get(field) if entry.get(field) is not None else -1.0)
    set_list_index(state, 'active_index', 0)
    mode = "shared" if data['settings'].get('shared_intrinsics') else "independent"
    state.summary = f"{len(data['results'])} frame(s), {data['settings']['camera_model']}, {mode}"
    state.warning = "; ".join(data.get("warnings", []))
    cache = data.get('runtime', {}).get('cache', {})
    state.cache_info = (f"Reused: {cache.get('image_hits', 0)} image(s), {cache.get('field_hits', 0)} analysis result(s)"
                        if cache.get('enabled') else '')
    overlay.clear()


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"CLIP_EDITOR", "PREFERENCES"}:
                area.tag_redraw()


def request_redraw(_self, _context):
    redraw()


def set_list_index(state, attribute, value):
    """Populate/migrate results without moving the user's timeline."""
    global _suppress_selection
    _suppress_selection += 1
    try:
        setattr(state, attribute, value)
    finally:
        _suppress_selection -= 1


def display_list_selection(state, context):
    global _suppress_selection, _live_message
    request_redraw(state, context)
    if _suppress_selection or _job is not None or not context or not context.area or context.area.type != 'CLIP_EDITOR':
        return
    displayed = state_from(context)
    if not displayed or displayed.as_pointer() != state.as_pointer():
        return
    rows = state.rows
    index = state.active_index
    if not rows or index >= len(rows):
        return
    row = rows[index]
    _suppress_selection += 1
    try:
        if context.scene.camgeolab.mode == 'FOLDER':
            if not row.source_path:
                return
            clip = bpy.data.movieclips.load(row.source_path, check_existing=True)
            context.space_data.clip = clip
            set_display_frame(context, clip.frame_start)
        else:
            set_display_frame(context, row.frame)
    except (ValueError, RuntimeError, OSError, ReferenceError) as exc:
        _live_message = f'Could not display selected frame: {exc}'
        redraw()
    finally:
        _suppress_selection -= 1


def select_result(state, context):
    display_list_selection(state, context)



def stop_process(process):
    stop_process_tree(process)


def cancel_job():
    global _job, _live_message, _live_progress
    if _job:
        stop_process(_job["process"])
        _job["log_handle"].close()
        _job = None
        _live_message = "Cancelled; previous calibration retained"
        _live_progress = 0.0


@persistent
def before_load(_unused):
    cancel_job()
    overlay.clear()


@persistent
def after_undo(_unused):
    overlay.clear()


def poll_job():
    global _job, _live_message, _live_progress
    if _job is None:
        return None
    job = _job
    next_step = None
    try:
        path = job["folder"] / "status.json"
        if path.is_file():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
                _live_message = current["message"]
                _live_progress = current["progress"]
            except (OSError, ValueError):
                pass  # A transient read failure must never terminate a valid inference.
        code = job["process"].poll()
        if code is None:
            redraw()
            return .4
        job["log_handle"].close()
        task_logging.complete(importlib.import_module(PACKAGE),job,code,job['folder']/'process.log')
        output = job["folder"] / "output.json"
        data = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
        if code != 0 or "error" in data:
            raise ValueError(data.get("error", f"Process exited with code {code}; see log"))
        task_logging.result(importlib.import_module(PACKAGE),job['action'],data)
        if job["action"] == "calibrate":
            # The owning data-block is captured at launch, never the active UI clip.
            owner = job["owner"]
            state = owner.camgeolab if isinstance(owner, bpy.types.MovieClip) else owner.camgeolab.folder_results
            store_document(state, data)
            _live_message = f"Complete: {len(data['results'])} frame(s). Select a result to apply"
            if data['results'] and isinstance(owner, bpy.types.MovieClip):
                if signature(data['source']) == signature(clip_source(owner)):
                    set_display_frame(SimpleNamespace(scene=job['scene'], screen=None,
                                      window_manager=bpy.context.window_manager), data['results'][0]['frame'])
            if job.get("auto_apply") and isinstance(owner, bpy.types.MovieClip):
                try:
                    scene = job["scene"]
                    if scene.camera != job["camera"]:
                        raise ValueError("Scene camera changed during calibration; apply the result manually")
                    if signature(data["source"]) != signature(clip_source(owner)):
                        raise ValueError("Clip source settings changed; run a new calibration")
                    row = data["results"][0]
                    apply_result(SimpleNamespace(scene=scene), owner, row, job["apply_settings"],
                                 data["settings"]["camera_model"])
                    _live_message = f"Complete: {len(data['results'])} frame(s). Auto-applied frame {row['frame']}"
                except Exception as exc:
                    state.warning = "; ".join(filter(None, (state.warning, f"Automatic application skipped: {exc}")))
                    _live_message = f"Complete; automatic application skipped: {exc}"
            if job.get('auto_export'):
                try:
                    folder, outputs = export_results(state, job['export_settings'])
                    _live_message += f". Exported {len(outputs)} files"
                except Exception as exc:
                    state.warning = '; '.join(filter(None, (state.warning, f'Automatic export failed: {exc}')))
                    _live_message += f'. Export failed: {exc}'
            elapsed=(time.perf_counter()-job['pipeline_started'] if 'pipeline_started' in job
                     else time.monotonic()-job.get('started',time.monotonic()))
            saved=json.loads(state.document);saved['total_processing_seconds']=elapsed
            state.document=json.dumps(saved,ensure_ascii=False,allow_nan=False)
            task_logging.record(importlib.import_module(PACKAGE),'Calibration total',dict(total_processing_seconds=elapsed))
        else:
            prefs = preferences()
            prefs.diagnostics = json.dumps(data, ensure_ascii=False)
            _live_message = f"Ready: {data.get('gpu') or 'CPU'}"
            next_step = job.get('next_calibration')
        _live_progress = 1.0
    except Exception as exc:
        task_logging.error(importlib.import_module(PACKAGE),'Calibration task',exc)
        _live_message = f"Failed: {exc}"
        print("CamGeoLab:", _live_message)
        if job["process"].poll() is None:
            stop_process(job["process"])
        if not job["log_handle"].closed:
            job["log_handle"].close()
    _job = None
    if next_step:
        try:
            context = SimpleNamespace(scene=next_step['snapshot']['scene'], preferences=bpy.context.preferences)
            launch(context, next_step.get('action', 'calibrate'), next_step['payload'], next_step['owner'])
            _job.update(next_step['snapshot'])
        except Exception as exc:
            _live_message = f'Environment ready; calibration could not start: {exc}'
    cache_tools.request_refresh()
    redraw()
    return .4 if _job else None


def environment_ready(context, camera_model):
    prefs = preferences(context)
    root = Path(bpy.path.abspath(prefs.runtime_path))
    weights = 'pinhole' if camera_model == 'pinhole' else 'distorted'
    marker = root / 'geocalib_build.json'
    try:
        data = json.loads(marker.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            return False
        return (runtime_python(prefs).is_file()
                and data.get('commit') == UPSTREAM_COMMIT
                and data.get('identity') == identity(root, bootstrap_python(), prefs.cuda)
                and (root.parent / 'models/hub/geocalib' / (weights + '.tar')).is_file())
    except (OSError, ValueError):
        return False


def export_destination(props):
    raw = props.export_folder.strip() or '//'
    if raw.startswith('//') and not bpy.data.is_saved:
        raise ValueError('Save the .blend file or choose an absolute output folder')
    return str(Path(bpy.path.abspath(raw)).resolve())


def start_pipeline(context, payload, owner, action='calibrate'):
    if cache_tools.busy():raise ValueError('Wait for cache storage to finish')
    props = context.scene.camgeolab
    snapshot = {'scene': context.scene, 'camera': context.scene.camera, 'auto_apply': props.auto_apply,'pipeline_started':time.perf_counter(),
                'apply_settings': SimpleNamespace(**{key: getattr(props, key) for key in APPLY_FIELDS}),
                'auto_export': props.auto_export and action == 'calibrate'}
    if snapshot['auto_export']:
        if not (props.export_json or props.export_csv):
            raise ValueError('Select an available export format before running')
        snapshot['export_settings'] = SimpleNamespace(export_folder=export_destination(props),
            export_json=props.export_json, export_csv=props.export_csv)
    if not environment_ready(context,payload['camera_model']):
        raise ValueError('Install calibration packages before running')
    # Validate imports asynchronously; repair remains an explicit setup action.
    launch(context, 'check')
    _job['next_calibration'] = {'payload': payload, 'owner': owner, 'snapshot': snapshot, 'action': action}


def launch(context, action, payload=None, owner=None):
    global _job, _live_message, _live_progress
    if _job or cache_tools.busy():
        raise ValueError("A CamGeoLab task is already running")
    prefs = preferences(context)
    # Extensions code directories remain read-only, with all runtime data outside.
    root = Path(bpy.utils.extension_path_user(PACKAGE, path="jobs", create=True))
    folder = root / uuid.uuid4().hex
    folder.mkdir()
    common = {"action": action, "output": str(folder / "output.json"), "status": str(folder / "status.json"),
              "model_cache": str(Path(bpy.path.abspath(prefs.runtime_path)).parent / "models"),
              "cache_dir": str(Path(bpy.path.abspath(prefs.runtime_path)).parent / 'cache'),
              'device': context.scene.camgeolab.device,
              "use_cache": context.scene.camgeolab.use_cache}
    payload = {**common, **(payload or {})}
    if action == "setup":
        if not bpy.app.online_access:
            raise ValueError("Enable Allow Online Access in Blender Preferences before setup")
        diagnose = {**common, "action": "diagnose", "download_models": True}
        write_json(folder / "diagnose.json", diagnose)
        payload.update(runtime=bpy.path.abspath(prefs.runtime_path), cuda=prefs.cuda,
                       diagnose_job=str(folder / "diagnose.json"))
        command = [bootstrap_python(), str(HERE / "bootstrap.py")]
    else:
        python = runtime_python(prefs)
        if not python.is_file():
            raise ValueError("Set up the GeoCalib environment first")
        if action == "calibrate":
            weights = "pinhole" if payload["camera_model"] == "pinhole" else "distorted"
            if not (Path(common["model_cache"]) / "hub" / "geocalib" / (weights + ".tar")).is_file():
                raise ValueError("Model weights are missing. Run Setup / Download Models first")
        command = [str(python), str(HERE / "worker.py")]
    write_json(folder / "job.json", payload)
    handle = (folder / "process.log").open("w", encoding="utf-8")
    started=task_logging.begin(importlib.import_module(PACKAGE),action,payload,command+[str(folder/'job.json')])
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", TORCH_HOME=common["model_cache"])
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        process = subprocess.Popen(command + [str(folder / "job.json")], stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                                   start_new_session=os.name != 'nt')
    except Exception as exc:
        task_logging.error(importlib.import_module(PACKAGE),'Launch: '+action,exc)
        handle.close()
        raise
    settings = context.scene.camgeolab
    _job = {"process": process, "folder": folder, "owner": owner, "action": action, "log_handle": handle,'started':started,
            "scene": context.scene, "camera": context.scene.camera,
            "auto_apply": action == "calibrate" and settings.auto_apply,
            "apply_settings": SimpleNamespace(**{key: getattr(settings, key) for key in APPLY_FIELDS})}
    _live_message, _live_progress = "Starting...", 0.0
    if not bpy.app.timers.is_registered(poll_job):
        bpy.app.timers.register(poll_job, first_interval=.4)
    redraw()


class CAMGEOLAB_Preferences(AddonPreferences):
    bl_idname = PACKAGE
    runtime_path: StringProperty(name="Dedicated Environment", subtype="DIR_PATH", default=default_runtime(), description='Directory for the dedicated GeoCalib Python environment; models and caches are stored beside it')
    cuda: BoolProperty(name="Install CUDA Build (NVIDIA)", default=True, description='Prefer the NVIDIA CUDA build when a driver is detected; otherwise install CPU. Disable to always install the CPU build')
    diagnostics: StringProperty(default="")
    last_log: StringProperty(subtype="FILE_PATH")

    def draw(self, context):
        layout = self.layout
        layout.label(text=ui_text("GeoCalib runs in a dedicated Python environment outside Blender"))
        layout.prop(self, "runtime_path")
        cuda = layout.row()
        cuda.enabled = sys.platform != 'darwin'
        cuda.prop(self, "cuda")
        if sys.platform == 'darwin':
            layout.label(text=ui_text('macOS uses CPU processing'))
        draw_environment(layout)


class CAMGEOLAB_ResultRow(PropertyGroup):
    enabled: BoolProperty(name="Include", default=True, description="Include this frame in Recalculate Included Frames", update=request_redraw)
    label: StringProperty()
    source_path: StringProperty()
    source_index: IntProperty(default=-1)
    thumbnail_rgb: StringProperty()
    thumbnail_width: IntProperty()
    thumbnail_height: IntProperty()
    quality_note: StringProperty()
    quality_score: FloatProperty()
    suspect: BoolProperty(default=False)
    frame: IntProperty()
    focal_mm: FloatProperty()
    focal_uncertainty_mm: FloatProperty(default=-1)
    pitch_deg: FloatProperty()
    pitch_uncertainty_deg: FloatProperty(default=-1)
    roll_deg: FloatProperty()
    roll_uncertainty_deg: FloatProperty(default=-1)
    hfov_deg: FloatProperty()
    vfov_deg: FloatProperty()
    k1: FloatProperty()
    k2: FloatProperty()


class CAMGEOLAB_ResultState(PropertyGroup):
    document: StringProperty(options={"HIDDEN"})
    rows: CollectionProperty(type=CAMGEOLAB_ResultRow)
    active_index: IntProperty(default=0, min=0, update=select_result)
    summary: StringProperty()
    warning: StringProperty()
    camera_model: StringProperty()
    cache_info: StringProperty()


class CAMGEOLAB_Settings(PropertyGroup):
    mode: EnumProperty(name="Frames", items=[("AUTO", "Automatic Samples", "Evenly sample a clip range"),
                       ("CURRENT", "Current Frame", "Estimate the displayed frame"),
                       ("MARKERS", "Timeline Markers", "Estimate scene marker frames"),
                       ("CUSTOM", "Custom Frames", "Comma-separated frames and inclusive ranges"),
                       ("FOLDER", "Image Folder", "Analyze images without modifying a clip")], default="AUTO", description='Choose how images or clip frames are selected for calibration')
    range_mode: EnumProperty(name="Range", items=[("CLIP", "Full Clip", "Available source range"),
                            ("SCENE", "Scene Range", "Scene range intersected with clip"),
                            ("CUSTOM", "Custom Range", "Custom scene frame range intersected with clip")], description='Choose the frame range used for automatic sampling')
    sample_count: IntProperty(name="Samples", default=5, min=1, max=100, description='Number of frames to estimate across the selected range; capped by available frames')
    include_endpoints: BoolProperty(name='Include Start / End',default=False,
        description='Always include the first and last frames of the automatic sampling range, even if their image quality is poor')
    range_start: IntProperty(name="Start", default=1, description='First scene frame in the custom sampling range')
    range_end: IntProperty(name="End", default=250, description='Last scene frame in the custom sampling range, inclusive')
    frames: StringProperty(name="Frames", default="1, 10, 20", description='Scene frame numbers and inclusive ranges, for example 1, 10, 20-25')
    folder: StringProperty(name="Images", subtype="DIR_PATH", description='Folder of still images to analyze; results belong to this scene')
    camera_model: EnumProperty(name="Camera Model", items=[("pinhole", "Pinhole", "No lens distortion"),
                              ("simple_radial", "Simple Radial", "One radial coefficient"),
                              ("radial", "Radial", "Two radial coefficients"),
                              ("simple_divisional", "Simple Divisional", "One division coefficient")], default="simple_radial", description='Choose the lens model; Simple Radial estimates one distortion coefficient, while Pinhole estimates none')
    shared_intrinsics: BoolProperty(name="Shared Lens", default=True, description="Jointly estimate one lens from all sampled frames; disable for zooms or unrelated images")
    use_clip_sensor: BoolProperty(name="Use Clip Sensor Width", default=True, description='Use the sensor width from the current clip tracking camera when converting focal length to millimeters')
    sensor_width: FloatProperty(name="Sensor Width (mm)", default=36, min=1, max=100, description='Physical sensor width used to convert focal length from pixels to millimeters; does not change the estimated pixel focal length')
    manual_focal: BoolProperty(name="Known Focal Length", description='Fix the focal length to a known value instead of estimating it')
    focal_mm: FloatProperty(name="Focal Length (mm)", default=35, min=1, max=1000, description='Known focal length in millimeters, using the selected sensor width')
    manual_gravity: BoolProperty(name="Known Pitch / Roll", description='Fix pitch and roll to known values instead of estimating them')
    pitch: FloatProperty(name="Pitch (degrees)", default=0, min=-89.9, max=89.9, description='Known camera pitch in degrees, in the GeoCalib convention')
    roll: FloatProperty(name="Roll (degrees)", default=0, min=-180, max=180, description='Known camera roll in degrees, in the GeoCalib convention')
    device: EnumProperty(name="Device", items=[("AUTO", "Auto", "Use CUDA when available"), ("CUDA", "CUDA", "Require NVIDIA CUDA"), ("CPU", "CPU", "Use CPU")], description='Choose automatic GPU selection, NVIDIA CUDA, or CPU processing')
    max_edge: IntProperty(name="Working Long Edge", default=1024, min=320, max=2048, description="Limit image size to control memory; values are converted back to source pixels")
    quality_sampling: BoolProperty(name='Avoid Poor Frames', default=True,
                                   description='Inspect extra candidates and prefer detailed frames away from black frames and possible cuts')
    use_cache: BoolProperty(name='Reuse Analysis Cache', default=True,
                           description='Reuse matching cached images and neural analysis, then solve with the current settings; missing or incompatible cache data is computed automatically. Disable to run fresh analysis')
    auto_export: BoolProperty(name='Export After Calibration', default=False, description='Write the enabled result formats to the output folder after successful calibration')
    auto_apply: BoolProperty(name="Apply After Calibration", default=True,
                            description="Apply the first result to the tracking camera, scene camera and clip display after calibration")
    apply_lens: BoolProperty(name="Focal Length", default=True, description='Apply the estimated focal length and sensor width to the clip and scene camera; reset the principal point and camera shift to the image center')
    apply_distortion: BoolProperty(name="Tracking Lens Distortion", default=True, description='Apply estimated distortion and enable undistorted display; reset the Clip principal point and scene camera shift to the image center; unavailable for Pinhole')
    apply_pose: BoolProperty(name="Pitch / Roll", default=True, description="Apply selected frame's gravity while preserving camera heading; no location or yaw estimation")
    setup_background: BoolProperty(name="Clip Background", default=True, description='Add or update the clip as a camera background with Fit framing, full opacity and back display; enable undistortion when distortion is applied')
    set_resolution: BoolProperty(name="Render Resolution", default=True, description='Set render dimensions to the source image size, with square pixels and 100 percent scale')
    apply_camera_position: BoolProperty(name="Set Camera Position", default=False,
                                       description="Set a manual world-space camera position; this is not estimated by GeoCalib")
    camera_height: FloatProperty(name="Camera Height (Z, m)", default=1.7, description='Manual camera Z position in world units; not an estimated height')
    subject_distance: FloatProperty(name="Subject Distance (-Y, m)", default=5.0, description='Manual camera distance along negative world Y; not an estimated subject distance')
    export_folder: StringProperty(name="Output", subtype="DIR_PATH", description='Folder for result files; an empty value uses the saved blend file directory')
    export_json: BoolProperty(name="JSON", default=True, description='Export calibration results and metadata as JSON, which can be imported again')
    export_csv: BoolProperty(name="CSV", default=True, description='Export a table of per-frame calibration values as CSV; CSV cannot be imported')
    folder_results: PointerProperty(type=CAMGEOLAB_ResultState)
    show_overlay: BoolProperty(name='Show Calibration Overlay', default=True, update=request_redraw, description='Draw the horizon and up vectors for the displayed calibrated frame, following the undistorted display')
    overlay_horizon: BoolProperty(name='Horizon', default=True, update=request_redraw, description='Draw the estimated horizon in the Clip Editor')
    overlay_up: BoolProperty(name='Up Vectors', default=True, update=request_redraw, description='Draw projected world-up directions across the image')
    overlay_density: IntProperty(name='Vector Density', default=10, min=4, max=24, update=request_redraw, description='Number of up-vector samples along each image axis')
    overlay_opacity: FloatProperty(name='Opacity', default=.85, min=0, max=1, update=request_redraw, description='Opacity of the calibration overlay lines')
    overlay_width: FloatProperty(name='Line Width', default=1.5, min=.5, max=5, update=request_redraw, description='Width of the calibration overlay lines in pixels')
    horizon_color: FloatVectorProperty(name='Horizon Color', subtype='COLOR', default=(1, .55, .08), min=0, max=1, update=request_redraw, description='Color of the estimated horizon')
    up_color: FloatVectorProperty(name='Up Color', subtype='COLOR', default=(.3, 1, .55), min=0, max=1, update=request_redraw, description='Color of the projected up vectors')
    show_graph: BoolProperty(name='Show Result Graph', default=False, update=request_redraw, description='Plot per-frame calibration values and highlight the selected result and flagged frames')
    graph_value: EnumProperty(name='Graph', items=[('focal_mm', 'Focal Length', 'Plot focal length in millimeters'), ('pitch_deg', 'Pitch', 'Plot camera pitch in degrees'), ('roll_deg', 'Roll', 'Plot camera roll in degrees')], update=request_redraw, description='Calibration value to plot across the result frames')


class CAMGEOLAB_OT_environment(Operator):
    bl_description = 'Prepare the dedicated environment and model weights, or check the installed runtime'
    bl_idname = "camgeolab.environment"
    bl_label = "GeoCalib Environment"
    action: EnumProperty(items=[("setup", "Setup / Download Models", "Create the runtime and download the GeoCalib weights"), ("diagnose", "Check Environment", "Check PyTorch, device availability and model loading")])

    def execute(self, context):
        try:
            if scene_tools.busy():
                raise ValueError('A CamGeoLab task is already running')
            launch(context, self.action, {'repair': self.action == 'setup'})
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, ui_text(str(exc)))
            return {"CANCELLED"}


class CAMGEOLAB_OT_cancel(Operator):
    bl_description = 'Stop the running task and retain the previous calibration results'
    bl_idname = "camgeolab.cancel"
    bl_label = "Cancel Task"

    def execute(self, context):
        cancel_job()
        redraw()
        return {"FINISHED"}


class CAMGEOLAB_OT_log(Operator):
    bl_description = 'Open the log from the most recently started task'
    bl_idname = "camgeolab.open_log"
    bl_label = "Open Last Log"

    def execute(self, context):
        path = preferences(context).last_log
        if path and Path(path).is_file():
            bpy.ops.wm.path_open(filepath=path)
            return {"FINISHED"}
        return {"CANCELLED"}


class CAMGEOLAB_OT_calibrate(Operator):
    bl_description = 'Analyze the selected source frames with the current settings; reuse compatible cache data when enabled'
    bl_idname = "camgeolab.calibrate"
    bl_label = "Run / Recalculate"
    refit: BoolProperty(default=False, options={"HIDDEN"})

    @classmethod
    def poll(cls,context):
        if _job or scene_tools.busy() or cache_tools.busy():return False
        props=context.scene.camgeolab
        if props.mode=='FOLDER':
            if not props.folder:return False
            try:return any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in Path(bpy.path.abspath(props.folder)).iterdir())
            except OSError:return False
        clip=clip_from(context)
        return bool(clip and clip.size[0]>0 and clip.size[1]>0)

    @classmethod
    def description(cls, context, properties):
        message = ('Recalculate only checked result frames with the current settings; reuse compatible analysis cache when enabled'
                   if properties.refit else cls.bl_description)
        return bpy.app.translations.pgettext_tip(message)

    def execute(self, context):
        try:
            if scene_tools.busy():
                raise ValueError('A CamGeoLab task is already running')
            props = context.scene.camgeolab
            owner = context.scene if props.mode == "FOLDER" else clip_from(context)
            if self.refit:
                state = state_from(context)
                document = document_for(state)
                source = document["source"]
                if props.mode != "FOLDER" and signature(source) != signature(clip_source(owner)):
                    raise ValueError("Clip source settings changed; run a new calibration")
                entries = [{k: r[k] for k in ("label", "frame", "source_index")} | ({"path": r["source_path"]} if source["type"] == "FOLDER" else {})
                           | {k: r[k] for k in ('quality_flags', 'quality_score', 'brightness', 'sharpness') if k in r}
                           for i, r in enumerate(document["results"]) if state.rows[i].enabled]
                if not entries:
                    raise ValueError("Include at least one result frame")
            else:
                source, entries = selected_entries(context)
            sensor = owner.tracking.camera.sensor_width if props.use_clip_sensor and props.mode != "FOLDER" else props.sensor_width
            settings = {"camera_model": props.camera_model, "sensor_width_mm": sensor,
                        "shared_intrinsics": props.shared_intrinsics, "max_edge": props.max_edge,
                        "manual_focal_mm": props.focal_mm if props.manual_focal else None,
                        "manual_pitch_deg": props.pitch if props.manual_gravity else None,
                        "manual_roll_deg": props.roll if props.manual_gravity else None}
            quality_sampling = props.mode == 'AUTO' and props.quality_sampling and not self.refit
            payload = {**settings, "source": source, "entries": entries, "device": props.device,
                       'quality_sampling': quality_sampling, 'sample_count': props.sample_count,
                       'include_endpoints':props.mode=='AUTO' and props.include_endpoints and not self.refit}
            start_pipeline(context, payload, owner)
            return {"FINISHED"}
        except Exception as exc:
            task_logging.error(importlib.import_module(PACKAGE),'Calibration request',exc)
            self.report({"ERROR"}, ui_text(str(exc)))
            return {"CANCELLED"}


class CAMGEOLAB_OT_copy_clip_focal(Operator):
    bl_idname='camgeolab.copy_clip_focal'
    bl_label='Copy Clip Focal Length'
    bl_description='Copy the current clip focal length using the selected sensor width; later clip edits do not overwrite this known value'
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        clip=clip_from(context)
        return not _job and not scene_tools.busy() and context.scene.camgeolab.mode!='FOLDER' and bool(clip and clip.size[0]>0)

    def execute(self,context):
        props=context.scene.camgeolab;clip=clip_from(context)
        sensor=clip.tracking.camera.sensor_width if props.use_clip_sensor else props.sensor_width
        focal=clip.tracking.camera.focal_length_pixels*sensor/clip.size[0]
        if not math.isfinite(focal) or not 1<=focal<=1000:
            self.report({'ERROR'},ui_text('Clip focal length is outside the supported known-value range'));return {'CANCELLED'}
        props.focal_mm=focal;props.manual_focal=True
        redraw();return {'FINISHED'}


def camera_world_rotation(camera, row):
    forward = camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    heading = math.atan2(-forward.x, forward.y) if math.hypot(forward.x, forward.y) > 1e-6 else 0.0
    return (Matrix.Rotation(heading, 4, "Z") @ Matrix.Rotation(math.pi / 2 + math.radians(row["pitch_deg"]), 4, "X")
            @ Matrix.Rotation(-math.radians(row["roll_deg"]), 4, "Z"))


def enable_clip_undistorted(clip):
    """Enable undistortion for this clip, including inactive editor spaces."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "CLIP_EDITOR" and space.clip == clip:
                    space.clip_user.use_render_undistorted = True
                    area.tag_redraw()


def apply_result(context, clip, row, settings, camera_model):
    props = settings
    apply_distortion = uses_distortion(props, camera_model)
    if context.scene.camera and context.scene.camera.data.type!='PERSP':
        raise ValueError('A perspective scene camera is required')
    if (props.apply_pose or props.apply_camera_position) and context.scene.camera and any(not c.mute for c in context.scene.camera.constraints):
        raise ValueError("Camera has active constraints; disable Pitch / Roll and Set Camera Position or mute the constraints first")
    if props.apply_lens or apply_distortion:
        if not (math.isclose(row["fx"], row["fy"], rel_tol=2e-3)):
            raise ValueError("Estimated pixels are not square; this lens cannot be applied directly")
    division = None
    if apply_distortion and camera_model == "simple_divisional":
        division = division_to_nuke_k1(row)
    if apply_distortion and not props.apply_lens:
        if not math.isclose(clip.tracking.camera.focal_length_pixels, row["fx"], rel_tol=1e-4):
            raise ValueError("Enable Focal Length when applying distortion at a different focal length")
    scene = context.scene
    if scene.camera is None and (props.apply_lens or props.apply_pose or props.setup_background or props.apply_camera_position):
        camera = bpy.data.objects.new("CamGeoLab Camera", bpy.data.cameras.new("CamGeoLab Camera"))
        scene.collection.objects.link(camera)
        scene.camera = camera
    camera = scene.camera
    tracking = clip.tracking.camera
    # Every applied GeoCalib result assumes a centered optical center, including
    # Pinhole and application with focal/distortion options disabled.
    tracking.principal_point = (0, 0)
    if camera:
        camera.data.shift_x = camera.data.shift_y = 0
    if props.apply_lens:
        tracking.sensor_width = row["sensor_width_mm"]
        tracking.focal_length_pixels = row["fx"]
        if camera:
            camera.data.sensor_fit = "HORIZONTAL"
            camera.data.sensor_width = row["sensor_width_mm"]
            camera.data.lens = row["focal_mm"]
    if apply_distortion:
        if camera_model == "simple_divisional":
            tracking.distortion_model = "NUKE"
            tracking.nuke_k1, tracking.nuke_k2 = division, 0
            for name in ('nuke_p1', 'nuke_p2'):
                if hasattr(tracking, name):
                    setattr(tracking, name, 0)
        else:
            tracking.distortion_model = "POLYNOMIAL"
            tracking.k1, tracking.k2, tracking.k3 = row["k1"], row["k2"], 0
        enable_clip_undistorted(clip)
    if camera and props.apply_pose:
        loc, _rot, scale = camera.matrix_world.decompose()
        rotation = camera_world_rotation(camera, row).to_quaternion()
        camera.matrix_world = Matrix.LocRotScale(loc, rotation, scale)
    if camera and props.apply_camera_position:
        transform = camera.matrix_world.copy()
        transform.translation = (0, -props.subject_distance, props.camera_height)
        camera.matrix_world = transform
    if props.set_resolution:
        scene.render.resolution_x, scene.render.resolution_y = row["width"], row["height"]
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    if camera and props.setup_background:
        data = camera.data
        data.show_background_images = True
        backgrounds = [b for b in data.background_images if b.source == "MOVIE_CLIP" and b.clip == clip]
        if not backgrounds:
            bg = data.background_images.new()
            bg.source, bg.clip = "MOVIE_CLIP", clip
            backgrounds.append(bg)
        for bg in backgrounds:
            bg.use_camera_clip = False
            bg.show_background_image = True
            bg.alpha = 1.0
            bg.display_depth = "BACK"
            bg.frame_method = "FIT"
            bg.clip_user.frame_current = row["frame"]
            # Models without an estimated distortion preserve the existing display state.
            if apply_distortion:
                bg.clip_user.use_render_undistorted = True
    if hasattr(scene, 'camgeolab_scene'):
        if clip is not None:
            scene.camgeolab_scene.source_type='CLIP'
            scene.camgeolab_scene.clip=clip
        elif scene.camgeolab_scene.source_type!='IMAGE':scene.camgeolab_scene.clip=None


class CAMGEOLAB_OT_import(Operator, ImportHelper):
    bl_description = 'Load previously exported JSON results for the matching clip or image folder without running inference'
    bl_idname = "camgeolab.import_results"
    bl_label = "Import Results JSON"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        try:
            path = Path(self.filepath)
            document = check_document(json.loads(path.read_text(encoding="utf-8")))
            props = context.scene.camgeolab
            if document["source"]["type"] == "FOLDER":
                props.mode = "FOLDER"
                props.folder = document["source"]["path"]
            else:
                clip = clip_from(context)
                if not clip or signature(document["source"]) != signature(clip_source(clip)):
                    raise ValueError("Open the matching clip with the original frame start and offset before importing")
                props.mode = "CUSTOM"
                props.frames = ", ".join(str(r["frame"]) for r in document["results"])
            store_document(state_from(context), document)
            self.report({"INFO"}, ui_text(f"Imported {len(document['results'])} results"))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, ui_text(str(exc)))
            return {"CANCELLED"}


class CAMGEOLAB_OT_apply(Operator):
    bl_description = 'Apply the selected calibration result using Apply Options; always reset the Clip principal point and scene camera shift to the image center'
    bl_idname = "camgeolab.apply"
    bl_label = "Apply Selected Result"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls,context):
        clip=clip_from(context);state=state_from(context)
        return not _job and not scene_tools.busy() and bool(clip and state and state.rows and context.scene.camgeolab.mode!='FOLDER')

    def execute(self, context):
        try:
            clip = clip_from(context)
            state = state_from(context)
            data = document_for(state)
            if not clip or data["source"]["type"] == "FOLDER":
                raise ValueError("Folder results cannot be applied to a clip")
            if signature(data["source"]) != signature(clip_source(clip)):
                raise ValueError("Clip source settings changed; run a new calibration")
            row = data["results"][state.active_index]
            apply_result(context, clip, row, context.scene.camgeolab, data["settings"]["camera_model"])
            self.report({"INFO"}, ui_text(f"Applied frame {row['frame']} to clip and scene camera"))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, ui_text(str(exc)))
            return {"CANCELLED"}


class CAMGEOLAB_OT_jump(Operator):
    bl_idname = "camgeolab.jump"
    bl_label = "Go to Selected Frame"
    bl_description = 'Move the scene and Clip Editor display to the selected calibration frame'

    def execute(self, context):
        state = state_from(context)
        if not state or not state.rows or state.active_index >= len(state.rows):
            return {'CANCELLED'}
        set_display_frame(context, state.rows[state.active_index].frame)
        return {"FINISHED"}


def set_display_frame(context, frame):
    scene = context.scene
    scene.frame_set(frame)
    frame = scene.frame_current
    # frame_set evaluates animation but doesn't send the normal UI frame notifier.
    scene.frame_current = frame
    screens = {window.screen.as_pointer(): window.screen for window in context.window_manager.windows if window.scene == scene}
    if context.screen:
        screens[context.screen.as_pointer()] = context.screen
    for screen in screens.values():
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'CLIP_EDITOR':
                    space.clip_user.frame_current = frame
            area.tag_redraw()
    if scene.camera:
        for bg in scene.camera.data.background_images:
            if bg.source == 'MOVIE_CLIP':
                bg.clip_user.frame_current = frame


class CAMGEOLAB_OT_view_image(Operator):
    bl_description = 'Open the selected folder image in the Clip Editor without applying camera settings'
    bl_idname = 'camgeolab.view_image'
    bl_label = 'View Selected Image'

    def execute(self, context):
        try:
            state = state_from(context)
            row = document_for(state)['results'][state.active_index]
            clip = bpy.data.movieclips.load(row['source_path'], check_existing=True)
            context.space_data.clip = clip
            set_display_frame(context, clip.frame_start)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, ui_text(str(exc)))
            return {'CANCELLED'}


class CAMGEOLAB_OT_exclude_flagged(Operator):
    bl_description = 'Uncheck flagged result frames; recalculate included frames to update the solve'
    bl_idname = 'camgeolab.exclude_flagged'
    bl_label = 'Exclude Flagged Frames'

    def execute(self, context):
        state = state_from(context)
        for row in state.rows:
            if row.suspect:
                row.enabled = False
        return {'FINISHED'}


def export_results(state, props):
    data = copy.deepcopy(document_for(state))
    if not (props.export_json or props.export_csv):
        raise ValueError('Select JSON or CSV')
    folder = Path(export_destination(props))
    folder.mkdir(parents=True, exist_ok=True)
    base = bpy.path.clean_name(Path(data['source']['path']).stem) + '_geocalib'
    outputs = []
    for i, row in enumerate(data['results']):
        row.pop('visualization_png', None)
        row.pop('visualization_file', None)
        row.pop('thumbnail_rgb', None)
        row.pop('thumbnail_size', None)
    if props.export_json:
        write_json(folder / (base + '.json'), data)
        outputs.append(base + '.json')
    if props.export_csv:
        export_csv(folder / (base + '.csv'), data)
        outputs.append(base + '.csv')
    return folder, outputs


class CAMGEOLAB_OT_export(Operator):
    bl_description = 'Write the current stored results in the enabled JSON and CSV formats'
    bl_idname = "camgeolab.export"
    bl_label = "Export Results"

    def execute(self, context):
        try:
            folder, outputs = export_results(state_from(context), context.scene.camgeolab)
            self.report({"INFO"}, ui_text(f"Exported {len(outputs)} files to {folder}"))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, ui_text(str(exc)))
            return {"CANCELLED"}


class CAMGEOLAB_UL_results(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        if item.suspect:
            row.label(text=ui_text(''), icon='ERROR')
        icon = overlay.thumbnail_icon(item)
        if icon:
            row.label(text=ui_text(''), icon_value=icon)
        row.label(text=ui_text(item.label))
        row.label(text=ui_text(f"{item.focal_mm:.2f} mm"))
        row.label(text=ui_text(f"P {item.pitch_deg:.1f} / R {item.roll_deg:.1f}"))


def draw_environment(layout):
    prefs = preferences()
    row = layout.row(align=True)
    row.enabled = _job is None
    op = row.operator("camgeolab.environment", text="Setup / Download Models", icon="IMPORT")
    op.action = "setup"
    op = row.operator("camgeolab.environment", text="Check", icon="CHECKMARK")
    op.action = "diagnose"
    if prefs.diagnostics:
        try:
            diag = json.loads(prefs.diagnostics)
            layout.label(text=ui_text(diag.get("gpu") or "CPU"), icon="CHECKMARK")
            layout.label(text=ui_text(f"PyTorch {diag['torch']}"))
        except (ValueError, KeyError):
            pass
    layout.operator("camgeolab.open_log", icon="TEXT")
    if _live_message:
        for line in [ui_text(_live_message)[i:i + 65] for i in range(0, len(ui_text(_live_message)), 65)][:4]:
            layout.label(text=ui_text(line))
    if _job:
        layout.progress(factor=_live_progress, type="BAR", text="CamGeoLab")
        layout.operator("camgeolab.cancel", icon="CANCEL")


def plus_minus(value, uncertainty, suffix=""):
    return f"{value:.2f} ± {uncertainty:.2f}{suffix}" if uncertainty >= 0 else f"{value:.2f}{suffix} (uncertainty N/A)"


class CAMGEOLAB_PT_main(Panel):
    bl_label = "Calibration"
    bl_idname = "CAMGEOLAB_PT_main"
    bl_space_type = "CLIP_EDITOR"
    bl_region_type = "TOOLS"
    bl_category = "CamGeoLab"

    def draw_header_preset(self,context):
        self.layout.enabled=_job is None and not scene_tools.busy()
        self.layout.emboss='NONE'
        self.layout.popover(panel='CAMGEOLAB_PT_presets',icon='PRESET',text='')

    def draw(self, context):
        self.layout.enabled = not scene_tools.busy()
        self.draw_workflow(context)
        layout = self.layout
        output = layout.box()
        header, body = output.panel("geocalib_result_io", default_closed=True)
        header.label(text=ui_text("Export / Import"), icon="FILE_FOLDER")
        if body:
            body.enabled = _job is None
            props = context.scene.camgeolab
            body.prop(props, "export_folder")
            formats = body.row(align=True)
            formats.prop(props, "export_json")
            formats.prop(props, "export_csv")
            automatic = body.row()
            automatic.enabled = props.export_json or props.export_csv
            automatic.prop(props, "auto_export")
            state = state_from(context)
            export = body.row()
            export.enabled = bool(state and state.rows) and (props.export_json or props.export_csv)
            export.operator("camgeolab.export", icon="EXPORT")
            body.operator("camgeolab.import_results", icon="IMPORT")
        setup = layout
        header, body = setup.panel("geocalib_environment", default_closed=True)
        header.label(text=ui_text("Environment"), icon="PREFERENCES")
        if body:
            draw_environment(body)
        cache_tools.draw(layout)

    def draw_workflow(self, context):
        layout = self.layout
        props = context.scene.camgeolab
        packages_ready=environment_ready(context,props.camera_model)
        if not packages_ready:
            setup=layout.box()
            setup.enabled=_job is None and not scene_tools.busy()
            setup.label(text=ui_text('Install calibration packages before running'),icon='INFO')
            setup.operator('camgeolab.environment',text=ui_text('Setup / Download Models'),icon='IMPORT').action='setup'
        run = layout.row()
        run.enabled = CAMGEOLAB_OT_calibrate.poll(context) and packages_ready
        run.scale_y = 1.4
        run.operator("camgeolab.calibrate", icon="PLAY")
        if _live_message:
            layout.label(text=ui_text(_live_message)[:65])
        if _job:
            layout.progress(factor=_live_progress, type="BAR", text="CamGeoLab")
            layout.operator("camgeolab.cancel", icon="CANCEL")
        controls = layout.column()
        controls.enabled = _job is None and not scene_tools.busy()
        box = controls.box()
        box.prop(props, "mode")
        if props.mode == "AUTO":
            samples=box.row(align=True);samples.prop(props,'sample_count');samples.prop(props,'include_endpoints')
            box.prop(props, "range_mode")
            box.prop(props, 'quality_sampling')
            if props.range_mode == "CUSTOM":
                row = box.row(align=True)
                row.prop(props, "range_start")
                row.prop(props, "range_end")
        elif props.mode == "CUSTOM":
            box.prop(props, "frames")
        elif props.mode == "FOLDER":
            box.prop(props, "folder")
        entries = []
        try:
            _source, entries = selected_entries(context)
            box.label(text=ui_text(f"{min(props.sample_count, len(entries))} samples from {len(entries)} candidates" if props.mode == 'AUTO' and props.quality_sampling else f"{len(entries)} image(s)"))
            if props.mode != "FOLDER":
                box.label(text=ui_text(", ".join(e["label"] for e in entries)[:100]))
        except Exception as exc:
            box.label(text=ui_text(str(exc))[:90], icon="INFO")
            if not clip_from(context) and props.mode != "FOLDER":
                box.label(text=ui_text("Or select Image Folder mode"), icon="IMAGE_DATA")
        box = controls.box()
        box.prop(props, "camera_model")
        draw_model_details(box, props.camera_model, props)
        shared = box.row()
        shared.enabled = len(entries) > 1 and not (props.manual_focal or props.manual_gravity)
        shared.prop(props, "shared_intrinsics")
        if props.manual_focal or props.manual_gravity:
            box.label(text=ui_text("Known values use independent estimation"), icon="INFO")
        elif len(entries) <= 1:
            box.label(text=ui_text("Shared Lens needs multiple images"), icon="INFO")
        elif props.shared_intrinsics:
            box.label(text=ui_text("Use a fixed lens; disable for zooms"), icon="INFO")
        clip = clip_from(context)
        header, body = box.panel("geocalib_advanced", default_closed=True)
        header.label(text=ui_text("Known Values / Processing"))
        if body:
            if props.mode!='FOLDER':body.prop(props,'use_clip_sensor')
            if props.mode=='FOLDER' or not props.use_clip_sensor:body.prop(props,'sensor_width')
            elif clip:body.label(text=ui_text(f'Sensor width: {clip.tracking.camera.sensor_width:.2f} mm'))
            body.prop(props, "manual_focal")
            if props.manual_focal:
                focal=body.row(align=True);focal.prop(props,'focal_mm')
                if props.mode!='FOLDER':focal.operator('camgeolab.copy_clip_focal',text='',icon='EYEDROPPER')
                if props.mode!='FOLDER' and scene_tools.lens_mismatch(context,clip):
                    body.label(text=ui_text('Clip and scene camera lenses differ'),icon='INFO')
            body.prop(props, "manual_gravity")
            if props.manual_gravity:
                body.prop(props, "pitch")
                body.prop(props, "roll")
            body.prop(props, "device")
            body.prop(props, "max_edge")
            body.prop(props, 'use_cache')
        if props.mode != "FOLDER":
            box = controls.box()
            box.prop(props, "auto_apply")
            header,options=box.panel('geocalib_apply_options',default_closed=True)
            header.label(text=ui_text('Apply Options'))
            if options:
                options.enabled=props.auto_apply
                draw_apply_settings(options,props,props.camera_model)
        state = state_from(context)
        if not state or not state.rows:
            return
        box = controls.box()
        box.label(text=ui_text(state.summary))
        total=json.loads(state.document).get('total_processing_seconds')
        if total is not None:box.label(text=ui_text('Total Processing Time')+f': {total:.2f} s')
        box.template_list("CAMGEOLAB_UL_results", "", state, "rows", state, "active_index", rows=min(5, max(2, len(state.rows))))
        if state.active_index >= len(state.rows):
            return
        row = state.rows[state.active_index]
        col = box.column(align=True)
        if state.cache_info:
            col.label(text=ui_text(state.cache_info))
        col.label(text=ui_text("Focal: " + plus_minus(row.focal_mm, row.focal_uncertainty_mm, " mm")))
        col.label(text=ui_text(f"FoV H {row.hfov_deg:.2f}° / V {row.vfov_deg:.2f}°"))
        col.label(text=ui_text("Pitch: " + plus_minus(row.pitch_deg, row.pitch_uncertainty_deg, "°")))
        col.label(text=ui_text("Roll: " + plus_minus(row.roll_deg, row.roll_uncertainty_deg, "°")))
        result_model = state.camera_model
        coefficients = MODEL_DETAILS.get(result_model, ("", (), ""))[1]
        if coefficients:
            col.label(text=ui_text(" / ".join(f"{key} {getattr(row, key):.6f}" for key in coefficients)))
        else:
            col.label(text=ui_text("Distortion: not estimated"))
        if len(state.rows) > 1:
            values = [r.focal_mm for r in state.rows]
            col.label(text=ui_text(f"Focal range: {min(values):.2f}–{max(values):.2f} mm"))
        if state.warning:
            header, body = col.panel("geocalib_result_warnings", default_closed=True)
            header.label(text=ui_text("Result Notes"), icon="INFO")
            if body:
                for warning in state.warning.split("; "):
                    warning = ui_text(warning)
                    for start in range(0, len(warning), 55):
                        body.label(text=ui_text(warning[start:start + 55]))
        thumb = overlay.thumbnail_icon(row)
        if thumb:
            box.template_icon(icon_value=thumb, scale=5)
        if row.quality_note:
            box.label(text=ui_text(row.quality_note)[:65], icon='INFO')
        if any(r.suspect for r in state.rows):
            box.operator('camgeolab.exclude_flagged', icon='FILTER')
        if props.mode == "FOLDER":
            box.operator('camgeolab.view_image', icon='IMAGE_DATA')
        display = controls.box()
        display.prop(props, 'show_overlay')
        if clip_from(context):
            undistorted = display.row()
            undistorted.enabled = result_model != 'pinhole'
            undistorted.prop(context.space_data.clip_user, 'use_render_undistorted', text='Undistorted')
        opts = display.column()
        opts.enabled = props.show_overlay
        flags = opts.row(align=True)
        flags.prop(props, 'overlay_horizon')
        flags.prop(props, 'overlay_up')
        header, body = opts.panel('geocalib_overlay_style', default_closed=True)
        header.label(text=ui_text('Overlay Style'))
        if body:
            for name in ('overlay_opacity', 'overlay_width'):
                body.prop(props, name)
            horizon = body.row()
            horizon.enabled = props.overlay_horizon
            horizon.prop(props, 'horizon_color')
            up = body.column()
            up.enabled = props.overlay_up
            up.prop(props, 'up_color')
            up.prop(props, 'overlay_density')
        display.prop(props, 'show_graph')
        if props.show_graph:
            display.prop(props, 'graph_value')
            if state.camera_model and 'shared' in state.summary and 'independent' not in state.summary:
                display.label(text=ui_text('Shared focal is a common value'), icon='INFO')
        op = box.operator("camgeolab.calibrate", text="Recalculate Included Frames", icon="FILE_REFRESH")
        op.refit = True
        if any(not r.enabled for r in state.rows):
            box.label(text=ui_text("Exclusions take effect after re-estimation"), icon="INFO")
        if props.mode != "FOLDER":
            box = controls.box()
            box.label(text=ui_text("Apply Selected Result"), icon="CAMERA_DATA")
            box.label(text=ui_text("Result model: " + MODEL_DETAILS.get(result_model, (result_model,))[0]))
            header, body = box.panel("geocalib_result_apply_options", default_closed=True)
            header.label(text=ui_text("Apply Options"))
            if body:
                draw_apply_settings(body, props, result_model)
            box.operator("camgeolab.apply", icon="CHECKMARK")


def draw_model_details(layout, model, props):
    _name, coefficients, description = MODEL_DETAILS[model]
    estimated = ([] if props.manual_focal else ["focal"])
    if not props.manual_gravity:
        estimated.extend(("pitch", "roll"))
    estimated.extend(coefficients)
    layout.label(text=ui_text("Estimates: " + (", ".join(estimated) or "none (known values)")))
    layout.label(text=ui_text(description))
    if model == "simple_divisional":
        layout.label(text=ui_text("Blender distortion model: Nuke"))


def draw_apply_settings(layout, props, camera_model):
    layout.prop(props, "apply_lens")
    distortion = layout.row()
    distortion.enabled = camera_model != "pinhole"
    distortion.prop(props, "apply_distortion")
    if camera_model == "pinhole":
        layout.label(text=ui_text("Existing distortion is retained"), icon="INFO")
    layout.prop(props, "apply_pose")
    layout.prop(props, "setup_background")
    layout.prop(props, "set_resolution")
    layout.prop(props, "apply_camera_position")
    if props.apply_camera_position:
        layout.prop(props, "camera_height")
        layout.prop(props, "subject_distance")


CLASSES = (CAMGEOLAB_Preferences, CAMGEOLAB_ResultRow, CAMGEOLAB_ResultState, CAMGEOLAB_Settings,
           CAMGEOLAB_OT_environment, CAMGEOLAB_OT_cancel, CAMGEOLAB_OT_log, CAMGEOLAB_OT_calibrate,CAMGEOLAB_OT_copy_clip_focal,
           CAMGEOLAB_OT_apply, CAMGEOLAB_OT_import, CAMGEOLAB_OT_jump, CAMGEOLAB_OT_view_image, CAMGEOLAB_OT_export,
           CAMGEOLAB_OT_exclude_flagged,
           CAMGEOLAB_UL_results, *presets.CLASSES, *cache_tools.CLASSES, CAMGEOLAB_PT_main)


def register():
    translations.register(PACKAGE)
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.camgeolab = PointerProperty(type=CAMGEOLAB_Settings)
    bpy.types.MovieClip.camgeolab = PointerProperty(type=CAMGEOLAB_ResultState)
    bpy.app.handlers.load_pre.append(before_load)
    bpy.app.handlers.load_pre.append(cache_tools.cancel)
    bpy.app.handlers.undo_post.append(after_undo)
    bpy.app.handlers.redo_post.append(after_undo)
    atexit.register(cancel_job)
    overlay.register()
    scene_tools.register()


def unregister():
    cache_tools.shutdown()
    if cache_tools.cancel in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.remove(cache_tools.cancel)
    scene_tools.unregister()
    translations.unregister(PACKAGE)
    cancel_job()
    overlay.unregister()
    atexit.unregister(cancel_job)
    if bpy.app.timers.is_registered(poll_job):
        bpy.app.timers.unregister(poll_job)
    if before_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(before_load)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if after_undo in handlers:
            handlers.remove(after_undo)
    del bpy.types.MovieClip.camgeolab
    del bpy.types.Scene.camgeolab
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
