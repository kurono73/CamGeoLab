"""Standalone GeoCalib worker. No bpy imports and no Blender package mutations."""
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
import socket
from pathlib import Path
import sys
import traceback

from core import SCHEMA_VERSION, UPSTREAM_COMMIT, check_document, sequence_path, write_json
from inference_cache import cached_inputs, install_field_cache
from quality import assess, thumbnail
from runtime_support import PACKAGES, select_device, configure_blender_dll_paths
configure_blender_dll_paths()
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")


def status(job, message, progress):
    print(message, flush=True)
    write_json(job["status"], {"message": message, "progress": progress})


def diagnose(job):
    os.environ["TORCH_HOME"] = job["model_cache"]
    import torch
    import torchvision
    import cv2
    import numpy
    import kornia
    import matplotlib
    import PIL
    from geocalib import GeoCalib
    from geocalib.camera import camera_models
    for name, version in PACKAGES.items():
        if importlib.metadata.version(name).split('+')[0] != version:
            raise ValueError(f'Package version mismatch: {name}; run Setup / Download Models')
    device, device_warning = select_device(torch, job.get('device', 'AUTO'))
    if job.get("download_models"):
        socket.setdefaulttimeout(60)
        for i, weights in enumerate(("pinhole", "distorted")):
            status(job, f"Loading {weights} model", 0.3 + i * 0.3)
            model = GeoCalib(weights=weights).to(device).eval()
            del model
    data = {"python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
            "opencv": cv2.__version__, "device": device, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "camera_models": list(camera_models), "upstream_commit": UPSTREAM_COMMIT,
            "models_downloaded": bool(job.get("download_models")), "device_warning": device_warning}
    write_json(job["output"], data)
    status(job, f"Ready: {data['gpu'] or 'CPU'}", 1.0)


def read_inputs(job):
    import cv2
    import numpy as np
    import torch
    source = job["source"]
    capture = None
    if source["type"] == "MOVIE":
        capture = cv2.VideoCapture(source["path"])
        if not capture.isOpened():
            raise ValueError(f"Cannot open movie: {source['path']}")
        # Decode the stored pixel raster; do not silently apply phone rotation metadata.
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    images, metadata = [], []
    try:
        for i, entry in enumerate(job["entries"]):
            status(job, f"Reading {entry['label']} ({i + 1}/{len(job['entries'])})", 0.03 + .12 * i / len(job["entries"]))
            if capture is not None:
                index = entry["source_index"]
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if count > 0 and index >= count:
                    raise ValueError(f"Source index {index} is outside movie length {count}")
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError(f"Cannot seek movie frame {index}")
                ok, image = capture.read()
                if not ok or image is None:
                    raise ValueError(f"Cannot decode movie frame {index}")
                decoded = capture.get(cv2.CAP_PROP_POS_FRAMES)
                if abs(decoded - (index + 1)) > .5:
                    raise ValueError(f"Movie seek returned frame {decoded - 1}, requested {index}")
                path = source["path"]
            else:
                path = entry.get("path") or str(sequence_path(source["path"], entry["source_index"]))
                if not Path(path).is_file():
                    raise FileNotFoundError(f"Missing image: {path}")
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError(f"Cannot read image: {path}")
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                elif image.shape[-1] == 4:
                    image = image[:, :, :3]
                elif image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(f"Unsupported image channels: {path}")
                if np.issubdtype(image.dtype, np.floating):
                    if not np.isfinite(image).all():
                        raise ValueError(f"Non-finite image pixels: {path}")
                    # Float EXR is interpreted as scene-linear RGB, converted to sRGB.
                    linear = np.clip(image, 0, 1)
                    image = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1 / 2.4) - .055)
                    image = np.round(image * 255).astype(np.uint8)
                elif image.dtype != np.uint8:
                    image = np.round(image.astype(np.float32) * (255 / np.iinfo(image.dtype).max)).astype(np.uint8)
            height, width = image.shape[:2]
            if source["type"] != "FOLDER" and (width, height) != (source["width"], source["height"]):
                raise ValueError(f"Decoded size {width}x{height} differs from Blender clip {source['width']}x{source['height']}")
            limit = job.get("max_edge", 1024)
            factor = min(1.0, limit / max(width, height))
            if factor < 1:
                image = cv2.resize(image, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
            images.append(torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0)
            metadata.append({**entry, "source_path": path, "width": width, "height": height,
                             "scale_x": width / w, "scale_y": height / h})
    finally:
        if capture is not None:
            capture.release()
    return images, metadata


def uncertainty(result, key, index, batch_size, degrees=False):
    value = result.get(key)
    if value is None:
        return None
    flat = value.detach().cpu().reshape(-1)
    if len(flat) not in (1, batch_size):
        return None  # Never substitute a mean over unrelated covariance entries.
    number = float(flat[0 if len(flat) == 1 else index])
    if not math.isfinite(number) or number < 0:
        return None
    return math.degrees(number) if degrees else number


def correct_shared_uncertainty(result, model, batch):
    """Read the joint covariance using its actual [r0,p0,...,f,k...] layout.

    Pinned upstream indexes joint covariance like independent covariance, which
    misidentifies frame 1's roll variance as focal variance. Preserve upstream's
    uncertainty scaling convention while using the correct parameter positions.
    """
    import torch
    size = batch.shape[0]
    covariance = result.get("covariance")
    keys = ("roll_uncertainty", "pitch_uncertainty", "focal_uncertainty", "vfov_uncertainty")
    if covariance is None or covariance.shape[-1] <= 2 * size:
        for key in keys:
            result[key] = None
        return
    diag = covariance[0].diagonal()
    result["roll_uncertainty"] = torch.sqrt(diag[:2 * size:2])
    result["pitch_uncertainty"] = torch.sqrt(diag[1:2 * size:2])
    h, w = batch.shape[-2:]
    scaled_h, _scaled_w = model.image_processor.get_new_image_size(h, w)
    scale_y = scaled_h / h
    sigma_f = torch.sqrt(diag[2 * size]) / scale_y
    result["focal_uncertainty"] = (sigma_f / 2).expand(size)
    fy = result["camera"].f[..., 1]
    height = result["camera"].size[..., 1]
    derivative = 4 * height / (4 * fy**2 + height**2)
    result["vfov_uncertainty"] = derivative * sigma_f / math.sqrt(2)


def calibrate(job):
    os.environ["TORCH_HOME"] = job["model_cache"]
    import torch
    from geocalib import GeoCalib
    from geocalib.gravity import Gravity
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # The upstream decoder initializes NMF bases randomly even in evaluation mode.
    # Stabilize fresh runs so parameter comparisons do not include that randomness.
    torch.manual_seed(0)
    requested = job.get("device", "AUTO")
    device, device_warning = select_device(torch, requested)
    images, metadata = cached_inputs(job, read_inputs, status)
    if job.get('quality_sampling'):
        candidates, selected = assess(images, metadata, job.get('sample_count', 5),job.get('include_endpoints',False))
        images = [images[i] for i in selected]
        metadata = [candidates[i] for i in selected]
    else:
        metadata = [{**meta, **thumbnail(image)} for image, meta in zip(images, metadata)]
    requested_shared = job.get("shared_intrinsics", True)
    has_priors = job.get("manual_focal_mm") is not None or job.get("manual_pitch_deg") is not None
    # Pinned upstream's shared optimizer assumes free focal + gravity parameters.
    # Honor priors with independent solves instead of silently ignoring constraints.
    shared = requested_shared and len(images) > 1 and not has_priors
    if shared and len({tuple(image.shape) for image in images}) != 1:
        raise ValueError("Shared lens estimation needs images of identical resolution. Use Independent mode")
    # Different original dimensions can round to the same working dimensions.
    if shared and len({(m['width'], m['height']) for m in metadata}) != 1:
        raise ValueError("Shared lens estimation needs identical original image sizes")
    weights = "pinhole" if job["camera_model"] == "pinhole" else "distorted"
    status(job, f"Loading {weights} model on {device}", .18)
    model = GeoCalib(weights=weights).to(device).eval()
    install_field_cache(model, job, weights, device)
    rows = []
    groups = [list(range(len(images)))] if shared else [[i] for i in range(len(images))]
    warnings = []
    if device_warning:
        warnings.append(device_warning)
    if requested_shared and has_priors and len(images) > 1:
        warnings.append("Known values use independent estimation: upstream joint optimization does not support fixed focal/gravity parameters")
    for group in groups:
        status(job, f"Estimating {'shared lens' if shared else metadata[group[0]]['label']} ({len(group)} image(s))", .25 + .6 * len(rows) / len(images))
        batch = torch.stack([images[i] for i in group]).to(device)
        priors = {}
        if job.get("manual_focal_mm") is not None:
            priors["focal"] = torch.tensor([job["manual_focal_mm"] * images[i].shape[-1] / job["sensor_width_mm"] for i in group], device=device)
        if job.get("manual_pitch_deg") is not None:
            roll = torch.full((len(group),), math.radians(job["manual_roll_deg"]), device=device)
            pitch = torch.full_like(roll, math.radians(job["manual_pitch_deg"]))
            priors["gravity"] = Gravity.from_rp(roll, pitch).vec3d
        # GeoCalib uses Jacobians internally: no torch.inference_mode here.
        with torch.no_grad():
            if "focal" in priors and "gravity" in priors and job["camera_model"] == "pinhole":
                from geocalib.camera import Pinhole
                w = torch.full_like(priors["focal"], batch.shape[-1])
                h = torch.full_like(priors["focal"], batch.shape[-2])
                result = {"camera": Pinhole.from_dict({"width": w, "height": h, "f": priors["focal"]}),
                          "gravity": Gravity(priors["gravity"])}
                warnings.append("Focal length and gravity supplied: pinhole has no free parameters to estimate")
            else:
                result = model.calibrate(batch, camera_model=job["camera_model"], shared_intrinsics=shared, priors=priors or None)
                if shared:
                    correct_shared_uncertainty(result, model, batch)
        for local, global_index in enumerate(group):
            meta = metadata[global_index]
            camera = result["camera"]
            gravity = result["gravity"]
            sx, sy = meta["scale_x"], meta["scale_y"]
            fx, fy = camera.f[local].detach().cpu().tolist()
            cx, cy = camera.c[local].detach().cpu().tolist()
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
            roll, pitch = gravity.rp[local].detach().cpu().tolist()
            sensor = job["sensor_width_mm"]
            focal_unc = uncertainty(result, "focal_uncertainty", local, len(group))
            vfov_unc = uncertainty(result, "vfov_uncertainty", local, len(group), True)
            row = {**{k: v for k, v in meta.items() if not k.startswith("scale_")},
                   "sensor_width_mm": sensor, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                   "focal_mm": fx * sensor / meta["width"],
                   "focal_uncertainty_mm": focal_unc * sy * sensor / meta["width"] if focal_unc is not None else None,
                   "hfov_deg": math.degrees(2 * math.atan(meta["width"] / (2 * fx))),
                   "vfov_deg": math.degrees(2 * math.atan(meta["height"] / (2 * fy))),
                   "vfov_uncertainty_deg": vfov_unc,
                   "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch),
                   "roll_uncertainty_deg": uncertainty(result, "roll_uncertainty", local, len(group), True),
                   "pitch_uncertainty_deg": uncertainty(result, "pitch_uncertainty", local, len(group), True),
                   "gravity_up_cv": gravity.vec3d[local].detach().cpu().tolist(),
                   "k1": float(camera.k1[local]) if hasattr(camera, "k1") else 0.0,
                   "k2": float(camera.k2[local]) if hasattr(camera, "k2") else 0.0}
            for key in ("up", "latitude"):
                confidence = result.get(key + "_confidence")
                row[key + "_confidence_mean"] = float(confidence[local].mean()) if confidence is not None else None
            if any(row[key] is None for key in ("focal_uncertainty_mm", "pitch_uncertainty_deg", "roll_uncertainty_deg")):
                warnings.append("Some uncertainty estimates are unavailable; displayed as N/A, never zero certainty")
            rows.append(row)
        del batch, result
    document = {"schema_version": SCHEMA_VERSION, "addon_version": "0.8.1",
                "created_utc": datetime.now(timezone.utc).isoformat(), "source": job["source"],
                "settings": {k: job.get(k) for k in ("camera_model", "sensor_width_mm", "shared_intrinsics",
                             "manual_focal_mm", "manual_pitch_deg", "manual_roll_deg", "max_edge",
                             "quality_sampling", "sample_count", "include_endpoints")},
                "runtime": {"device": device, "torch": torch.__version__, "upstream_commit": UPSTREAM_COMMIT, "seed": 0,
                            "cache": job.get('_cache_stats', {})},
                "conventions": {"frames": "scene frame; source_index is zero-based after frame offset",
                                "gravity": "camera coordinates: x right, y down, z forward; vector points UP",
                                "angles": "degrees; GeoCalib pitch and roll, not Blender Euler components",
                                "distortion": "GeoCalib model coefficients in focal-normalized coordinates",
                                "principal_point": "fixed at image center by GeoCalib; not estimated",
                                "uncertainty": "GeoCalib estimates; null means unavailable",
                                "images": "integer RGB normalized to full range; float EXR assumed linear RGB and converted to sRGB, clipped to [0,1]",
                                "overlay": "rendered from result parameters in the Clip Editor, following its actual undistortion settings"},
                "warnings": sorted(set(warnings)), "results": rows}
    document["settings"]["requested_shared_intrinsics"] = requested_shared
    document["settings"]["shared_intrinsics"] = shared
    check_document(document)
    write_json(job["output"], document)
    status(job, f"Complete: {len(rows)} frame(s)", 1.0)


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    os.environ["TORCH_HOME"] = job["model_cache"]
    try:
        if job["action"] in ("diagnose", "check"):
            diagnose(job)
        else:
            calibrate(job)
    except Exception as exc:
        traceback.print_exc()
        write_json(job["output"], {"error": str(exc), "traceback": traceback.format_exc()})
        sys.exit(1)
