"""Shared, Blender-independent data and frame conventions."""
import csv
import json
import math
import re
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = 1
UPSTREAM_COMMIT = "1dedb29f94fc11b896c5f572005978aeebccd67f"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".exr"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # Windows denies replacement while a reader has the destination open.
    # Blender polls status files, so retry that short sharing violation.
    try:
        for attempt in range(40):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(.025)
    finally:
        if tmp.exists():
            tmp.unlink()


def parse_frames(text):
    frames = set()
    for part in text.split(","):
        part = part.strip()
        match = re.fullmatch(r"(-?\d+)(?:\s*-\s*(-?\d+))?", part)
        if not match:
            raise ValueError(f"Invalid frame entry: {part!r}")
        start = int(match[1])
        end = int(match[2]) if match[2] else start
        if end < start:
            raise ValueError(f"Reversed range: {part}")
        if end - start > 10000 or len(frames) > 10000:
            raise ValueError("Select at most 10000 frames")
        frames.update(range(start, end + 1))
    return sorted(frames)


def auto_frames(start, end, count=5):
    if end < start:
        raise ValueError("Frame range is empty")
    count = min(count, end - start + 1)
    if count < 1:
        raise ValueError("Frame count must be positive")
    if count == 1:
        return [(start + end) // 2]
    return sorted({round(start + (end - start) * i / (count - 1)) for i in range(count)})


def source_index(frame, frame_start, frame_offset):
    """Scene frame -> zero-based media index, including Blender's source offset."""
    index = frame - frame_start + frame_offset
    if index < 0:
        raise ValueError(f"Frame {frame} is before the available source")
    return index


def clip_frames(props, source, current, scene_start, scene_end, markers):
    """Shared frame selection for calibration and scene reconstruction."""
    start = source['frame_start']
    end = start+source['duration']-source['frame_offset']-1
    if props.mode == 'AUTO':
        if props.range_mode == 'SCENE':
            start,end=max(start,scene_start),min(end,scene_end)
        elif props.range_mode == 'CUSTOM':
            start,end=max(start,props.range_start),min(end,props.range_end)
        samples=max(2,props.sample_count) if getattr(props,'include_endpoints',False) else props.sample_count
        count=min(120,samples*3) if props.quality_sampling else samples
        frames=auto_frames(start,end,max(samples,count))
    elif props.mode == 'CURRENT':
        frames=[current]
    elif props.mode == 'MARKERS':
        frames=sorted(set(markers))
        if not frames:
            raise ValueError('No timeline markers')
    else:
        frames=parse_frames(props.frames)
    for frame in frames:
        if frame < source['frame_start'] or source_index(frame,source['frame_start'],source['frame_offset']) >= source['duration']:
            raise ValueError(f'Frame {frame} is outside the available clip')
    return frames


def sequence_path(filepath, index):
    path = Path(filepath)
    match = re.search(r"(\d+)(\D*)$", path.stem)
    if match is None:
        if index == 0:
            return path
        raise ValueError(f"Sequence filename has no frame number: {path.name}")
    number = int(match[1]) + index
    stem = path.stem[:match.start(1)] + str(number).zfill(len(match[1])) + match[2]
    return path.with_name(stem + path.suffix)


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", str(path))]


def signature(source):
    return {k: source.get(k) for k in ("path", "type", "frame_start", "frame_offset", "width", "height")}


def check_document(data):
    if data.get("schema_version") != SCHEMA_VERSION or not data.get("results"):
        raise ValueError("Unsupported or empty GeoCalib result")
    for row in data["results"]:
        for k in ("fx", "fy", "width", "height", "sensor_width_mm"):
            if not math.isfinite(row[k]) or row[k] <= 0:
                raise ValueError(f"Invalid result: {k}")
        for k in ("cx", "cy", "k1", "k2", "pitch_deg", "roll_deg"):
            if not math.isfinite(row[k]):
                raise ValueError(f"Invalid result: {k}")
    return data


CSV_FIELDS = ["label", "frame", "source_index", "width", "height", "sensor_width_mm",
              "fx", "fy", "cx", "cy", "focal_mm", "focal_uncertainty_mm", "hfov_deg", "vfov_deg",
              "vfov_uncertainty_deg", "pitch_deg", "pitch_uncertainty_deg", "roll_deg",
              "roll_uncertainty_deg", "k1", "k2", "up_confidence_mean", "latitude_confidence_mean"]


def export_csv(path, document):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(document["results"])


def division_to_nuke_k1(row):
    """Convert GeoCalib's inverse division coefficient to Blender's Nuke model.

    Both undistort xd/(1+k*rd^2). GeoCalib normalizes radius by focal length,
    whereas libmv's Nuke model normalizes by half the larger image dimension.
    """
    k = row["k1"]
    radius = max(math.hypot((x - row["cx"]) / row["fx"], (y - row["cy"]) / row["fy"])
                 for x in (0, row["width"]) for y in (0, row["height"]))
    if 1 + k * radius**2 <= 0 or 1 - k * radius**2 <= 0:
        raise ValueError("Division model folds inside the image; cannot safely apply to Blender")
    half_size = max(row["width"], row["height"]) / 2
    return k * (half_size / row["fx"])**2
