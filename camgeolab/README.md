# CamGeoLab — User guide

**English** | [日本語](README.ja.md)

CamGeoLab has two independent workflows: **camera calibration** and **scene reconstruction from depth**. Reconstruction can use a camera tracked in Blender or imported from another application; GeoCalib calibration is optional.

Both workflows work from **a single still image or one video frame**. Single-frame reconstruction needs a scene camera, while multi-view fusion additionally needs translated camera poses. Calibration and inferred depth are AI predictions, so their outputs do not necessarily match the actual camera or scene.

Typical uses include:

- **Footage without camera information:** estimate an approximate field of view for locked-off shots, stock footage, or AI-generated images/video with Calibration, then use Scene Reconstruction to create single-frame guide geometry.
- **Starting values for camera tracking:** estimate field of view and radial distortion before tracking, then use those approximate values as a starting point for the tracking application's Solve / Refine.
- **Fast guide models from tracked cameras:** use an existing tracked camera and selected frames to create approximate meshes or point clouds for layout and projection, prioritizing processing speed.

For AI-generated material, camera estimates and geometry are approximate visual guides; a physically consistent camera or scene may not exist.

## Reading this guide

- [Installation and requirements](#installation-and-requirements)
- [Calibration](#calibration): input, lens modes, models, results, and export
- [Scene Reconstruction](#scene-reconstruction): input/camera, depth, geometry, fusion, and masks
- [Shared settings and maintenance](#shared-settings-and-maintenance): packages, caches, timing, logs, and AI data locations

## Installation and requirements

Install the latest `camgeolab-<version>.zip` from [Releases](https://github.com/kurono73/CamGeoLab/releases/latest) using **Preferences → Get Extensions → Install from Disk**. This is a Blender 4.2+ Extension, with host compatibility tested on Windows x64 in 4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0. Intermediate versions 4.4/5.0/5.1 and 5.4+ are untested. Linux x64 and macOS Apple Silicon support are experimental and have not been verified on those operating systems.

Windows/Linux inference supports NVIDIA CUDA or CPU. macOS uses CPU; Apple MPS, AMD/Intel GPU inference, Intel Macs, Windows ARM, and Linux ARM are unsupported. Linux may need OpenCV system libraries such as libGL/GLib. The pinned packages target glibc 2.28+ on Linux and macOS 13+ on Apple Silicon.

Python and Git do not need to be installed separately. Package setup uses Blender's bundled Python to create isolated environments. It does not install libraries into Blender's Python or the system Python. Enable **Allow Online Access** for initial setup, repair, and model downloads. After setup and model download, compatible cached/offline inference can be used without network access.

## Calibration

### Purpose and input

Open **Movie Clip Editor → Toolbar (T) → CamGeoLab**.

The clip-based calibration workflow reads a **MovieClip**, including a still image loaded as a MovieClip, so estimated distortion can be applied to the tracking lens and clip display. It does not use Scene Reconstruction's Image / Movie Clip input selector.

Calibration can estimate camera parameters from one still image or frame; multiple samples and a shared lens are optional. The estimated focal length, distortion, and pitch/roll may differ from the true values. Check the result against your footage and adjust it where necessary.

Switch **Shared Lens** according to the footage:

- **On — fixed lens settings:** process multiple frames captured with the same lens and focal length, solving common intrinsics to help reduce variation in lens estimates.
- **Off — independent per-frame estimates:** estimate each selected frame separately for zoom shots, changing focal lengths, or images captured with different lenses. This does not constrain the frames to a common lens value or temporally smooth their estimates.

Shared Lens is available for consistent lens settings; zoom footage remains supported through independent estimation. Both modes use AI estimates and do not guarantee correct values.

### Basic workflow

1. Load a still image, sequence, or movie as a **MovieClip in the Movie Clip Editor**. Select automatic samples, the current frame, or a manual frame list/range.
2. Choose a camera model and optional known focal length or pitch/roll. Configure application and export options before running.
3. If the environment is missing, use **Setup / Download Models** above Run. This prepares the calibration environment and model weights first.
4. Press **Run / Recalculate**. It validates the environment, reuses compatible image/neural caches, and solves with the current settings.
5. Results appear in the list. Selecting a result changes the scene frame and refreshes the clip. After processing, the first result frame is selected automatically.

**Apply After Calibration** is enabled by default. You can independently apply focal length, distortion, pitch/roll, clip background, render resolution, and optional camera position. Existing camera location is preserved unless camera positioning is explicitly enabled. Active camera constraints prevent pose/position application.

### Camera models

| Model | Estimated distortion | Blender lens model |
| --- | --- | --- |
| Pinhole | None | Existing distortion is retained |
| Simple Radial — default | k1 | Polynomial |
| Radial | k1, k2 | Polynomial |
| Simple Divisional | k1, with normalization conversion | Nuke |

All models also estimate focal length and pitch/roll unless supplied as known values. The optical center is fixed at the image center. Tangential and anamorphic coefficients are not estimated. Distortion controls and the calibration Undistorted toggle are disabled for Pinhole results; existing distortion/display state is preserved.

GeoCalib does not estimate or compensate for an off-center optical center (principal point), including offsets already stored by a Clip tracking solve. Applying a calibration result (automatically or with **Apply Selected Result**) sets the Clip principal point and scene camera shift X/Y to 0 (image center), at the same stage as lens/distortion application. This applies to Pinhole too and is independent of the focal/distortion checkboxes. Estimation or result storage alone does not reset them; leave **Apply After Calibration** off to keep the existing center until you apply a result. Scene Reconstruction can independently read an existing off-center Clip lens and does not require Calibration.

When distortion is applied, the target Clip Editor and matching camera background enable undistorted display. Automatic clip backgrounds use **Opacity 1.0**, **Depth Back**, and **Fit**. Unrelated camera backgrounds are not changed.

**Shared Lens** uses common intrinsics across samples where supported. Known values are excluded from the estimates list. Missing uncertainty values display as N/A, JSON null, or an empty CSV cell. Uncertainty is not a measured error against ground truth. Square-pixel footage is required; convert anamorphic footage first.

### Frame selection and results

Automatic sampling can use the whole clip, scene range, or a custom range. **Avoid Poor Frames** evaluates extra candidates and favors useful images distributed across time. **Include Start / End**, beside Samples, is off by default. When enabled, it keeps both endpoints of the effective sampling range even if quality is poor. The remaining samples come from interior frames. A calibration request for one sample uses at least two when distinct endpoints must be included.

Flagged rows can be excluded and checked results recalculated. Result graphs can show focal length, pitch, or roll. Shared focal length is a common solved value, not a per-frame stability measurement.

Viewport overlays show horizon/up directions without exporting preview images. Overlay drawing follows the Clip Editor's distortion display. Stabilized display is unsupported; unsupported lens/display modes show a notice.

### Export and presets

**Export / Import** groups the destination, JSON/CSV options, automatic export, manual export, and **Import Results JSON**. JSON preserves source/frame mapping, solve settings, conventions, and frame results. Import requires matching source conditions. CSV uses UTF-8 with BOM. Without an explicit destination, the saved blend's folder is used; an unsaved blend needs an absolute path. Matching output filenames are overwritten.

STMaps, undistorted image sequences, and preview PNG export are not provided. Calibration presets use the native preset icon at the top right of the Calibration panel; open the popover to save, load or remove a preset. They store workflow/display settings, not input files, output paths, cameras, or results.

## Scene Reconstruction

### Purpose and input

Open **3D Viewport → Sidebar (N) → CamGeoLab → Scene Reconstruction**.

Start from one still image/frame to create geometry from a single depth map, or combine multiple views with a tracked camera. For MovieClip input, images are rectified using Blender's native Movie Distortion correction before depth estimation and geometry creation. All four Clip Editor lens models are supported: Polynomial, Division, Nuke (including its anamorphic coefficients), and Brown. Square-pixel footage is still required. Image input is assumed to be already undistorted.

The workflow is designed to produce approximate scene geometry quickly from predicted depth, useful for blocking, background guides, and projection. Geometric accuracy and fine detail are limited by the depth prediction and camera alignment. AI depth can be incorrect or inconsistent, so meshes and point clouds may differ from the real scene; dimensional accuracy and faithful fine-detail reconstruction are not guaranteed.

### Basic workflow

1. Prepare a perspective scene camera and choose **Image** or **Movie Clip**. For multi-view reconstruction, use a tracked camera with translation.
2. Set the input timing, frame range, depth backend, quality, output type, masks, and optional projection before running.
3. If needed, press **Install Reconstruction Packages**. It prepares only the selected depth backend and any required mesh environment. Reconstruction does not start during this step.
4. Press **Run Reconstruction**. Depth weights download on the first estimation. Run then estimates/reuses depth, fuses views where requested, creates geometry, and optionally projects images.
5. Adjust settings and rerun. Compatible depth and mesh caches avoid unnecessary inference. Advanced mode exposes the individual processing steps.

New defaults are **DA3-BASE / five automatic samples / Balanced / Fused Background / Volume Fusion**, with image-based depth refinement and hidden surface removal enabled. A stationary-camera hint appears when no motion source is found. Evaluated sample poses are checked at Run; a camera with no translation, including rotation-only motion, stops multi-view processing with a notice.

Reconstruction reads the evaluated camera at each frame and does not rewrite its animation or redo a camera solve. Camera motion and intrinsics may come from another application. Incorrect camera poses or inferred depth can still produce seams, holes, and overlapping surfaces.

### Native inputs and camera backgrounds

**Movie Clip** uses Blender's MovieClip datablock, including its start frame and frame offset. Change footage paths, timing, and color space in the Clip Editor. The tool's collapsed **Footage Details** section is read-only.

**Image** uses a native Image datablock and ImageUser timing. It supports still images, numbered sequences, and movies. Sequence/movie start frame, duration, offset, and cyclic playback are in the collapsed **Image Settings** section. Animated Image inputs support DA3 multi-view sampling and fusion. A still uses the current scene camera frame and the same image. Image inputs are assumed undistorted and use scene camera intrinsics.

For example, to place image frame 1001 at scene frame 101, use **Start 101 / Offset 1000**. Scene frame 103 then reads image 1003. Filenames are resolved using Blender image numbering, not folder sorting. Unsaved generated images, UDIMs, and Render Result are not accepted as reconstruction inputs.

The common **Use Camera Background** button imports an existing background. For Image backgrounds it selects the same image and copies the current timing into the tool. Click again after changing the background timing. There is no continuous-sync checkbox. Movie Clip backgrounds use the same MovieClip datablock. Display-only background position, rotation, scale, and crop are not applied to reconstruction; footage must match the camera field of view.

Image and MovieClip results are stored separately. When a scene is copied, Blender may share the timing storage. **Make Timing Single User** is shown only when shared; it separates timing for the current scene while preserving the same image datablock.

### Camera and lens consistency

Native correction maps are generated once per lens/source configuration in a separate background Blender process and cached under `scene_cache/native_lens/`. Image resampling uses these Blender-generated coordinates, rather than custom lens equations. Your scene compositor and render settings are not edited. Changing a Clip lens requires depth estimation again; changing only the mask requires fusion again.

The default lens source is **Scene Camera**, evaluated with focal/shift animation. Movie Clip lens distortion is used for rectification. **Clip Lens** can supply intrinsics with the evaluated scene pose instead. A mismatch shows a warning and the explicit **Apply Clip Lens to Scene Camera** operation. It copies focal length, sensor width, and principal point; estimation itself does not change the camera.

Tracked-camera translation establishes shared scene scale for DA3 multi-view. It is not an independent real-world measurement. Single-image depth needs track-based alignment where available or a manual depth scale. Image input does not read MovieClip tracking points.

### Depth sources

| Source | Use |
| --- | --- |
| DA3 multi-view — default | Three to fifteen selected camera views; known-camera depth estimation and shared scene scale |
| DA3 current frame | Single-image relative depth; no multi-view camera scale alignment |
| MoGe-2 | Single-image geometry/depth alternative; manual or track-based scale alignment |
| External Z Depth | Existing undistorted original-size depth, without neural inference |

DA3 is pinned to **DA3-BASE**; switching to arbitrary checkpoints is not supported. One selected view uses single-image estimation. Two views are unsupported; multi-view requires at least three. Automatic, current, marker, and custom selection share calibration's frame selection logic. Manual lists accept `1, 10, 20-25`. Endpoint inclusion works with quality filtering. After estimation, the first accepted frame is selected; fusion may then switch to its internal reference frame. If you change frames during estimation, automatic geometry creation stops while retaining the computed depth.

**Depth Long Edge** controls cached depth/texture size. **DA3 Processing Resolution** controls the network's internal size. GPU memory exhaustion during inference triggers lower-resolution retries; the add-on does not change models or remove views. Track refinement is off by default for pose-conditioned DA3 to preserve shared scale.

External depth is positive **camera Z**, not ray distance, inverse depth, or a normalized preview. Use NPY, NPZ with a `depth` key, or float EXR at the original input dimensions. Non-finite/non-positive pixels are invalid. Depth Scale applies a positive multiplier in Blender units.

### Quality and frame presets

| Quality | Automatic samples | Depth long edge | DA3 resolution | Grid step | Volume resolution / target triangles | Point step |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Preview | 3 | 512 | 280 | 12 px | 320 / 150,000 | 8 px |
| Balanced | 5 | 768 | 504 | 8 px | 640 / 400,000 | 4 px |
| Detailed | 7 | 1024 | 672 | 4 px | 768 / 800,000 | 2 px |

MoGe quality uses levels 1/3/5. Profiles change resolution, sample count, and geometry density while preserving source, frame range, backend, lens, masks, and device. Inactive settings do not affect the displayed profile. Higher quality costs time/memory and does not guarantee greater accuracy.

**Current Frame Only** switches to current-frame depth while retaining resolution. Selecting another quality profile restores the previous frame/source mode unless you changed it manually. The same native preset icon at the top right of Scene Reconstruction opens its separate preset list. Native user presets store reconstruction options and device, excluding input datablocks, file paths, concrete custom frame lists, cameras, masks, and caches.

### Meshes, point clouds, and projection

**Generate** selects Mesh, Point Cloud, or Mesh and Point Cloud. Both creates separate, visible objects from the same depth. Existing outputs are kept; **Hide Previous Results** hides earlier geometry for the same input.

Meshes have standard Blender topology, UVs, materials, and source-view attributes. **Add Decimate Modifier** is enabled by default and adds an unapplied **Collapse / Ratio 0.5** modifier only to mesh outputs. The source topology/UVs remain editable; change or disable the modifier after creation.

Point clouds are sampled directly from valid depth observations. They use an editable vertex-only mesh with Geometry Nodes **Mesh to Points**, not a separate file export. Attributes retain linear RGB color, surface normals, point radius, and source view. **Point Pixel Step** changes point count and **Point Size** changes initial radius. After generation, **Point Cloud Display → Point Size** scales radii without re-estimation; 1.0 keeps the original radius and 2.0 doubles it. Cycles rendering has been checked across the tested Blender versions. Observations may overlap; point sets do not receive mesh-only volume smoothing or hidden-face removal.

**Project After Mesh Creation** is enabled by default. Single-frame meshes use camera projection. Fused meshes use per-face observed images and loop UVs. Point clouds use stored color instead. **Pack Projection Texture** embeds images in the blend. Projection can be reapplied to eligible generated meshes; single-frame projection also supports a manually edited, local single-user mesh.

### Multi-view mesh methods

**Volume Fusion** refines depth using image correspondences, fuses a shared volume, extracts/simplifies a surface, and optionally removes surfaces hidden from every input camera. Resolution and target triangles are quality-controlled; image refinement and visibility cleanup are enabled by default.

**Depth Grid (Fast)** preserves depth-image topology with lightweight overlap checks. Adjust pixel step and depth edge limit. Optional hidden surface removal is off by default and keeps original polygons/UVs when any sampled part of a face remains visible.

If image correspondences are insufficient, image refinement is skipped and original depth is fused. It does not use MovieClip track points. Invisible regions and incorrect depth cannot be fully recovered. Faces visible from some input camera can still overlap; this is not complete surface reconstruction or guaranteed duplicate removal. Only input cameras participate in visibility protection.

### Adaptive processing limits

Resolution and density controls are targets. When a volume would exceed 64 million voxels, Volume Fusion increases voxel spacing while retaining its world-space coverage. Depth Grid reduces its working raster only if it exceeds one million vertices; point generation distributes at most one million points across all nonempty views. Source images, cached depth, camera poses and selected views are retained. Reduced density can soften small details.

If DA3 runs out of GPU memory during inference, it retries at progressively lower network resolutions, down to 224. MoGe similarly retries lower quality levels, down to 0. The model, device, views and camera intrinsics are kept; inference still stops with a specific message if the minimum cannot fit. Automatic sample quality assessment streams candidate tensors instead of retaining all full-resolution float copies.

Result Details shows requested/effective values after an adjustment. Compatible depth caches keep the effective setting used when they were created. Turn off **Reuse Depth Cache** to try the same target again after freeing GPU memory. Invalid combinations, such as **Minimum Supporting Views** exceeding the selected frame count, are checked before a full run; geometric rejection thresholds are not automatically relaxed. Track refinement samples up to 10,000 anchors using image coverage and track error, leaving the source tracks untouched.

### Motion checks and exclusion masks

Multi-view fusion can reject inconsistent depth observations and compare reliable bidirectional image flow against motion predicted by camera/depth. These are geometric/image consistency checks, not semantic moving-object recognition. Trusted observations in occluded regions can be kept when no view contradicts them; motion there remains unverified.

For known moving subjects, open **Exclusion Mask** (available in basic and Advanced mode), then choose **Image** or **Movie Clip**:

- **Image:** use an already-undistorted mask. Still images reuse the same mask for every view; sequences/movies use native ImageUser start, offset, duration and cycling in **Image Settings**. Set these to match the reconstruction input's scene timing. No extra lens correction is applied to Image masks.
- **Movie Clip:** use a mask in the original distorted footage coordinates. The mask Clip's own start frame, offset and tracking lens are used; Blender's native correction rectifies it. When the main input is a Movie Clip and its timing/lens differs, a warning and **Sync Mask from Input Clip** appear. This explicitly copies timing and lens parameters from input to mask, preserving tracks. Different image dimensions are warned separately and cannot be fixed by synchronization.

Masks use the red channel and must match the original input dimensions. White excludes observations; **Invert Exclusion Mask** excludes black. Inversion precedes lens correction and margin expansion (default: two fusion pixels). Missing masks or out-of-range mask Clips stop fusion and preserve the previous result. Other views can recover background behind excluded foreground. Mask edits reuse depth; neural inference need not rerun.

The separate Geometry **Mask Image** includes white pixels and excludes black, with its own threshold/inversion. For fusion it projects a reference-view region across the generated geometry and can affect occluded layers at the same screen position. It is not the same as per-view exclusion. Use a still at cached-depth dimensions. Direct rasterization of Blender Mask datablocks and automatic semantic masks are not provided.

### Optional track-based depth alignment

MovieClip single-view depth can use reliable reconstructed tracks for global scale or conservative global/local alignment. The live tracking data is read when building geometry. No tracking solve, camera, marker, or original depth is changed.

Modes are Off, Global Scale, and Auto: Depth Alignment. Auto compares scale-only and scale-plus-offset fits, accepts an offset only when held-out anchors improve, and applies a weak edge-aware local correction when enough distributed anchors exist. Controls filter reprojection error/parallax and limit local strength. Diagnostics describe accepted anchors, exclusions, and the last refinement frame; anchor agreement is not whole-scene accuracy. Track refinement is disabled for Image input and is optional for pose-conditioned DA3.

## Shared settings and maintenance

This chapter applies to both workflows. Workflow-specific inputs and processing settings are covered in the dedicated chapters above.

### Caches, processing time, and logs

The common **Cache Storage** panel sits beside Environment in both workflows. It shows Calibration, Depth/Fusion, and Mesh/Point caches, plus a total. Updates are queued after a processing chain finishes; **Refresh Cache Size** also measures manually. Measurement runs in the background and does not block a new analysis, though many files increase disk I/O. Clearing blocks new processing until finished.

Clear individual categories or all processing caches. Model weights, Python environments, original footage, and generated scene objects are kept. Referenced unpacked images and directories of referenced image sequences are retained; packed images keep their embedded data. Files outside recognized cache layouts and symlink/junction targets are not deleted. Clearing removes the ability to recompute from those caches; Run can regenerate missing data. A blend load cancels cache work and recovers operation state after the worker exits.

Compatible caches are keyed by source/frame/lens/settings and relevant file stamps or model identity. Calibration reuses decoded images and neural fields while solving with current parameters. Scene depth, fusion, and mesh caches are separate. Mesh density, masks, or meshing changes do not require neural re-estimation when source depth remains valid. Multi-view camera/footage changes invalidate the corresponding depth. Sampling restores the original frame/subframe after checking poses.

Results display **Total Processing Time** in seconds. A full run includes validation/cache checks and all requested processing through geometry/projection or calibration application/export. Separate package setup, later cache measurement, and rendering are excluded. Cache reuse measures the current run instead of reporting the original inference time.

**Open Last Log** opens a unified activity log with UTC timestamps, Blender/OS, command and input settings, frame selection, cache usage, outputs, durations, and error tracebacks. Worker stdout/stderr is copied at completion, up to its last 1 MiB, with the original process-log path recorded. Cached/local geometry operations and cache actions are included. The activity log rotates at approximately 5 MiB; raw per-job logs are retained separately in Blender's extension user data.

### Where AI data is stored

#### Model and runtime sizes (reference)

The model weights alone total about **1.2 GB** with all backends installed: GeoCalib (both weights) about 0.25 GB, DA3-BASE about 0.55 GB, and MoGe-2 about 0.42 GB. Dedicated Python/PyTorch environments account for most of the disk usage.

| Selected workflows | Installed models + environments |
| --- | ---: |
| Calibration only | About 5 GB |
| Scene Reconstruction: DA3 + mesh packages | About 6 GB |
| Calibration + DA3 + mesh packages | About 11 GB |
| All of the above + optional MoGe-2 | About 17 GB |

These rounded estimates use a Windows x64 / Blender 5.3 / CUDA installation, with GB = 1 billion bytes. OS, CPU/CUDA packages and package versions change the totals. Only selected backends are installed; MoGe is optional.

Processing caches, source footage and blend files are additional and grow with resolution, sample count and repeated runs. Models are shared, but installing environments for several Blender/Python versions increases runtime storage. Pip's download cache and temporary extraction may use the system drive even when **Dedicated Environment** points elsewhere, so leave free space there too.

#### Default data root

| OS | Root |
| --- | --- |
| Windows | `%LOCALAPPDATA%\CamGeoLab\` — usually `C:\Users\<user>\AppData\Local\CamGeoLab\` |
| macOS | `~/Library/Application Support/CamGeoLab/` |
| Linux | `$XDG_DATA_HOME/CamGeoLab/` if set to an absolute path, otherwise `~/.local/share/CamGeoLab/` |

#### Folder layout

For Blender 5.3, the default layout is:

```text
CamGeoLab/
  models/
    hub/geocalib/     # calibration weights: pinhole.tar, distorted.tar
    da3/              # pinned DA3-BASE weights, Hugging Face cache layout
    moge/             # pinned MoGe-2 weights, Hugging Face cache layout
  runtime/            # GeoCalib Python environment
  runtime-da3/        # DA3 Python environment
  runtime-da3-mesh/   # additional mesh processing packages
  runtime-moge/       # MoGe-2 Python environment
  runtime-scene-io/   # lightweight image/depth I/O fallback, if needed
  cache/              # decoded calibration images and neural fields
  scene_cache/        # depth, native lens maps, rectified images, refinement and fusion
  scene_mesh_cache/   # mesh/point arrays and mesh masks
```

Other Blender versions use names such as `runtime-blender-4.2` and `runtime-blender-4.2-da3` to separate Python environments. Models and processing caches still sit beside the selected runtime. Only selected workflows/backends are installed; some folders may not exist.

Change **Preferences → Add-ons → CamGeoLab → Dedicated Environment** to select another runtime location. For example, selecting `D:\CamGeoLabData\runtime` places the models in `D:\CamGeoLabData\models` and processing caches alongside them. Selecting a new location does not move or delete existing data. Create environments on each computer; do not copy virtual environments between PCs or operating systems.

**Clear Cache does not delete AI weights or Python environments.** Removing the Extension also leaves this external data. If no longer needed, remove the dedicated CamGeoLab data folder yourself after ensuring it is not in use. Logs live in Blender's extension user-data directory; use Open Last Log to find them.

### Troubleshooting

| Symptom | Action |
| --- | --- |
| Run disabled / packages missing | Select input/settings, then use the installation button above Run; enable online access |
| Broken dependency environment | Calibration: Setup / Download Models. Depth: Repair Selected Depth Environment. Run does not automatically reinstall packages |
| Stationary/rotation-only camera | Use a translated tracked camera or Current Frame Only |
| Clip/scene lens mismatch | Review the lens source; explicitly import clip lens settings if appropriate |
| Out of memory after automatic retries | Close GPU applications, reduce sample count, or select CPU explicitly |
| Incorrect shape/overlap | Verify camera poses/intrinsics/timing; compare mesh methods and depth refinement; add useful views/masks |
| Cache missing after cleanup | Run again to regenerate it |
| Network/certificate/proxy errors | Read the detailed log, fix network/proxy configuration, and retry setup |
| Blender/Python version changed | Choose a new empty runtime location and install packages; old environments are not deleted |
| Linux OpenCV shared-library error | Install the OS library named in the log |

Input images include PNG/JPEG/TIFF/BMP/EXR. Integer images are normalized to their full range; float EXR is treated as linear RGB, converted to sRGB and clipped for inference. Scene OCIO transforms are not applied to inference. Prepare display RGB first if another color space or exposure is required.

### Licenses and development

The Extension is GPL-3.0-or-later; see [LICENSE](LICENSE). Upstream libraries/model weights are downloaded separately and retain their own licenses. The selected source commits and model revisions are pinned in `core.py` and `scene_config.py`. See the repository's [third-party notices](https://github.com/kurono73/CamGeoLab/blob/main/THIRD_PARTY_NOTICES.md) and [portable test instructions](https://github.com/kurono73/CamGeoLab/tree/main/tests).
