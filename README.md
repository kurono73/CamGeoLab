# CamGeoLab

**English** | [日本語](README.ja.md)

**Camera calibration / Mesh and point cloud creation from images**

CamGeoLab is a free Blender Extension with two independent workflows:

| Workflow | What it does | Location |
| --- | --- | --- |
| **Calibration** | Estimate focal length, radial lens distortion, and pitch/roll with GeoCalib, starting from a single still image or video frame | Movie Clip Editor → Toolbar (**T**) → CamGeoLab |
| **Scene Reconstruction** | Quickly create approximate colored meshes or point clouds from estimated depth, starting from a single image/frame and a scene camera | 3D Viewport → Sidebar (**N**) → CamGeoLab |

You can start reconstruction directly from a tracked camera. Running calibration first is optional. Calibration estimates lens and orientation; it does not solve camera motion.

Both workflows support a single still image or one frame of footage. A tracked camera with translation is needed for multi-view fusion; single-frame reconstruction only needs a scene camera.

Typical uses include:

- **Footage without camera information:** estimate an approximate field of view for locked-off shots, stock footage, or AI-generated images/video with Calibration, then use Scene Reconstruction to create single-frame guide geometry.
- **Starting values for camera tracking:** estimate field of view and radial distortion before tracking, then use those approximate values as a starting point for the tracking application's Solve / Refine.
- **Fast guide models from tracked cameras:** use an existing tracked camera and selected frames to create approximate meshes or point clouds for layout and projection, prioritizing processing speed.

For AI-generated material, camera estimates and geometry are approximate visual guides; a physically consistent camera or scene may not exist.

## Download and install

1. Download **[camgeolab-0.8.3.zip](https://github.com/kurono73/CamGeoLab/releases/download/v0.8.3/camgeolab-0.8.3.zip)** from [Releases](https://github.com/kurono73/CamGeoLab/releases).
2. In Blender, open **Preferences → Get Extensions → Install from Disk**, then select the ZIP.
3. Enable **Allow Online Access** for the initial setup. Select the desired workflow and settings, then use the installation button shown above Run.
4. After package setup completes, use **Run** to process your input. Depth model weights are downloaded on the first depth estimation.

Use the release ZIP for installation. GitHub's automatic **Source code (zip)** archive is the repository source, not an installable Extension package. Python and Git do not need to be installed separately on the user's computer. Dependencies are installed into dedicated environments outside Blender's installation.

## Main features

### Calibration

Estimate focal length, lens distortion, and pitch/roll with GeoCalib, starting from a single still image or video frame.

- **Input:** a **MovieClip in the Movie Clip Editor**. Load still images as MovieClips too, so estimated distortion can be applied to Blender's clip lens and used for undistorted display. The Image / Movie Clip selector belongs to Scene Reconstruction.
- **Camera models:** Pinhole, Simple Radial (default), Radial, and Simple Divisional.
- **Optical center:** fixed at the image center; GeoCalib cannot estimate or compensate for its offset. Applying a calibration result resets the Clip principal point and scene camera shift to 0, including Pinhole.
- **Fixed lens settings:** enable **Shared Lens** to process multiple frames captured with the same lens settings and reduce variation in lens estimates.
- **Zoom and changing focal lengths:** disable Shared Lens to estimate each selected frame independently.
- **Controls and results:** known values, native Blender presets, JSON/CSV export, and JSON import.

Camera parameters are AI estimates and may differ from the actual camera. Review and adjust the results as needed.

### Scene Reconstruction

Quickly create approximate scene geometry for blocking and projection from estimated depth. Start from one image/frame and a scene camera, or combine multiple views with a tracked camera.

- **Inputs:** native **Image / Movie Clip** datablocks, still images, numbered sequences, and movies; start frame and offset support; camera background import.
- **Clip distortion correction:** MovieClip inputs use Blender's native correction for all four Clip Editor lens models, including Brown and Nuke anamorphic coefficients (square-pixel footage required). Image inputs are assumed to be already undistorted.
- **Depth sources:** **DA3-BASE** by default, optional MoGe-2 for single images, or external Z-depth. Generate a mesh, a colored point cloud, or both.
- **Multi-view fusion:** evaluated camera poses, image correspondence depth refinement, optional motion checks and exclusion masks, and hidden surface removal. Choose **Volume Fusion** or **Depth Grid (Fast)**.
- **Simple defaults:** five automatic samples, Balanced quality, fused background, Volume Fusion, image refinement, and hidden surface removal. Optional **Include Start / End** preserves the sampling range endpoints.
- **Adaptive processing:** fit mesh/point density to internal limits and retry lower depth resolution after GPU memory exhaustion, retaining selected views and camera settings.
- **Scene outputs:** editable meshes, UVs, materials, and point attributes. Meshes receive an optional, unapplied **Decimate / Collapse / 0.5** modifier by default. Point size remains editable in the point display modifier.

This depth-based workflow prioritizes fast creation of approximate geometry. Accuracy and fine detail are limited by estimated depth and camera alignment. AI predictions may produce incorrect shapes, missing regions, or overlapping surfaces.

### Shared tools

- Compatible processing caches, automatic cache size updates, scoped cache clearing, total processing time, and detailed logs.
- English/Japanese UI following Blender's interface and tooltip translation preferences.

## Requirements and tested scope

| Platform | Status |
| --- | --- |
| Windows x64 | Host compatibility tested on Blender **4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0** |
| Linux x64 | Experimental; not tested on a Linux machine |
| macOS Apple Silicon | Experimental, CPU inference; not tested on a Mac |

Blender **4.2+** is required; this release targets 4.2–5.3. Intermediate versions 4.4/5.0/5.1 and Blender 5.4+ have not been tested. Windows/Linux inference uses NVIDIA CUDA or CPU. AMD/Intel GPU inference and Apple MPS are not supported. Scene Reconstruction is experimental: inferred depth can contain errors, holes, or overlapping surfaces. Multi-view reconstruction requires a perspective camera with translation; it does not fix an inaccurate camera solve.

## Where are the AI models stored?

Installed models and environments occupy roughly **11 GB** for Calibration + DA3 + mesh packages, or **17 GB** with optional MoGe-2, in the measured Windows CUDA setup. Model weights alone total about **1.2 GB**; processing caches and footage are additional. See the [size breakdown](camgeolab/README.md#model-and-runtime-sizes-reference).

The default data root is:

| OS | Data root |
| --- | --- |
| Windows | `%LOCALAPPDATA%\CamGeoLab\` |
| macOS | `~/Library/Application Support/CamGeoLab/` |
| Linux | `$XDG_DATA_HOME/CamGeoLab/`, or `~/.local/share/CamGeoLab/` |

Calibration weights are in **`models/hub/geocalib/`**; depth weights are in **`models/da3/`** and **`models/moge/`**. Dedicated Python environments and processing caches are separate folders under this root. The **Dedicated Environment** preference selects the runtime location, with models and caches stored beside it. **Clear Cache keeps model weights and Python environments.** Removing the Extension does not automatically delete this downloaded data.

See the [storage guide](camgeolab/README.md#where-ai-data-is-stored) for the full layout, version-specific runtime names, and relocation details.

## Documentation

- [User guide](camgeolab/README.md) · [日本語ガイド](camgeolab/README.ja.md)
- [Release notes](CHANGELOG.md) · [変更履歴](CHANGELOG.ja.md)
- [Third-party software and models](THIRD_PARTY_NOTICES.md) · [使用ライブラリ・モデル](THIRD_PARTY_NOTICES.ja.md)
- [Portable tests](tests/README.md)

## Build from source

With Blender available on PATH:

```powershell
.\build.ps1 -Blender blender
```

Alternatively:

```sh
blender --factory-startup --command extension build --source-dir camgeolab --output-dir dist
blender --factory-startup --command extension validate dist/camgeolab-0.8.3.zip
```

The repository contains the user guides. The install ZIP contains the Extension code, manifest, and LICENSE; user guides are not bundled. Model weights, Python environments, footage, `.blend` samples, research artifacts, and processing caches are not included.

## License

CamGeoLab is licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE). Downloaded libraries and model weights retain their respective upstream licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md).
