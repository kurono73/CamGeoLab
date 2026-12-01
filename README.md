# CamGeoLab

**English** | [日本語](README.ja.md)

**Camera calibration / Mesh and point cloud creation from images**

CamGeoLab is a free Blender Extension with two independent workflows:

| Workflow | What it does | Location |
| --- | --- | --- |
| **Calibration** | Estimate focal length, radial lens distortion, and pitch/roll using GeoCalib | Movie Clip Editor → Toolbar (**T**) → CamGeoLab |
| **Scene Reconstruction** | Estimate depth and create colored meshes or point clouds using an existing camera | 3D Viewport → Sidebar (**N**) → CamGeoLab |

You can start reconstruction directly from a tracked camera. Running calibration first is optional. Calibration estimates lens and orientation; it does not solve camera motion.

## Download and install

1. Download **[camgeolab-0.8.0.zip](https://github.com/kurono73/CamGeoLab/releases/download/v0.8.0/camgeolab-0.8.0.zip)** from [Releases](https://github.com/kurono73/CamGeoLab/releases).
2. In Blender, open **Preferences → Get Extensions → Install from Disk**, then select the ZIP.
3. Enable **Allow Online Access** for the initial setup. Select the desired workflow and settings, then use the installation button shown above Run.
4. After package setup completes, use **Run** to process your input. Depth model weights are downloaded on the first depth estimation.

Use the release ZIP for installation. GitHub's automatic **Source code (zip)** archive is the repository source, not an installable Extension package. Python and Git do not need to be installed separately on the user's computer. Dependencies are installed into dedicated environments outside Blender's installation.

## Main features

- **Calibration:** Pinhole, Simple Radial (default), Radial, and Simple Divisional models; shared lens settings, known values, native Blender presets, JSON/CSV export and JSON import.
- **Inputs:** native **Image / Movie Clip** datablocks, still images, numbered sequences, and movies; start frame and offset support; camera background import.
- **Reconstruction:** **DA3-BASE** by default; optional MoGe-2 for single images and external Z-depth input. Create a mesh, a point cloud, or both.
- **Multi-view fusion:** evaluated camera poses, image correspondence depth refinement, optional motion checks and exclusion masks, and hidden surface removal. Choose **Volume Fusion** or **Depth Grid (Fast)**.
- **Simple defaults:** five automatic samples, Balanced quality, fused background, Volume Fusion, image refinement, and hidden surface removal. An optional **Include Start / End** checkbox preserves the sampling range endpoints.
- **Scene outputs:** editable Blender mesh data, UVs, materials, and point attributes. Generated meshes receive an optional, unapplied **Decimate / Collapse / 0.5** modifier by default. Point size remains editable in the point display modifier.
- **Iteration:** compatible depth and geometry caches, automatic cache size updates, scoped cache clearing, total processing time, and detailed logs.
- **English/Japanese UI:** follows Blender's interface and tooltip translation preferences.

## Requirements and tested scope

| Platform | Status |
| --- | --- |
| Windows x64 | Host compatibility tested on Blender **4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0** |
| Linux x64 | Experimental; not tested on a Linux machine |
| macOS Apple Silicon | Experimental, CPU inference; not tested on a Mac |

Blender **4.2+** is required; this release targets 4.2–5.3. Intermediate versions 4.4/5.0/5.1 and Blender 5.4+ have not been tested. Windows/Linux inference uses NVIDIA CUDA or CPU. AMD/Intel GPU inference and Apple MPS are not supported. Scene Reconstruction is experimental: inferred depth can contain errors, holes, or overlapping surfaces. Multi-view reconstruction requires a perspective camera with translation; it does not fix an inaccurate camera solve.

## Where are the AI models stored?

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
blender --factory-startup --command extension validate dist/camgeolab-0.8.0.zip
```

The repository and release ZIP contain Extension source and documentation. Model weights, Python environments, footage, `.blend` samples, research artifacts, and processing caches are not included.

## License

CamGeoLab is licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE). Downloaded libraries and model weights retain their respective upstream licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md).
