# Release notes

**English** | [日本語](CHANGELOG.ja.md)

## 0.8.3

- Fix Volume Fusion stopping when default resolution exceeds the voxel limit. Automatically fit the grid to the limit without cropping scene coverage.
- Fit dense depth-grid meshes and point clouds to their vertex/point budgets; retain all selected views and report effective settings.
- Retry DA3/MoGe inference at lower resolution after GPU memory exhaustion. Keep camera inputs, views, model and device; report failure if the minimum cannot fit.
- Preserve the specific child mesh-worker error instead of replacing it with a generic subprocess failure. Validate impossible supporting-view settings before processing.
- Reduce temporary RAM use in sample quality assessment and Blender image reads. Reuse existing depth when only mesh settings change.

## 0.8.2

- Corrected the English/Japanese user guides and installation instructions; removed pre-publication migration instructions. Guide installation examples now refer to the latest release. Installation ZIPs omit user guides; documentation remains on GitHub. Added measured model/runtime sizes. No functional changes.

## 0.8.1

- Unified Calibration and Scene Reconstruction user presets as native header popovers; fixed reconstruction preset saving after the mask input change. Applying a calibration result always recenters the Clip principal point and scene camera shift, including Pinhole; estimation alone preserves them. Documented GeoCalib optical-center limitations.
- Scene Reconstruction uses Blender-native lens correction, including Brown and all Nuke coefficients. Correction maps are cached and reused.
- Exclusion masks now use native Image or Movie Clip inputs with their own sequence timing. Image masks are already undistorted; Clip masks receive Blender lens correction.
- Show mask/input Clip timing and lens differences with explicit one-way synchronization; retain tracking data. Warn separately about dimension mismatches.
- Windows native correction and mask timing checked on Blender 4.2.4, 4.3.1, 4.5.1, 5.2.0 and 5.3.0. AI model inference was not rerun for this update.

## 0.8.0 — Initial public release

- Independent GeoCalib camera calibration and depth reconstruction workflows.
- Native Image/MovieClip inputs with sequence timing and camera background import.
- DA3-BASE multi-view reconstruction; optional MoGe-2 or external Z-depth.
- Volume Fusion and Depth Grid (Fast), exclusion masks with input-frame numbering and inversion, image refinement, and hidden surface filtering.
- Mesh, colored point cloud, or both; editable point radius multiplier and optional Collapse Decimate at 0.5.
- Automatic sample selection with optional start/end inclusion, native workflow presets, English/Japanese UI, and bilingual documentation.
- Separate cache categories, background size accounting, scoped clearing, total run time, and unified logs.
- Cache tasks recover after loading another blend. Shared image timing can be explicitly made single-user.
- Automatic calibration backgrounds use opacity 1.0, Depth Back, and Fit.

Windows host compatibility checks cover Blender 4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0. Linux/macOS support is experimental. Reconstruction remains experimental; not every host/version combination has had a fresh model installation and full real-footage inference test.
