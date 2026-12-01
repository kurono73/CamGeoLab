# Release notes

**English** | [日本語](CHANGELOG.ja.md)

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
