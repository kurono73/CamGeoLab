# Third-party software and models

**English** | [日本語](THIRD_PARTY_NOTICES.ja.md)

CamGeoLab's Extension source is GPL-3.0-or-later. Third-party packages, source repositories, and model weights are downloaded from their respective distributors and are not bundled in the install ZIP. Their licenses remain applicable independently of the Extension license.

## Inference backends

| Component | Pinned source / model | Upstream |
| --- | --- | --- |
| GeoCalib | Source `1dedb29f94fc11b896c5f572005978aeebccd67f` | [Project and Apache-2.0 license](https://github.com/cvg/GeoCalib/tree/1dedb29f94fc11b896c5f572005978aeebccd67f) |
| MoGe-2 | Source `b942f00bdc2a2a23ebb474fbe034d487e6dcceec`; model `Ruicheng/moge-2-vitb-normal`, revision `ca5f0e07ff01d3e5a364c1d954ed12ee1814b368` | [Source](https://github.com/microsoft/MoGe), [model card / MIT](https://huggingface.co/Ruicheng/moge-2-vitb-normal/tree/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368) |
| Depth Anything 3 | Source `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`; model `depth-anything/DA3-BASE`, revision `f4a6c9b3c95e41c82048423d3493a81ec3fa810e` | [Source](https://github.com/ByteDance-Seed/Depth-Anything-3), [model card / Apache-2.0](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) |

DA3-BASE is the checkpoint selected by this Extension. Licenses of other DA3 checkpoints may differ; their availability does not mean they are installed or supported here.

Runtime packages include PyTorch/torchvision, NumPy, OpenCV, SciPy, Pillow, Kornia, Matplotlib, Hugging Face Hub, and backend-specific inference dependencies. MoGe setup also fetches [utils3d](https://github.com/EasternJournalist/utils3d). The separate mesh environment uses [Open3D](https://github.com/isl-org/Open3D) and [scikit-image](https://github.com/scikit-image/scikit-image). See the installed distributions' license metadata and the upstream repositories for complete terms and notices.

Package versions and setup commands are recorded in `camgeolab/runtime_support.py`, `bootstrap.py`, `scene_worker.py`, `scene_da3.py`, and `scene_mesh_worker.py`.
