# 使用ライブラリ・モデル

[English](THIRD_PARTY_NOTICES.md) | **日本語**

CamGeoLabのExtensionソースはGPL-3.0-or-laterです。依存パッケージ・外部ソース・モデルの重みはそれぞれの配布元から取得し、インストールZIPには同梱しません。それぞれのライセンスはExtensionのライセンスとは別に適用されます。

## 推論バックエンド

| 構成 | 固定したソース・モデル | 配布元 |
| --- | --- | --- |
| GeoCalib | ソース `1dedb29f94fc11b896c5f572005978aeebccd67f` | [公式ソース・Apache-2.0](https://github.com/cvg/GeoCalib/tree/1dedb29f94fc11b896c5f572005978aeebccd67f) |
| MoGe-2 | ソース `b942f00bdc2a2a23ebb474fbe034d487e6dcceec`、モデル `Ruicheng/moge-2-vitb-normal`、リビジョン `ca5f0e07ff01d3e5a364c1d954ed12ee1814b368` | [ソース](https://github.com/microsoft/MoGe)、[モデルカード・MIT](https://huggingface.co/Ruicheng/moge-2-vitb-normal/tree/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368) |
| Depth Anything 3 | ソース `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`、モデル `depth-anything/DA3-BASE`、リビジョン `f4a6c9b3c95e41c82048423d3493a81ec3fa810e` | [ソース](https://github.com/ByteDance-Seed/Depth-Anything-3)、[モデルカード・Apache-2.0](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) |

本Extensionが使用するDA3の重みはBASEです。別のDA3チェックポイントでは利用条件が異なる場合があり、公式に存在するすべてのモデルを導入・サポートするものではありません。

実行環境にはPyTorch／torchvision、NumPy、OpenCV、SciPy、Pillow、Kornia、Matplotlib、Hugging Face Hubなどと、各推論モデルの依存を導入します。MoGeでは[utils3d](https://github.com/EasternJournalist/utils3d)も取得します。専用のメッシュ環境では[Open3D](https://github.com/isl-org/Open3D)と[scikit-image](https://github.com/scikit-image/scikit-image)を使用します。詳細な利用条件・著作権表示は各配布パッケージのライセンス情報と公式ソースを参照してください。

固定パッケージと導入コマンドは `camgeolab/runtime_support.py`、`bootstrap.py`、`scene_worker.py`、`scene_da3.py`、`scene_mesh_worker.py` に記載しています。
