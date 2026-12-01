# CamGeoLab

[English](README.md) | **日本語**

**カメラのキャリブレーション／画像からのメッシュ・点群生成**

CamGeoLabは、独立した2つの工程を持つ無料のBlender Extensionです。

| 工程 | 機能 | 場所 |
| --- | --- | --- |
| **Calibration** | 1枚の静止画・1フレームから、GeoCalibで焦点距離・放射歪み・Pitch／Rollを推定 | Movie Clip Editor → 左Toolbar（**T**）→ CamGeoLab |
| **Scene Reconstruction** | 1枚の画像・1フレームとシーンカメラから、推定深度を使って色付きメッシュ・点群の概形を素早く生成 | 3D View → Sidebar（**N**）→ CamGeoLab |

トラッキング済みカメラから直接再構成を開始できます。先にCalibrationを実行する必要はありません。Calibrationはレンズと姿勢の推定であり、カメラの動きをトラッキングする機能ではありません。

どちらの工程も、1枚の静止画・動画の1フレームから使用できます。移動するトラッキング済みカメラが必要なのは複数視点の融合で、単一フレームの再構成はシーンカメラがあれば開始できます。

## ダウンロードと導入

1. [Releases](https://github.com/kurono73/CamGeoLab/releases)から **[camgeolab-0.8.0.zip](https://github.com/kurono73/CamGeoLab/releases/download/v0.8.0/camgeolab-0.8.0.zip)** をダウンロードします。
2. Blenderの **Preferences → Get Extensions → Install from Disk** からZIPを選択します。
3. 初回は **Allow Online Access** を有効にし、工程・設定を選んでRun上部に出るインストール案内からパッケージを準備します。
4. 準備後に **Run** で解析します。深度モデルの重みは初回の深度推定時に取得します。

インストールにはリリースに添付したZIPを使用してください。GitHubの自動生成する **Source code (zip)** はリポジトリのソースで、Extensionのインストール用ZIPではありません。利用者側でPythonやGitを別途導入する必要はありません。依存ライブラリはBlender本体ではなく専用環境へインストールします。

## 主な機能

- **Calibration**：1枚の静止画・1フレームから使用可能。**レンズ共有オン**では同一のレンズ設定で撮影した複数フレームをまとめ、レンズ推定のばらつきを抑えられます。**オフ**ではフレームごとに独立して推定し、ズームなど焦点距離が変わる素材にも対応します。Pinhole／Simple Radial（初期値）／Radial／Simple Divisional、既知の値の指定、標準プリセット、JSON／CSV書き出しとJSON読み込みに対応。焦点距離・歪み・姿勢はAIによる推定値のため、実際のカメラと異なる場合があります。結果を確認し、必要に応じて調整してください。
- **入力**：Blender標準の **Image／Movie Clip**。静止画・連番・動画、開始フレーム・オフセット、カメラ下絵からの取り込みに対応。
- **Scene Reconstruction**：1枚の画像・1フレーム、または複数視点からメッシュ／点群／両方を生成。初期値は **DA3-BASE** で、MoGe-2と外部Z深度も選択可能です。Movie Clipのトラッキング設定を使ったレンズ歪み補正にも対応します。推定深度を基にシーンの下地やプロジェクション用の概形を素早く作る用途に向き、形状や細部の精度は深度推定とカメラの整合に左右されます。AI推定のため、実際とは異なる形状・欠損・面の重複が生じる場合があります。
- **複数視点の統合**：評価済みカメラ、画像対応による深度補正、移動物候補の検査、除外マスク、不可視面削除。ボリューム融合と深度グリッド（高速）を切り替え可能。
- **初期設定**：自動5フレーム・Balanced・統合背景・ボリューム融合。画像補正と不可視面削除もオン。自動取得では「開始・終了を含める」も選択可能。
- **生成物**：編集可能なメッシュ・UV・マテリアル・点属性。メッシュには初期値で未適用の **Decimate／Collapse／0.5** を追加。点群のサイズは生成後もモディファイアで調整可能。
- **調整と管理**：深度・ジオメトリのキャッシュ再利用、容量の自動計測・種類別クリア、合計処理時間、詳細ログ。
- **英語・日本語UI**：Blenderのインターフェース／ツールチップの翻訳設定に連動。

## 対応環境と確認範囲

| 環境 | 状態 |
| --- | --- |
| Windows x64 | Blender **4.2.4／4.3.1／4.5.1／5.2.0／5.3.0** でホスト互換性を確認 |
| Linux x64 | 実験対応・実機未検証 |
| macOS Apple Silicon | 実験対応・CPU処理・実機未検証 |

Blender **4.2以降**が必要で、このリリースの対象は4.2～5.3です。途中の4.4／5.0／5.1と5.4以降は実機未検証です。Windows／LinuxはNVIDIA CUDAまたはCPUを使用します。AMD／Intel GPU、Apple MPSには対応していません。Scene Reconstructionは実験機能で、深度推定の誤差・欠損・面の重複が残る場合があります。複数視点には位置が移動する透視投影カメラが必要で、カメラSolveの誤りを修正する機能ではありません。

## 校正AI・深度AIのデータはどこに入る？

既定のデータ保存先は以下です。

| OS | 保存先 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\CamGeoLab\` |
| macOS | `~/Library/Application Support/CamGeoLab/` |
| Linux | `$XDG_DATA_HOME/CamGeoLab/`、未設定時は `~/.local/share/CamGeoLab/` |

校正用GeoCalibの重みは **`models/hub/geocalib/`**、深度用は **`models/da3/`** と **`models/moge/`** に保存します。Python実行環境と処理キャッシュは、同じ保存先の別フォルダーです。Preferencesの **Dedicated Environment**（専用環境）で実行環境の位置を指定し、その隣にモデルとキャッシュを保存します。**「キャッシュをクリア」ではモデルと実行環境は削除しません。** Extensionを削除しても、取得したデータは自動削除されません。

フォルダー構成、Blenderごとの実行環境名、保存先変更については[日本語ガイド](camgeolab/README.ja.md)を参照してください。

## ドキュメント

- [日本語ガイド](camgeolab/README.ja.md) · [User guide](camgeolab/README.md)
- [変更履歴](CHANGELOG.ja.md) · [Release notes](CHANGELOG.md)
- [使用ライブラリ・モデル](THIRD_PARTY_NOTICES.ja.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
- [移植可能なテスト](tests/README.md)

## ソースからのビルド

BlenderをPATHに登録している場合：

```powershell
.\build.ps1 -Blender blender
```

Blenderのコマンドから直接ビルドする場合：

```sh
blender --factory-startup --command extension build --source-dir camgeolab --output-dir dist
blender --factory-startup --command extension validate dist/camgeolab-0.8.0.zip
```

リポジトリと配布ZIPに含まれるのはExtensionのソースとドキュメントです。モデル重み・Python環境・素材・サンプルblend・研究用データ・処理キャッシュは含めません。

## ライセンス

CamGeoLabは **GPL-3.0-or-later** です。[LICENSE](LICENSE)を参照してください。取得するライブラリやモデルの利用条件は、それぞれの配布元のライセンスに従います。[使用ライブラリ・モデル](THIRD_PARTY_NOTICES.ja.md)にリンクをまとめています。
