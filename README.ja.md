# CamGeoLab

[English](README.md) | **日本語**

**カメラのキャリブレーション／画像からのメッシュ・点群生成**

CamGeoLabは、独立した2つの工程を持つ無料のBlender Extensionです。

| 工程 | 機能 | 場所 |
| --- | --- | --- |
| **Calibration**（キャリブレーション） | 1枚の静止画・1フレームから、GeoCalibで焦点距離・放射歪み・Pitch／Rollを推定 | Movie Clip Editor → 左Toolbar（**T**）→ CamGeoLab |
| **Scene Reconstruction**（シーン再構成） | 1枚の画像・1フレームとシーンカメラから、推定深度を使って色付きメッシュ・点群の概形を素早く生成 | 3D View → Sidebar（**N**）→ CamGeoLab |

トラッキング済みカメラから直接再構成を開始できます。先にCalibrationを実行する必要はありません。Calibrationはレンズと姿勢の推定であり、カメラの動きをトラッキングする機能ではありません。

どちらの工程も、1枚の静止画・動画の1フレームから使用できます。移動するトラッキング済みカメラが必要なのは複数視点の融合で、単一フレームの再構成はシーンカメラがあれば開始できます。

主な用途は次の3つです。

- **カメラ情報のない素材の画角推定・ガイド生成**：FIX撮影、ストックフッテージ、AI生成素材などからCalibrationで画角の近似値を推定し、Scene Reconstructionで単一フレームのガイド形状を作成します。
- **カメラトラッキングの初期値づくり**：トラッキング前に画角・放射歪みを推定し、トラッキング側のSolve／Refineで調整するための初期値として使用します。
- **トラッキング済みカメラからの高速なガイドモデル生成**：既存カメラと選択フレームから、レイアウトやプロジェクション向けの簡易メッシュ・点群を、処理速度を重視して作成します。

AI生成素材では物理的に一貫したカメラやシーンが成立しない場合もあるため、推定値・形状は見た目を合わせるための近似ガイドとして扱います。

## ダウンロードと導入

1. [Releases](https://github.com/kurono73/CamGeoLab/releases)から **[camgeolab-0.8.3.zip](https://github.com/kurono73/CamGeoLab/releases/download/v0.8.3/camgeolab-0.8.3.zip)** をダウンロードします。
2. Blenderの **Preferences → Get Extensions → Install from Disk** からZIPを選択します。
3. 初回は **Allow Online Access** を有効にし、工程・設定を選んでRun上部に出るインストール案内からパッケージを準備します。
4. 準備後に **Run** で解析します。深度モデルの重みは初回の深度推定時に取得します。

インストールにはリリースに添付したZIPを使用してください。GitHubの自動生成する **Source code (zip)** はリポジトリのソースで、Extensionのインストール用ZIPではありません。利用者側でPythonやGitを別途導入する必要はありません。依存ライブラリはBlender本体ではなく専用環境へインストールします。

## 主な機能

### Calibration

1枚の静止画・動画の1フレームから、GeoCalibで焦点距離・レンズ歪み・Pitch／Rollを推定します。

- **入力**：**Movie Clip EditorのMovieClip**。静止画もMovieClipとして読み込み、推定した歪みをBlenderのクリップレンズと補正表示へ反映できます。Image／Movie Clipの入力切り替えはScene Reconstruction側の機能です。
- **光学中心**：画像中央に固定され、GeoCalibでは中心ずれの推定・補正はできません。解析結果を適用すると、Pinholeを含めClipの主点とシーンカメラのシフトを0へ戻します。
- **カメラモデル**：Pinhole／Simple Radial（初期値）／Radial／Simple Divisional。
- **固定のレンズ設定**：**Shared Lens**（レンズを共有）オンで同一設定の複数フレームをまとめ、レンズ推定のばらつきを抑えます。
- **ズーム・焦点距離が変わる素材**：共有をオフにして、選択フレームごとに独立推定します。
- **設定と結果**：既知の値の指定、Blender標準プリセット、JSON／CSV書き出しとJSON読み込み。

カメラの値はAIによる推定のため、実際のカメラと異なる場合があります。結果を確認し、必要に応じて調整してください。

### Scene Reconstruction

推定深度を基に、シーンの下地やプロジェクション用の概形を素早く作成します。1枚の画像・1フレームとシーンカメラから開始でき、トラッキング済みカメラがあれば複数視点の融合も使えます。

- **入力**：Blender標準の **Image／Movie Clip**。静止画・連番・動画、開始フレーム・オフセット、カメラ下絵からの取り込みに対応。
- **Clipの歪み補正**：Blender標準のPolynomial／Division／Nuke（アナモフィック係数を含む）／Brownで補正。Image入力は補正済みとして扱います。正方形ピクセル素材が必要です。
- **深度の取得**：初期値は **DA3-BASE**。単画像用のMoGe-2と外部Z深度も選択でき、メッシュ／色付き点群／両方を生成。
- **複数視点の統合**：評価済みカメラ、画像対応による深度補正、移動物候補の検査、除外マスク、不可視面削除。Volume Fusion（ボリューム融合）とDepth Grid (Fast)（深度グリッド（高速））を切り替え可能。
- **初期設定**：自動5フレーム・Balanced・統合背景・Volume Fusion。画像補正と不可視面削除もオン。自動取得では`Include Start / End`（開始・終了を含める）も選択可能。
- **処理量の自動調整**：視点とカメラ設定を保ってメッシュ・点群の密度を内部上限へ調整し、GPUメモリ不足時は低解像度で深度推定を再試行します。
- **生成物**：編集可能なメッシュ・UV・マテリアル・点属性。メッシュには初期値で未適用の **Decimate／Collapse／0.5** を追加。点群のサイズは生成後もモディファイアで調整可能。

深度推定から概形を素早く作る用途を重視しており、形状や細部の精度は推定深度とカメラの整合に左右されます。AI推定のため、実際とは異なる形状・欠損・面の重複が生じる場合があります。

### 共通機能

- 処理キャッシュの再利用、容量の自動計測・種類別クリア、合計処理時間、詳細ログ。
- Blenderのインターフェース／ツールチップの翻訳設定に連動する英語・日本語UI。

## 対応環境と確認範囲

| 環境 | 状態 |
| --- | --- |
| Windows x64 | Blender **4.2.4／4.3.1／4.5.1／5.2.0／5.3.0** でホスト互換性を確認 |
| Linux x64 | 実験対応・実機未検証 |
| macOS Apple Silicon | 実験対応・CPU処理・実機未検証 |

Blender **4.2以降**が必要で、このリリースの対象は4.2～5.3です。途中の4.4／5.0／5.1と5.4以降は実機未検証です。Windows／LinuxはNVIDIA CUDAまたはCPUを使用します。AMD／Intel GPU、Apple MPSには対応していません。Scene Reconstructionは実験機能で、深度推定の誤差・欠損・面の重複が残る場合があります。複数視点には位置が移動する透視投影カメラが必要で、カメラSolveの誤りを修正する機能ではありません。

## 校正AI・深度AIのデータはどこに入る？

導入後のモデル＋実行環境は、Windows／CUDA環境で **Calibration＋DA3＋メッシュ化が約11GB**、MoGe-2も含めると **約17GB** でした。モデル重みだけなら合計約1.2GBです。処理キャッシュと素材は別途必要です。機能別の内訳は[日本語ガイド](camgeolab/README.ja.md)を参照してください。

既定のデータ保存先は以下です。

| OS | 保存先 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\CamGeoLab\` |
| macOS | `~/Library/Application Support/CamGeoLab/` |
| Linux | `$XDG_DATA_HOME/CamGeoLab/`、未設定時は `~/.local/share/CamGeoLab/` |

校正用GeoCalibの重みは **`models/hub/geocalib/`**、深度用は **`models/da3/`** と **`models/moge/`** に保存します。Python実行環境と処理キャッシュは、同じ保存先の別フォルダーです。Preferencesの **Dedicated Environment**（専用環境）で実行環境の位置を指定し、その隣にモデルとキャッシュを保存します。**`Clear Cache`（キャッシュをクリア）ではモデルと実行環境は削除しません。** Extensionを削除しても、取得したデータは自動削除されません。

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
blender --factory-startup --command extension validate dist/camgeolab-0.8.3.zip
```

ユーザーガイドはGitHubで公開します。配布ZIPにはExtensionのコード・Manifest・LICENSEを含み、ガイドは同梱しません。モデル重み・Python環境・素材・サンプルblend・研究用データ・処理キャッシュは含めません。

## ライセンス

CamGeoLabは **GPL-3.0-or-later** です。[LICENSE](LICENSE)を参照してください。取得するライブラリやモデルの利用条件は、それぞれの配布元のライセンスに従います。[使用ライブラリ・モデル](THIRD_PARTY_NOTICES.ja.md)にリンクをまとめています。
