# Portable tests / 移植可能なテスト

[English overview](../README.md) | [日本語概要](../README.ja.md)

These tests use synthetic arrays and temporary files. They do not install model runtimes, download weights, open private sample blends, or modify Blender preferences. NumPy is required; installer tests otherwise use the Python standard library. They can run with a Python environment that already contains NumPy, including Blender's bundled Python.

```sh
python -m unittest discover -s tests -p "test_*.py"
```

Published tests cover endpoint selection, exclusion-mask frame mapping, point sampling/color conversion, camera/frame conventions, depth-grid geometry, depth refinement, runtime setup failure handling, and conservative cache file deletion. A symlink test is skipped when the account cannot create symlinks. This portable suite does not run AI inference or replace Blender host/render/real-footage validation.

Resource-limit tests additionally cover bounded volume grids, mesh/point sampling budgets, anchor distribution, GPU-OOM retry control, early support-count validation, and preservation of child-worker error messages.

Windows host compatibility was separately checked during development on Blender 4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0. Private footage, full development environments, sample blends, and the associated local research/evaluation scripts are not part of this public repository.

The self-contained native lens/mask host check runs separately (requires Blender with Cycles):

```sh
blender --background --factory-startup --python-exit-code 1 --python tests/blender_native_lens_masks.py
blender --background --factory-startup --python-exit-code 1 --python tests/blender_presets_center.py
```

It creates synthetic mask sequences and native correction maps under `test_output/`, starts factory-background Blender children, and checks all four lens models, cache reuse, ImageUser timing, and one-way Clip synchronization without changing tracks or the working scene. No packages or AI weights are installed. An optional `-- --io-python=/path/to/existing/runtime/python` also checks actual image preparation using an existing NumPy/OpenCV environment.

The second check saves, loads, and removes uniquely named presets through Blender's native popover routes, then verifies optical-center reset on result application (including Pinhole) and preservation after calculation with automatic application disabled. Temporary preset files are removed; existing presets and saved user preferences are untouched.

## 日本語

公開するテストは合成データと一時ファイルを使用します。モデル環境の導入・重みの取得・非公開blendの読み込み・Blender設定の変更は行いません。NumPyが必要です。NumPyを含むPython環境（Blender付属Pythonなど）で上記コマンドを実行できます。

端点選択、除外マスクのフレーム対応、点群の生成と色変換、カメラ座標・フレーム、深度グリッド、深度整合、インストール失敗時の処理、キャッシュ削除範囲を確認します。シンボリックリンクを作成できないアカウントでは対応テストをスキップします。AI推論・Blenderホスト・レンダー・実写評価を代替するテストではありません。

開発時のWindowsホスト互換性確認はBlender 4.2.4／4.3.1／4.5.1／5.2.0／5.3.0です。非公開素材・環境・サンプルblendと、それらに依存する研究／評価スクリプトは公開対象外です。

標準レンズ補正とマスクのホストテストは上記の別コマンドで実行します。合成連番と補正マップを`test_output/`へ作成し、4種類のモデル・キャッシュ再利用・ImageUserのタイミング・トラックを保持するClip設定同期を確認します。作業シーンやユーザー設定は保存せず、依存パッケージやAI重みも導入しません。
