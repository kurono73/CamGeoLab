# Portable tests / 移植可能なテスト

[English overview](../README.md) | [日本語概要](../README.ja.md)

These tests use synthetic arrays and temporary files. They do not install model runtimes, download weights, open private sample blends, or modify Blender preferences. NumPy is required; installer tests otherwise use the Python standard library. They can run with a Python environment that already contains NumPy, including Blender's bundled Python.

```sh
python -m unittest discover -s tests -p "test_*.py"
```

Published tests cover endpoint selection, exclusion-mask frame mapping, point sampling/color conversion, camera/frame conventions, depth-grid geometry, depth refinement, runtime setup failure handling, and conservative cache file deletion. A symlink test is skipped when the account cannot create symlinks. This portable suite does not run AI inference or replace Blender host/render/real-footage validation.

Windows host compatibility was separately checked during development on Blender 4.2.4, 4.3.1, 4.5.1, 5.2.0, and 5.3.0. Private footage, full development environments, sample blends, and the associated local research/evaluation scripts are not part of this public repository.

## 日本語

公開するテストは合成データと一時ファイルを使用します。モデル環境の導入・重みの取得・非公開blendの読み込み・Blender設定の変更は行いません。NumPyが必要です。NumPyを含むPython環境（Blender付属Pythonなど）で上記コマンドを実行できます。

端点選択、除外マスクのフレーム対応、点群の生成と色変換、カメラ座標・フレーム、深度グリッド、深度整合、インストール失敗時の処理、キャッシュ削除範囲を確認します。シンボリックリンクを作成できないアカウントでは対応テストをスキップします。AI推論・Blenderホスト・レンダー・実写評価を代替するテストではありません。

開発時のWindowsホスト互換性確認はBlender 4.2.4／4.3.1／4.5.1／5.2.0／5.3.0です。非公開素材・環境・サンプルblendと、それらに依存する研究／評価スクリプトは公開対象外です。
