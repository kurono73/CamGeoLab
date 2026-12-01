"""Japanese localization using Blender's interface and tooltip preferences.

Keep stored results and worker logs language-neutral. Translate dynamic display
messages at draw time so changing Blender's language also updates existing data.
"""
import re
import bpy

JA = {
    'macOS uses CPU processing': 'macOSではCPUで処理します',
    'Supported platforms: Windows x64, Linux x64 and Apple Silicon macOS': '対応プラットフォームはWindows x64、Linux x64、Apple Silicon搭載macOSです',
    'Prefer the NVIDIA CUDA build when a driver is detected; otherwise install CPU. Disable to always install the CPU build': 'NVIDIAドライバーを検出した場合はCUDA版を、検出しなければCPU版を導入します。オフなら常にCPU版を導入します',
    'Creating dedicated Python environment': '専用Python環境を作成しています',
    'Installing PyTorch (first setup may take several minutes)': 'PyTorchを導入しています（初回は数分以上かかる場合があります）',
    'Installing GeoCalib dependencies': 'GeoCalibの依存ライブラリを導入しています',
    'Downloading models and checking CUDA': 'モデル取得と処理デバイスの確認をしています',
    'Another Blender is setting up this environment. Wait for it to finish, then Run again': '別のBlenderがこの環境を構築中です。完了を待ってから再実行してください',
    'Choose an empty directory for the dedicated environment; this folder contains unrelated files': 'このフォルダーには別のファイルがあります。専用環境には空のフォルダーを指定してください',
    'This environment uses another Python version. Choose a new empty environment directory': 'この環境は異なるPythonバージョン用です。新しい空の環境フォルダーを指定してください',
    'Download failed. Check the connection, proxy and certificates, then Run again': 'ダウンロードに失敗しました。接続、プロキシ、証明書を確認して再実行してください',
    'CUDA could not run. Select Auto or CPU, or update the NVIDIA driver': 'CUDAを実行できません。自動またはCPUを選択するか、NVIDIAドライバーを更新してください',
    'CUDA could not run; using CPU: {error}': 'CUDAを実行できないためCPUを使用します：{error}',
    'Dedicated Environment': '専用環境',
    'Install CUDA Build (NVIDIA)': 'CUDA版をインストール（NVIDIA）',
    'GeoCalib runs in a dedicated Python environment outside Blender': 'GeoCalibはBlender外の専用Python環境で動作します',
    'Frames': '対象フレーム', 'Automatic Samples': '自動サンプリング',
    'Current Frame': '現在のフレーム', 'Timeline Markers': 'タイムラインマーカー',
    'Custom Frames': 'フレーム指定', 'Image Folder': '画像フォルダー',
    'Range': '範囲', 'Full Clip': 'クリップ全体', 'Scene Range': 'シーン範囲',
    'Custom Range': '範囲指定', 'Samples': '取得枚数', 'Start': '開始', 'End': '終了',
    'Images': '画像フォルダー', 'Camera Model': 'カメラモデル',
    'Pinhole': 'ピンホール', 'Simple Radial': 'シンプル放射歪み',
    'Radial': '放射歪み', 'Simple Divisional': 'シンプル除算歪み',
    'Shared Lens': 'レンズを共有', 'Use Clip Sensor Width': 'クリップのセンサー幅を使用',
    'Sensor Width (mm)': 'センサー幅（mm）', 'Known Focal Length': '焦点距離を固定',
    'Focal Length (mm)': '焦点距離（mm）', 'Known Pitch / Roll': 'ピッチ／ロールを固定',
    'Pitch (degrees)': 'ピッチ（度）', 'Roll (degrees)': 'ロール（度）',
    'Device': '処理デバイス', 'Auto': '自動', 'Working Long Edge': '解析画像の長辺',
    'Avoid Poor Frames': '低品質フレームを避ける', 'Reuse Analysis Cache': '解析キャッシュを再利用',
    'Export After Calibration': '解析後に書き出す', 'Apply After Calibration': '解析後に適用',
    'Focal Length': '焦点距離', 'Tracking Lens Distortion': 'トラッキングのレンズ歪み',
    'Pitch / Roll': 'ピッチ／ロール', 'Clip Background': 'クリップ背景',
    'Render Resolution': 'レンダー解像度', 'Set Camera Position': 'カメラ位置を指定',
    'Camera Height (Z, m)': 'カメラ高さ（Z、m）', 'Subject Distance (-Y, m)': '被写体距離（−Y、m）',
    'Output': '出力先', 'Show Calibration Overlay': '解析オーバーレイを表示',
    'Horizon': '地平線', 'Up Vectors': '上方向ベクトル', 'Vector Density': 'ベクトル密度',
    'Opacity': '不透明度', 'Line Width': '線幅', 'Horizon Color': '地平線の色',
    'Up Color': '上方向ベクトルの色', 'Show Result Graph': '結果グラフを表示',
    'Graph': 'グラフ', 'Pitch': 'ピッチ', 'Roll': 'ロール', 'Focal': '焦点距離',
    'Include': '計算に含める', 'GeoCalib Environment': 'GeoCalib環境',
    'Setup / Download Models': '環境構築／モデル取得', 'Check Environment': '環境を確認',
    'Check': '確認', 'Cancel Task': '処理をキャンセル', 'Open Last Log': '直近のログを開く',
    'Run / Recalculate': '解析／再計算', 'Import Results JSON': '結果JSONを読み込む',
    'Apply Selected Result': '選択した結果を適用', 'Go to Selected Frame': '選択フレームへ移動',
    'View Selected Image': '選択した画像を表示', 'Exclude Flagged Frames': '注意フレームを除外',
    'Export Results': '結果を書き出す', 'Recalculate Included Frames': '選択フレームを再計算',
    'Workflow Presets': 'ワークフロープリセット', 'Add Workflow Preset': 'プリセットを追加',
    'Export / Import': '書き出し／読み込み', 'Environment': '環境',
    'Or select Image Folder mode': 'または画像フォルダーモードを選択してください',
    'Known values use independent estimation': '既知の値を指定すると個別推定になります',
    'Shared Lens needs multiple images': 'レンズ共有には複数の画像が必要です',
    'Use a fixed lens; disable for zooms': '固定レンズ用です。ズームではオフにしてください',
    'Known Values / Processing': '既知の値／解析設定', 'Result Notes': '結果の注意事項',
    'Undistorted': '歪み補正', 'Original': '元画像', 'Overlay Style': 'オーバーレイの外観',
    'Shared focal is a common value': '共有する焦点距離は全フレームで共通です',
    'Exclusions take effect after re-estimation': '除外は再計算後に反映されます',
    'Apply Options': '適用項目', 'Distortion: not estimated': '歪み：推定なし',
    'Distortion: k1 (polynomial)': '歪み：k1（多項式）',
    'Distortion: k1, k2 (polynomial)': '歪み：k1、k2（多項式）',
    'Distortion: k1 (division)': '歪み：k1（除算）',
    'Blender distortion model: Nuke': 'Blenderの歪みモデル：Nuke',
    'Existing distortion is retained': '既存の歪み設定を保持します',
    'none (known values)': 'なし（既知の値を使用）', 'focal': '焦点距離', 'pitch': 'ピッチ', 'roll': 'ロール',
    'shared': 'レンズ共有', 'independent': '個別推定',
    'pinhole': 'ピンホール', 'simple_radial': 'シンプル放射歪み',
    'radial': '放射歪み', 'simple_divisional': 'シンプル除算歪み',
    'Focal length differs from median': '焦点距離が中央値から外れています',
    'High orientation uncertainty': '姿勢推定の不確かさが大きいです',
    'Black frame': '黒フレーム', 'Low detail / blur': '低ディテール／ブレ',
    'Near a possible cut': 'カットの可能性がある箇所の近傍',
    'Open a clip or view a folder image': 'クリップまたはフォルダー画像を開いてください',
    'Square-pixel calibration required': '正方形ピクセルの解析結果が必要です',
    'No calibration result': '解析結果がありません',
    'Clip settings changed; recalibrate': 'クリップ設定が変わりました。再解析してください',
    'Disable Stabilized view for overlay': 'オーバーレイ表示にはスタビライズ表示をオフにしてください',
    'Unsupported display lens model': '表示中のレンズモデルには対応していません',
    'Starting...': '開始しています…', 'Cancelled; previous calibration retained': 'キャンセルしました。前の解析結果を保持します',
    'Run calibration first': '先に解析を実行してください',
    'Open a movie clip first': '先に動画クリップを開いてください',
    'Select an image folder': '画像フォルダーを選択してください',
    'No supported images in folder': 'フォルダーに対応する画像がありません',
    'No timeline markers': 'タイムラインマーカーがありません',
    'Clip image size is unavailable': 'クリップの画像サイズを取得できません',
    'Only square-pixel clips are supported. Convert anamorphic footage to square pixels first': '正方形ピクセルのクリップに対応しています。アナモルフィック素材は先に変換してください',
    'Scene camera changed during calibration; apply the result manually': '解析中にシーンカメラが変わりました。結果を手動で適用してください',
    'Clip source settings changed; run a new calibration': 'クリップの素材設定が変わりました。新しく解析してください',
    'A CamGeoLab task is already running': 'CamGeoLabの処理が実行中です',
    'Enable Allow Online Access in Blender Preferences before setup': '環境構築の前にBlenderプリファレンスのオンラインアクセスを許可してください',
    'Set up the GeoCalib environment first': '先にGeoCalibの専用環境を構築してください',
    'Model weights are missing. Run Setup / Download Models first': 'モデル重みがありません。先に環境構築／モデル取得を実行してください',
    'Open the matching clip with the original frame start and offset before importing': '読み込み前に、同じクリップを元の開始フレームとオフセットで開いてください',
    'Camera has active constraints; disable Pitch / Roll and Set Camera Position or mute the constraints first': 'カメラに有効なコンストレイントがあります。ピッチ／ロールとカメラ位置の適用をオフにするか、コンストレイントをミュートしてください',
    'Select JSON or CSV': 'JSONまたはCSVを選択してください',
    'Estimated pixels are not square; this lens cannot be applied directly': '推定されたピクセルが正方形ではないため、このレンズを直接適用できません',
    'Enable Focal Length when applying distortion at a different focal length': '異なる焦点距離の歪みを適用するには、焦点距離の適用もオンにしてください',
    'Folder results cannot be applied to a clip': 'フォルダーの結果はクリップへ適用できません',
    'Known values use independent estimation: upstream joint optimization does not support fixed focal/gravity parameters': '既知の値の指定時は個別推定します。GeoCalibの共同最適化は焦点距離／重力方向の固定に対応していません',
    'Focal length and gravity supplied: pinhole has no free parameters to estimate': '焦点距離と重力方向が指定されているため、ピンホールに推定する変数がありません',
    'Some uncertainty estimates are unavailable; displayed as N/A, never zero certainty': '一部の不確かさを取得できません。不確かさゼロとして扱わず、不明と表示します',
    'Open a clip first': '先にクリップを開いてください',
    'Include at least one result frame': '計算に含めるフレームを1つ以上選んでください',
    'Select an available export format before running': '実行前に書き出し形式を選択してください',
    'Save the .blend file or choose an absolute output folder': '.blendを保存するか、出力先を絶対パスで指定してください',
    'Evenly sample a clip range': 'クリップの指定範囲から時間的に分散してフレームを取得します',
    'Estimate the displayed frame': '現在表示しているフレームを解析します',
    'Estimate scene marker frames': 'シーンのタイムラインマーカーがあるフレームを解析します',
    'Comma-separated frames and inclusive ranges': 'カンマ区切りのフレーム番号や、両端を含む範囲を指定します',
    'Analyze images without modifying a clip': 'フォルダー画像を解析し、結果をシーンに保存します',
    'Available source range': 'クリップの利用可能な全フレームを対象にします',
    'Scene range intersected with clip': 'シーン範囲とクリップの有効範囲が重なる部分を対象にします',
    'Custom scene frame range intersected with clip': '指定範囲とクリップの有効範囲が重なる部分を対象にします',
    'No lens distortion': 'レンズ歪みを推定しません', 'One radial coefficient': '放射歪み係数k1を推定します',
    'Two radial coefficients': '放射歪み係数k1、k2を推定します', 'One division coefficient': '除算モデルの歪み係数k1を推定します',
    'Use CUDA when available': '利用可能ならCUDAを使用します', 'Require NVIDIA CUDA': 'NVIDIA CUDAを使用します。利用できなければエラーになります',
    'Use CPU': 'CPUで解析します',
    'Plot focal length in millimeters': 'フレームごとの焦点距離をmmで表示します',
    'Plot camera pitch in degrees': 'フレームごとのピッチを度で表示します',
    'Plot camera roll in degrees': 'フレームごとのロールを度で表示します',
    'Create the runtime and download the GeoCalib weights': '専用環境を作成し、GeoCalibのモデル重みを取得します',
    'Check PyTorch, device availability and model loading': 'PyTorch、処理デバイス、モデルの読み込みを確認します',
    'Include this frame in Recalculate Included Frames': '「選択フレームを再計算」の対象に含めます',
    'Directory for the dedicated GeoCalib Python environment; models and caches are stored beside it': 'GeoCalib専用Python環境の保存先です。モデルとキャッシュは隣のフォルダーに保存します',
    'Install the NVIDIA CUDA build of PyTorch; disable for a CPU-only environment': 'NVIDIA CUDA対応版のPyTorchを導入します。CPU専用環境にする場合はオフにします',
    'Choose how images or clip frames are selected for calibration': '解析する画像やクリップのフレームを選ぶ方法を指定します',
    'Choose the frame range used for automatic sampling': '自動サンプリングで取得するフレームの範囲を指定します',
    'Number of frames to estimate across the selected range; capped by available frames': '指定範囲から取得して解析する枚数です。有効なフレーム数が上限です',
    'First scene frame in the custom sampling range': '指定範囲の開始位置をシーンのフレーム番号で指定します',
    'Last scene frame in the custom sampling range, inclusive': '指定範囲の終了位置をシーンのフレーム番号で指定します。このフレームも含みます',
    'Scene frame numbers and inclusive ranges, for example 1, 10, 20-25': 'シーンのフレーム番号を指定します。例：1, 10, 20-25（範囲の両端を含む）',
    'Folder of still images to analyze; results belong to this scene': '解析する静止画のフォルダーです。結果はこのシーンに保存します',
    'Choose the lens model; Simple Radial estimates one distortion coefficient, while Pinhole estimates none': 'レンズモデルを選択します。シンプル放射歪みは歪み係数1項を推定し、ピンホールは歪みを推定しません',
    'Jointly estimate one lens from all sampled frames; disable for zooms or unrelated images': '複数フレームから共通のレンズを推定します。ズームや異なるレンズの画像ではオフにします',
    'Use the sensor width from the current clip tracking camera when converting focal length to millimeters': '焦点距離をmmへ換算する際に、クリップのトラッキングカメラのセンサー幅を使用します',
    'Physical sensor width used to convert focal length from pixels to millimeters; does not change the estimated pixel focal length': '焦点距離をピクセルからmmへ換算するセンサーの実寸幅です。推定するピクセル焦点距離には影響しません',
    'Fix the focal length to a known value instead of estimating it': '焦点距離を推定せず、既知の値に固定します',
    'Known focal length in millimeters, using the selected sensor width': '指定したセンサー幅に対応する既知の焦点距離（mm）です',
    'Fix pitch and roll to known values instead of estimating them': 'ピッチとロールを推定せず、既知の値に固定します',
    'Known camera pitch in degrees, in the GeoCalib convention': 'GeoCalibの角度規約に基づく既知のピッチ角（度）です',
    'Known camera roll in degrees, in the GeoCalib convention': 'GeoCalibの角度規約に基づく既知のロール角（度）です',
    'Choose automatic GPU selection, NVIDIA CUDA, or CPU processing': 'GPUの自動選択、NVIDIA CUDA、CPUから処理方法を選びます',
    'Limit image size to control memory; values are converted back to source pixels': '解析画像の長辺を制限してメモリー使用量を抑えます。結果は元画像のピクセル単位に換算します',
    'Inspect extra candidates and prefer detailed frames away from black frames and possible cuts': '候補を多めに調べ、黒フレームやカット近傍を避けてディテールのあるフレームを優先します',
    'Reuse matching cached images and neural analysis, then solve with the current settings; missing or incompatible cache data is computed automatically. Disable to run fresh analysis': '条件の一致する取得画像とニューラル解析を再利用し、現在の設定で再計算します。キャッシュがない部分や条件の合わない部分は自動で解析します。オフなら新規解析します',
    'Write the enabled result formats to the output folder after successful calibration': '解析完了後、有効にした形式で結果を出力先へ書き出します',
    'Apply the first result to the tracking camera, scene camera and clip display after calibration': '解析完了後、先頭の結果をトラッキングカメラ、シーンカメラ、クリップ表示に適用します',
    'Apply the estimated focal length and sensor width to the clip and scene camera; reset the principal point and camera shift to the image center': '推定した焦点距離とセンサー幅をクリップとシーンカメラへ適用し、主点とカメラシフトを画像中央に戻します',
    'Apply estimated distortion and enable undistorted display; reset the Clip principal point and scene camera shift to the image center; unavailable for Pinhole': '推定した歪みを適用して歪み補正表示をオンにし、Clipの主点とシーンカメラのシフトを画像中央に戻します。ピンホールでは使用できません',
    "Apply selected frame's gravity while preserving camera heading; no location or yaw estimation": 'カメラの水平方向を維持し、選択フレームの重力方向を適用します。位置やヨー角は推定しません',
    'Add or update the clip as a camera background with Fit framing, full opacity and back display; enable undistortion when distortion is applied': 'クリップ背景を追加または更新し、フィット・不透明度1.0・背面表示に設定します。歪み適用時には背景の歪み補正もオンにします',
    'Set render dimensions to the source image size, with square pixels and 100 percent scale': 'レンダー解像度を元画像サイズに合わせ、正方形ピクセル・100%に設定します',
    'Set a manual world-space camera position; this is not estimated by GeoCalib': 'ワールド座標のカメラ位置を手動指定します。GeoCalibが推定した位置ではありません',
    'Manual camera Z position in world units; not an estimated height': '手動で設定するカメラのZ位置です（ワールド単位）。推定した高さではありません',
    'Manual camera distance along negative world Y; not an estimated subject distance': 'ワールドの−Y方向に手動で配置する距離です。推定した被写体距離ではありません',
    'Folder for result files; an empty value uses the saved blend file directory': '結果ファイルの保存先です。空欄の場合は保存済み.blendと同じフォルダーを使用します',
    'Export calibration results and metadata as JSON, which can be imported again': '解析結果とメタデータを、再読み込み可能なJSONで書き出します',
    'Export a table of per-frame calibration values as CSV; CSV cannot be imported': 'フレームごとの解析値をCSVの表で書き出します。CSVは読み込みできません',
    'Draw the horizon and up vectors for the displayed calibrated frame, following the undistorted display': '表示中の解析済みフレームの地平線と上方向ベクトルを描画します。歪み補正表示に追従します',
    'Draw the estimated horizon in the Clip Editor': '推定した地平線をクリップエディターに描画します',
    'Draw projected world-up directions across the image': '画像上に投影したワールドの上方向をベクトルで描画します',
    'Number of up-vector samples along each image axis': '画像の各軸に沿って配置する上方向ベクトルの数です',
    'Opacity of the calibration overlay lines': '解析オーバーレイの線の不透明度です',
    'Width of the calibration overlay lines in pixels': '解析オーバーレイの線幅（ピクセル）です',
    'Color of the estimated horizon': '推定した地平線の表示色です',
    'Color of the projected up vectors': '上方向ベクトルの表示色です',
    'Plot per-frame calibration values and highlight the selected result and flagged frames': 'フレームごとの解析値をグラフにし、選択した結果と注意フレームを強調します',
    'Calibration value to plot across the result frames': '結果フレームのグラフに表示する解析値です',
    'Prepare the dedicated environment and model weights, or check the installed runtime': '専用環境とモデル重みを準備、または導入済み環境を確認します',
    'Stop the running task and retain the previous calibration results': '実行中の処理を停止し、前の解析結果を保持します',
    'Open the log from the most recently started task': '最後に開始した処理のログを開きます',
    'Analyze the selected source frames with the current settings; reuse compatible cache data when enabled': '現在の設定で対象フレームを解析します。キャッシュ再利用がオンなら、条件の合うデータを再利用します',
    'Load previously exported JSON results for the matching clip or image folder without running inference': '同じクリップや画像フォルダーの書き出し済みJSON結果を、推定せずに読み込みます',
    'Apply the selected calibration result using Apply Options; always reset the Clip principal point and scene camera shift to the image center': '選択した解析結果を適用項目に従って反映し、Clipの主点とシーンカメラのシフトは必ず画像中央に戻します',
    'Open the selected folder image in the Clip Editor without applying camera settings': 'カメラ設定を適用せず、選択したフォルダー画像をクリップエディターに開きます',
    'Uncheck flagged result frames; recalculate included frames to update the solve': '注意フレームのチェックを外します。選択フレームを再計算すると解析結果に反映されます',
    'Write the current stored results in the enabled JSON and CSV formats': '保存されている現在の結果を、有効にしたJSON／CSV形式で書き出します',
    'Move the scene and Clip Editor display to the selected calibration frame': 'シーンとクリップエディターの表示を選択した解析フレームへ移動します',
    'Save the current calibration, application and display settings as a Blender preset': '現在の解析・適用・表示設定をBlender標準プリセットに保存します',
    'Remove the active workflow preset': '選択中のワークフロープリセットを削除します',
    'Recalculate only checked result frames with the current settings; reuse compatible analysis cache when enabled': 'チェックした結果フレームのみを現在の設定で再計算します。キャッシュ再利用がオンなら条件の合う解析データを再利用します',
    'Reusing {count} cached image(s)': '取得画像のキャッシュ{count}枚を再利用中',
    '{count} samples from {total} candidates': '{total}候補から{count}枚を取得',
    '{count} image(s)': '{count}枚の画像',
    'Sensor width: {width} mm': 'センサー幅：{width} mm',
    '{count} frame(s), {model}, {mode}': '{count}フレーム、{model}、{mode}',
    'Reused: {images} image(s), {fields} analysis result(s)': 'キャッシュ再利用：画像{images}枚、ニューラル解析{fields}件',
    'Focal: {value}': '焦点距離：{value}', 'Pitch: {value}': 'ピッチ：{value}', 'Roll: {value}': 'ロール：{value}',
    'FoV H {horizontal}° / V {vertical}°': '画角 水平{horizontal}°／垂直{vertical}°',
    'Focal range: {low}–{high} mm': '焦点距離の範囲：{low}〜{high} mm',
    'Result model: {model}': '結果のモデル：{model}', 'Estimates: {values}': '推定項目：{values}',
    '{value} (uncertainty N/A)': '{value}（不確かさ不明）',
    'No result for frame {frame}': 'フレーム{frame}の結果がありません',
    'CamGeoLab {label} | {display}': 'CamGeoLab {label}｜{display}',
    'Complete: {count} frame(s). Auto-applied frame {frame}': '完了：{count}フレーム。フレーム{frame}を自動適用しました',
    'Complete: {count} frame(s). Select a result to apply': '完了：{count}フレーム。適用する結果を選択してください',
    'Complete: {count} frame(s)': '完了：{count}フレーム',
    'Ready: {device}': '準備完了：{device}', 'Failed: {error}': '失敗：{error}',
    'Reading {label} ({progress})': '読み込み中：{label}（{progress}）',
    'Loading {weights} model on {device}': '{device}で{weights}モデルを読み込み中',
    'Loading {weights} model': '{weights}モデルを読み込み中',
    'Estimating {label} ({count} image(s))': '推定中：{label}（{count}枚）',
    'shared lens': '共有レンズ', 'Preparing environment...': '環境を準備しています…',
    'Applied frame {frame} to clip and scene camera': 'フレーム{frame}をクリップとシーンカメラへ適用しました',
    'Imported {count} results': '{count}件の結果を読み込みました',
    'Exported {count} files to {folder}': '{count}ファイルを書き出しました：{folder}',
    'Exported {count} files': '{count}ファイルを書き出しました',
    'Export failed: {error}': '書き出し失敗：{error}',
    'Frame {frame} is outside the available clip': 'フレーム{frame}はクリップの有効範囲外です',
    'Clip file is missing: {path}': 'クリップファイルが見つかりません：{path}',
    'Complete; automatic application skipped: {error}': '完了。自動適用をスキップしました：{error}',
    'Automatic application skipped: {error}': '自動適用をスキップしました：{error}',
    'Automatic export failed: {error}': '自動書き出しに失敗しました：{error}',
}

from .scene_translations import JA as SCENE_JA
JA.update(SCENE_JA)

_PATTERNS = []
for source in JA:
    if '{' not in source:
        continue
    parts = re.split(r'(\{\w+\})', source)
    pattern = ''.join('(?P<' + part[1:-1] + '>.+?)' if part.startswith('{') else re.escape(part) for part in parts)
    _PATTERNS.append((re.compile(pattern), source))


def text(message):
    """Translate complete runtime messages without altering saved documents."""
    translated = bpy.app.translations.pgettext_iface(message)
    if translated != message:
        return translated
    for separator in ('. Exported ', '. Export failed: '):
        if separator in message:
            head, tail = message.split(separator, 1)
            joiner = ' / ' if bpy.app.translations.pgettext_iface('Export Results') != 'Export Results' else '. '
            return text(head) + joiner + text(separator[2:] + tail)
    for pattern, source in _PATTERNS:
        match = pattern.fullmatch(message)
        if match:
            translated = bpy.app.translations.pgettext_iface(source)
            if translated != source:
                return translated.format(**{key: text(value) for key, value in match.groupdict().items()})
    if '; ' in message:
        return '; '.join(text(part) for part in message.split('; '))
    if ', ' in message:
        return ', '.join(text(part) for part in message.split(', '))
    return message


def register(package):
    bpy.app.translations.register(package, {'ja_JP': {(context, source): target
        for source, target in JA.items() for context in ('*', 'Operator')}})


def unregister(package):
    bpy.app.translations.unregister(package)
