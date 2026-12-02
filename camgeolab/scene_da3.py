"""Isolated, pinned DA3 backend. Shared scene inputs/outputs live in scene_worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import venv
import zipfile

from core import write_json
from bootstrap import download
from runtime_support import PACKAGES, environment_python, identity, nvidia_available, setup_lock, torch_install_options
from scene_config import DA3_COMMIT, DA3_MODEL, DA3_REVISION, DA3_BUILD


def build_identity(root, python, cuda):
    return {'commit': DA3_COMMIT, 'adapter': DA3_BUILD, 'identity': identity(root, python, cuda)}


def setup(job, status):
    root = Path(job['runtime'])
    with setup_lock(root):
        expected = build_identity(root, sys.executable, job['cuda'])
        marker, owner = root/'da3_build.json', root/'da3_owned.json'
        if marker.is_file() and not job.get('repair'):
            if json.loads(marker.read_text(encoding='utf-8')) == expected and environment_python(root).is_file():
                return
        if root.exists() and any(root.iterdir()):
            if not owner.is_file():
                raise ValueError('Choose an empty directory for the dedicated environment; this folder contains unrelated files')
            if json.loads(owner.read_text())['python'] != list(sys.version_info[:2]):
                raise ValueError('This environment uses another Python version. Choose a new empty environment directory')
        root.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        write_json(owner, {'commit': DA3_COMMIT, 'python': list(sys.version_info[:2])})
        status(job, 'Creating DA3 environment', .02)
        venv.EnvBuilder(with_pip=True, symlinks=os.name != 'nt').create(root)
        python = environment_python(root)

        def pip(*args):
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--no-input', '--disable-pip-version-check',
                            '--timeout', '60', '--retries', '3', *args], check=True)

        build, index, _ = torch_install_options(sys.platform != 'darwin' and job['cuda'] and nvidia_available())
        repair = ['--force-reinstall'] if job.get('repair') else []
        status(job, 'Installing DA3 dependencies', .1)
        pip('install', *repair, 'torch=='+PACKAGES['torch']+build, 'torchvision=='+PACKAGES['torchvision']+build, '--index-url', index)
        pip('install', 'numpy=='+PACKAGES['numpy'], 'opencv-python=='+PACKAGES['opencv-python'],
            'pillow=='+PACKAGES['pillow'], 'huggingface-hub==0.36.0', 'safetensors==0.8.0',
            'einops==0.8.2', 'omegaconf==2.4.0', 'addict==2.4.0', 'evo==1.38.2', 'scipy==1.16.3', 'imageio==2.37.3')
        # Install official Python sources directly: inference does not need the
        # upstream CLI/web/GS/COLMAP dependency set or its packaging Python cap.
        with tempfile.TemporaryDirectory(prefix='geocalib_da3_') as folder:
            archive = Path(folder)/'source.zip'
            download(f'https://github.com/ByteDance-Seed/Depth-Anything-3/archive/{DA3_COMMIT}.zip', archive)
            with zipfile.ZipFile(archive) as source:
                source.extractall(folder)
            source = Path(folder)/('Depth-Anything-3-'+DA3_COMMIT)
            destination = root/'da3_source'/'depth_anything_3'
            shutil.copytree(source/'src/depth_anything_3', destination, dirs_exist_ok=True)
            shutil.copy2(source/'LICENSE', root/'da3_source/LICENSE')
            # Defer unused exporters until export() is actually called. The model,
            # preprocessing, pose conditioning and depth conversion stay upstream.
            exporter = destination/'utils/export/__init__.py'
            code = exporter.read_text(encoding='utf-8')
            imports = [line for line in code.splitlines() if line.startswith(('from .', 'from depth_anything_3.utils.export.'))]
            for line in imports:
                code = code.replace(line+'\n', '')
            needle = '    if "-" in export_format:'
            if code.count(needle) != 1 or len(imports) != 6:
                raise ValueError('DA3 source layout changed; inference adapter needs review')
            code = code.replace(needle, '\n'.join('    '+line for line in imports)+'\n\n'+needle)
            exporter.write_text(code, encoding='utf-8')
        probe = (f'import sys;sys.path[:0]=[{str(Path(__file__).parent)!r},{str(root/"da3_source")!r}];'
                 'from runtime_support import configure_blender_dll_paths;configure_blender_dll_paths();'
                 'from depth_anything_3.api import DepthAnything3')
        subprocess.run([str(python), '-c', probe], check=True)
        write_json(marker, expected)


def infer(job, prepared, status):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from runtime_support import select_device
    sys.path.insert(0, str(Path(sys.prefix)/'da3_source'))
    from depth_anything_3.api import DepthAnything3
    device, warning = select_device(torch, job['device'])
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    status(job, 'Loading DA3 model', .3)
    checkpoint = snapshot_download(DA3_MODEL, revision=DA3_REVISION, cache_dir=job['model_cache'],
                                   allow_patterns=['config.json', 'model.safetensors'], local_files_only=not job['online'])
    model = DepthAnything3.from_pretrained(checkpoint).to(device).eval()
    rgbs = [item[0] for item in prepared]
    ks = np.array([[[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]] for _, _, k in prepared], dtype='float32')
    poses = np.array(job['view_extrinsics'], dtype='float32') if job['da3_mode'] == 'MULTI' else None
    if poses is not None:
        centers=np.linalg.inv(poses)[:,:3,3]
        if np.max(np.linalg.norm(centers-centers[0],axis=1))<1e-6:
            raise ValueError('DA3 scene scale requires camera translation between the sampled views')
    status(job, 'Estimating DA3 multi-view depth' if poses is not None else 'Estimating DA3 single-view depth', .55)
    torch.manual_seed(0)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    from scene_limits import memory_retry
    import gc
    def predict(resolution):
        torch.manual_seed(0)
        return model.inference(rgbs,extrinsics=poses.copy() if poses is not None else None,
                               intrinsics=ks.copy() if poses is not None else None,
                               align_to_input_ext_scale=True,process_res=resolution,
                               process_res_method='upper_bound_resize',ref_view_strategy='first',export_dir=None)
    def cleanup():
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    prediction,sampling=memory_retry(predict,job['da3_resolution'],224,lambda r:(r*.8//14)*14,
        torch.cuda.OutOfMemoryError,cleanup,
        lambda r:status(job,'GPU memory low; retrying depth at a lower resolution',.55))
    sampling['kind']='DA3'
    target = job['target_view']
    h, w = rgbs[target].shape[:2]
    # Map the network's resized image grid back to the canonical prepared image.
    # The selected resize method preserves the whole image (no crop).
    depths = np.stack([cv2.resize(np.asarray(d, dtype='float32'), (w, h), interpolation=cv2.INTER_LINEAR)
                       for d in prediction.depth])
    confidences, confidence = None, None
    if prediction.conf is not None:
        confidences = np.stack([cv2.resize(np.asarray(c, dtype='float32'), (w, h), interpolation=cv2.INTER_LINEAR)
                                for c in prediction.conf])
        confidence = confidences[target]
    if poses is not None and not np.allclose(prediction.extrinsics, poses[:, :3], rtol=1e-5, atol=1e-5):
        raise ValueError('DA3 returned poses different from the supplied cameras')
    metadata = {'da3_commit': DA3_COMMIT, 'moge_commit': None, 'model_revision': DA3_REVISION, 'backend': DA3_MODEL,
                'da3_mode': job['da3_mode'], 'views': job['views'], 'target_view': target,
                'view_extrinsics': job.get('view_extrinsics'), 'scene_units': poses is not None,
                'view_intrinsics': ks.tolist(), 'confidence_available': confidence is not None,
                'settings': {'max_edge': job['max_edge'], 'da3_resolution': job['da3_resolution'],
                             'da3_mode': job['da3_mode'], 'sample_frames': len(job['views'])},
                'depth_sampling':sampling,'inference_seconds': time.monotonic()-started,
                'peak_vram_bytes': int(torch.cuda.max_memory_allocated()) if device == 'cuda' else 0}
    bundle = {'depth': depths, 'valid': np.stack([p[1] for p in prepared]) & np.isfinite(depths) & (depths > 0),
              'intrinsics': ks, 'frames': np.array([v['entry']['frame'] for v in job['views']])}
    if poses is not None:
        bundle['extrinsics'] = poses
    if confidences is not None:
        bundle['confidence'] = confidences
    return depths[target], confidence, device, warning, metadata, bundle
