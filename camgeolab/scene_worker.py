"""Isolated MoGe-2 inference and source/depth preparation. Never imports bpy."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import ssl
import sys
import tempfile
import traceback
import venv
import uuid
import zipfile

from core import write_json
from runtime_support import (PACKAGES, configure_blender_dll_paths, environment_python,
                             nvidia_available, setup_lock, select_device, torch_install_options, identity)
from bootstrap import download
from scene_config import MOGE_COMMIT, MODEL, MODEL_REVISION

configure_blender_dll_paths()
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')


def status(job, message, progress):
    print(message, flush=True)
    write_json(job['status'], {'message': message, 'progress': progress})


def setup(job):
    if job.get('backend') == 'DA3':
        from scene_da3 import setup as setup_da3
        return setup_da3(job, status)
    root = Path(job['runtime'])
    with setup_lock(root):
        marker = root/('scene_io.json' if job.get('io_only') else 'moge_build.json')
        expected = {'commit': 'scene-io-v1' if job.get('io_only') else MOGE_COMMIT,
                    'identity': identity(root, sys.executable, job['cuda'])}
        if marker.is_file() and not job.get('repair'):
            try:
                if json.loads(marker.read_text(encoding='utf-8')) == expected and environment_python(root).is_file():
                    return
            except (ValueError, OSError):
                pass
        if root.exists() and any(root.iterdir()):
            # Only repair this tool's environment, never an arbitrary selected folder.
            if not (root/'moge_owned.json').is_file():
                raise ValueError('Choose an empty directory for the dedicated environment; this folder contains unrelated files')
            owner = json.loads((root/'moge_owned.json').read_text(encoding='utf-8'))
            if owner.get('python') != list(sys.version_info[:2]):
                raise ValueError('This environment uses another Python version. Choose a new empty environment directory')
        root.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        write_json(root/'moge_owned.json', {'commit': MOGE_COMMIT, 'python': list(sys.version_info[:2])})
        status(job, 'Creating image I/O environment' if job.get('io_only') else 'Creating MoGe environment', .02)
        venv.EnvBuilder(with_pip=True, symlinks=os.name != 'nt').create(root)
        python = environment_python(root)

        def pip(*args):
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--no-input', '--disable-pip-version-check',
                            '--timeout', '60', '--retries', '3', *args], check=True)

        if job.get('io_only'):
            pip('install', 'numpy=='+PACKAGES['numpy'], 'opencv-python=='+PACKAGES['opencv-python'])
            probe = f'import sys;sys.path.insert(0,{str(Path(__file__).parent)!r});from runtime_support import configure_blender_dll_paths;configure_blender_dll_paths();import cv2,numpy'
            subprocess.run([str(python), '-c', probe], check=True)
            write_json(marker, expected)
            return

        build, index, _label = torch_install_options(sys.platform != 'darwin' and job['cuda'] and nvidia_available())
        status(job, 'Installing MoGe dependencies', .1)
        repair = ['--force-reinstall'] if job.get('repair') else []
        pip('install', *repair, 'torch=='+PACKAGES['torch']+build, 'torchvision=='+PACKAGES['torchvision']+build, '--index-url', index)
        pip('install', 'numpy=='+PACKAGES['numpy'], 'opencv-python=='+PACKAGES['opencv-python'],
            'pillow=='+PACKAGES['pillow'], 'matplotlib=='+PACKAGES['matplotlib'],
            'scipy==1.16.3', 'huggingface-hub==0.36.0', 'trimesh==4.11.0', 'requests==2.32.5', 'tqdm==4.67.1')
        if repair:
            pip('install', '--force-reinstall', '--no-deps', 'numpy=='+PACKAGES['numpy'],
                'opencv-python=='+PACKAGES['opencv-python'], 'scipy==1.16.3')
        if not os.environ.get('SSL_CERT_FILE') and not ssl.get_default_verify_paths().cafile:
            probe = subprocess.run([str(python), '-c', 'import certifi; print(certifi.where())'],
                                   capture_output=True, text=True, check=True)
            if Path(probe.stdout.strip()).is_file():
                os.environ['SSL_CERT_FILE'] = probe.stdout.strip()
        # Inference-only installation: avoid the upstream training/web UI dependencies.
        sources = [('EasternJournalist/utils3d', '3fab839f0be9931dac7c8488eb0e1600c236e183'),
                   ('microsoft/MoGe', MOGE_COMMIT)]
        with tempfile.TemporaryDirectory(prefix='geocalib_moge_') as folder:
            for repo, commit in sources:
                archive = Path(folder)/(repo.split('/')[-1]+'.zip')
                download(f'https://github.com/{repo}/archive/{commit}.zip', archive)
                with zipfile.ZipFile(archive) as source:
                    source.extractall(folder)
                pip('install', '--no-deps', str(Path(folder)/(repo.split('/')[-1]+'-'+commit)))
        # Test actual imports before claiming this inference-only environment is ready.
        probe = f'import sys;sys.path.insert(0,{str(Path(__file__).parent)!r});from runtime_support import configure_blender_dll_paths;configure_blender_dll_paths();from moge.model.v2 import MoGeModel'
        subprocess.run([str(python), '-c', probe], check=True)
        write_json(marker, expected)


def read_source(shot):
    import cv2
    import numpy as np
    from core import sequence_path
    source, entry = shot['source'], shot['entry']
    if source['type'] == 'MOVIE':
        capture = cv2.VideoCapture(source['path'])
        try:
            if not capture.isOpened():
                raise ValueError('Cannot open source movie')
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, entry['source_index']):
                raise ValueError('Cannot seek source movie')
            ok, image = capture.read()
            if not ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES)-entry['source_index']-1) > .5:
                raise ValueError('Could not decode the exact source frame')
        finally:
            capture.release()
    else:
        path = Path(source['frame_path']) if source.get('frame_path') else sequence_path(source['path'], entry['source_index'])
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError('Cannot read source image')
    return image


def prepare(job):
    import cv2
    import numpy as np
    from scene_geometry import raw_pixels
    shot=job['snapshot'];source=shot['source']
    image=read_source(shot)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError('Unsupported source image channels')
    image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError('Non-finite source image pixels')
        image = np.clip(image, 0, 1)
        image = (np.where(image <= .0031308, 12.92*image, 1.055*image**(1/2.4)-.055)*255).round().astype('uint8')
    elif image.dtype != np.uint8:
        image = (image.astype('float32')*(255/np.iinfo(image.dtype).max)).round().astype('uint8')
    if image.shape[:2] != (source['height'], source['width']):
        raise ValueError('Decoded image dimensions differ from the clip')
    ratio = min(1, job['max_edge']/max(image.shape[:2]))
    if ratio < 1:
        image = cv2.resize(image, (round(image.shape[1]*ratio), round(image.shape[0]*ratio)), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    sx, sy = w/shot['source']['width'], h/shot['source']['height']
    fx, fy, cx, cy = shot['intrinsics']
    yy, xx = np.mgrid[:h, :w]
    ideal = np.stack(((xx+.5)/sx+cx-shot['source']['width']/2,
                      (yy+.5)/sy+cy-shot['source']['height']/2), -1)
    raw = raw_pixels(ideal, shot['lens'])
    mx, my = (raw[..., 0]*sx-.5).astype('float32'), (raw[..., 1]*sy-.5).astype('float32')
    valid = np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
    rgb = cv2.remap(image, np.nan_to_num(mx, nan=-1), np.nan_to_num(my, nan=-1), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT)
    intrinsics = [fx*sx, fy*sy, w/2, h/2]
    return rgb, valid, intrinsics


def run(job):
    if job['action']=='mesh_setup':
        from scene_mesh_worker import mesh_environment
        mesh_environment(job,status)
        write_json(job['output'],{'ready':True})
        status(job,'Reconstruction packages ready',1)
        return
    if job['action']=='reconstruct':
        from scene_mesh_worker import run as run_mesh
        return run_mesh(job,status)
    if job['action']=='fuse':
        from scene_fusion_worker import run as run_fusion
        return run_fusion(job,status,prepare)
    import cv2
    import numpy as np
    rgb, valid, intrinsics = prepare(job)
    h, w = rgb.shape[:2]
    normal = None
    confidence, metadata, bundle = None, {}, None
    device, warning = 'external', None
    if job.get('backend') == 'DA3':
        from scene_da3 import infer
        prepared = [(rgb, valid.copy(), intrinsics)]
        for view in job['views'][1:]:
            prepared.append(prepare(dict(job, snapshot=view)))
        all_views,all_poses=job['views'],job.get('view_extrinsics')
        if job.get('quality_sampling'):
            import torch
            from quality import assess
            torch.set_num_threads(min(8,os.cpu_count() or 1))
            status(job,'Selecting sample frames',.2)
            # Assess candidates one at a time; retaining every full-resolution
            # float tensor multiplies RAM use before inference even starts.
            images=(torch.from_numpy(p[0].copy()).permute(2,0,1).float()/255 for p in prepared)
            _candidates,indices=assess(images,[v['entry'] for v in all_views],job['sample_count'],job.get('include_endpoints',False))
        else:
            indices=list(range(len(prepared)))
        if len(indices)>15:
            raise ValueError('Select at most 15 frames for DA3')
        target=indices[0]
        indices=[target]+[i for i in indices if i!=target]
        prepared=[prepared[i] for i in indices]
        job=dict(job,views=[all_views[i] for i in indices],view_extrinsics=[all_poses[i] for i in indices] if all_poses is not None else None,
                 snapshot=all_views[target],target_view=0)
        rgb,valid,intrinsics=prepared[0]
        h,w=rgb.shape[:2]
        depth, confidence, device, warning, metadata, bundle = infer(job, prepared, status)
        metadata.update(sampling_views=all_views,sampling_extrinsics=all_poses,snapshot=job['snapshot'])
    elif job['action'] == 'import':
        path = Path(job['depth_file'])
        if path.suffix.lower() == '.npy':
            depth = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                depth = archive['depth'].copy()
        else:
            depth = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            if depth is None:
                raise ValueError('Cannot read depth image')
            if depth.ndim == 3:
                depth = depth[..., 0]
        if depth.ndim != 2 or depth.dtype.kind not in 'fiu':
            raise ValueError('Depth must be a numeric two-dimensional Z-depth map')
        # External input is an undistorted original-size image, in original pixel coordinates.
        if depth.shape != (job['snapshot']['source']['height'], job['snapshot']['source']['width']):
            raise ValueError('External depth dimensions must match the original clip')
        fx, fy, cx, cy = job['snapshot']['intrinsics']
        yy, xx = np.mgrid[:h, :w]
        mx = ((xx+.5)*depth.shape[1]/w+cx-depth.shape[1]/2-.5).astype('float32')
        my = ((yy+.5)*depth.shape[0]/h+cy-depth.shape[0]/2-.5).astype('float32')
        depth = cv2.remap(depth.astype('float32'), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    else:
        import torch
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        from moge.model.v2 import MoGeModel
        from huggingface_hub import hf_hub_download
        device, warning = select_device(torch, job['device'])
        status(job, 'Loading MoGe-2 model', .35)
        checkpoint = hf_hub_download(MODEL, 'model.pt', revision=MODEL_REVISION,
                                     cache_dir=job['model_cache'], local_files_only=not job['online'])
        model = MoGeModel.from_pretrained(checkpoint).to(device).eval()
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().to(device)/255
        status(job, 'Estimating depth', .55)
        torch.manual_seed(0)
        from scene_limits import memory_retry
        import gc
        def predict(level):
            torch.manual_seed(0)
            return model.infer(tensor,fov_x=math.degrees(2*math.atan(w/(2*intrinsics[0]))),
                               resolution_level=level,use_fp16=device=='cuda')
        def cleanup():
            gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
        result,sampling=memory_retry(predict,job['resolution'],0,lambda level:level-1,
            torch.cuda.OutOfMemoryError,cleanup,
            lambda level:status(job,'GPU memory low; retrying depth at a lower resolution',.55))
        sampling['kind']='MOGE';metadata['depth_sampling']=sampling
        depth = result['depth'].detach().cpu().numpy()
        valid &= result['mask'].detach().cpu().numpy().astype(bool)
        if result.get('normal') is not None:
            normal = result['normal'].detach().cpu().numpy().astype('float32')
    valid &= np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError('No valid depth pixels')
    folder = Path(job['result_dir'])
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder/(uuid.uuid4().hex+'.npz')
    maps = {'depth': depth.astype('float32'), 'valid': valid, 'intrinsics': intrinsics}
    if normal is not None:
        maps['normal'] = normal
    if confidence is not None:
        maps['confidence'] = confidence
    np.savez_compressed(temporary, **maps)
    temporary.replace(folder/'depth.npz')
    if bundle is not None:
        temporary = folder/(uuid.uuid4().hex+'.npz')
        np.savez_compressed(temporary, **bundle)
        temporary.replace(folder/'views.npz')
        metadata['view_depths'] = str(folder/'views.npz')
    ok, encoded = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError('Could not create projection texture')
    temporary = folder/(uuid.uuid4().hex+'.png')
    encoded.tofile(temporary)
    temporary.replace(folder/'image.png')
    if bundle is not None:
        view_results = []
        for index, (view_rgb, _view_valid, k) in enumerate(prepared):
            frame = job['views'][index]['entry']['frame']
            view_folder = folder if index == job['target_view'] else folder/'views'/str(frame)
            if index != job['target_view']:
                view_folder.mkdir(parents=True, exist_ok=True)
                values = {'depth': bundle['depth'][index], 'valid': bundle['valid'][index], 'intrinsics': k}
                if 'confidence' in bundle:
                    values['confidence'] = bundle['confidence'][index]
                temporary = view_folder/(uuid.uuid4().hex+'.npz')
                np.savez_compressed(temporary, **values)
                temporary.replace(view_folder/'depth.npz')
                ok, encoded = cv2.imencode('.png', cv2.cvtColor(view_rgb, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise ValueError('Could not create projection texture')
                temporary = view_folder/(uuid.uuid4().hex+'.png')
                encoded.tofile(temporary)
                temporary.replace(view_folder/'image.png')
            view_results.append({'snapshot': job['views'][index], 'key': job['key']+':'+str(frame),
                                 'depth': str(view_folder/'depth.npz'), 'texture': str(view_folder/'image.png'),
                                 'intrinsics': k, 'target_view': index,
                                 'valid_pixels': int(bundle['valid'][index].sum())})
        metadata['view_results'] = view_results
    document = {'snapshot': job['snapshot'], 'key': job['key'], 'depth': str(folder/'depth.npz'),
                              'texture': str(folder/'image.png'), 'intrinsics': intrinsics,
                              'width': w, 'height': h, 'valid_pixels': int(valid.sum()),
                              'backend': 'external' if job['action'] == 'import' else MODEL,
                              'model_revision': MODEL_REVISION if job['action'] != 'import' else None,
                              'moge_commit': MOGE_COMMIT if job['action'] != 'import' else None,
                              'device': device, 'warning': warning, 'normal_available': normal is not None,
                              'settings': {'max_edge': job['max_edge'], 'resolution': job['resolution']},
                              'conventions': 'Z depth; CV camera coordinates (right, down, forward); pixel centers; centered undistorted texture'}
    document.update(metadata)
    write_json(job['output'], document)
    status(job, 'Depth ready', 1)


if __name__ == '__main__':
    job = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    try:
        if job['action'] == 'setup':
            setup(job)
            write_json(job['output'], {'ready': True})
        else:
            run(job)
    except Exception as exc:
        traceback.print_exc()
        write_json(job['output'], {'error': str(exc)})
        sys.exit(1)
