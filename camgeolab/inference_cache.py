"""Cache decoded images and neural perspective fields, independently of solve settings."""
import hashlib
import json
from pathlib import Path
import uuid

from core import UPSTREAM_COMMIT, sequence_path


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode('utf-8')).hexdigest()


def save_tensor_cache(path, data):
    import torch
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, temporary)
        temporary.replace(path)
    except Exception as exc:
        print(f'Cache write skipped: {exc}', flush=True)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def cached_inputs(job, decode, report):
    import torch
    stats = job.setdefault('_cache_stats', {})
    stats['image_hits'] = 0
    root = job.get('cache_dir') if job.get('use_cache', True) else None
    stats['enabled'] = bool(root)
    if not root:
        return decode(job)
    files = []
    for entry in job['entries']:
        source = job['source']
        path = source['path'] if source['type'] == 'MOVIE' else (
            entry.get('path') or str(sequence_path(source['path'], entry['source_index'])))
        files.append(fingerprint(path))
    key = digest({'schema': 1, 'files': files, 'source': job['source'],
                  'entries': job['entries'], 'max_edge': job.get('max_edge', 1024)})
    path = Path(root) / 'images' / (key + '.pt')
    if path.is_file():
        try:
            data = torch.load(path, map_location='cpu', weights_only=True)
            images = [image.float() / 255 for image in data['images']]
            if len(images) != len(job['entries']) or any(image.ndim != 3 for image in images):
                raise ValueError('Invalid cached image batch')
            stats['image_hits'] = len(images)
            report(job, f'Reusing {len(images)} cached image(s)', .12)
            return images, data['metadata']
        except Exception as exc:
            print(f'Image cache ignored: {exc}', flush=True)
    images, metadata = decode(job)
    save_tensor_cache(path, {'images': [(image * 255).round().to(torch.uint8) for image in images],
                             'metadata': metadata})
    return images, metadata


def install_field_cache(model, job, weights, device):
    """Replace only this model instance's forward pass; preserve upstream optimizer.

    Cache the decoder outputs before priors, camera model, and shared-lens solving.
    The forward structure matches the pinned upstream geocalib/geocalib.py.
    """
    import torch
    root = job.get('cache_dir') if job.get('use_cache', True) else None
    stats = job.setdefault('_cache_stats', {})
    stats.update(field_hits=0, field_misses=0)
    if not root:
        return
    checkpoint = Path(job['model_cache']) / 'hub/geocalib' / (weights + '.tar')
    identity = {'schema': 1, 'seed': 0, 'commit': UPSTREAM_COMMIT, 'weights': fingerprint(checkpoint),
                'torch': torch.__version__, 'device': device}
    network = model.model
    keys = ('up_field', 'latitude_field', 'up_confidence', 'latitude_confidence')

    def forward(data):
        image = data['image']
        cached, paths, missing = [], [], []
        for i in range(len(image)):
            cpu_image = image[i:i + 1].detach().cpu().contiguous()
            key = digest({**identity, 'shape': list(cpu_image.shape),
                          'pixels': hashlib.sha256(cpu_image.numpy().tobytes()).hexdigest()})
            path = Path(root) / 'fields' / (key + '.pt')
            paths.append(path)
            value = None
            if path.is_file():
                try:
                    value = torch.load(path, map_location=device, weights_only=True)
                    if set(value) != set(keys) or any(v.shape[0] != 1 for v in value.values()):
                        raise ValueError('Invalid perspective field cache')
                    stats['field_hits'] += 1
                except Exception as exc:
                    print(f'Perspective cache ignored: {exc}', flush=True)
                    value = None
            if value is None:
                missing.append(i)
            cached.append(value)
        if missing:
            subset = {'image': image if len(missing) == len(image) else image[missing]}
            features = {'hl': network.backbone(subset)['features'], 'll': network.ll_enc(subset)['features']}
            predictions = network.perspective_decoder({'features': features})
            for local, index in enumerate(missing):
                cached[index] = {k: predictions[k][local:local + 1] for k in keys}
                save_tensor_cache(paths[index], {k: v.detach().cpu() for k, v in cached[index].items()})
                stats['field_misses'] += 1
        print(f"Perspective cache: {stats['field_hits']} reused, {stats['field_misses']} computed", flush=True)
        out = {k: torch.cat([entry[k] for entry in cached]) for k in keys}
        out.update({k: data[k] for k in ('image', 'scales', 'prior_gravity', 'prior_focal', 'prior_dist', 'camera_R_rig') if k in data})
        out.update(network.optimizer(out))
        return out

    network.forward = forward
