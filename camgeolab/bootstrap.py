"""Executed by Blender's Python in a child process; never installs into Blender."""
import json
import os
from pathlib import Path
import subprocess
import ssl
import sys
import tempfile
import time
import traceback
import urllib.request
import venv
import zipfile

from core import UPSTREAM_COMMIT, write_json
from runtime_support import PACKAGES, identity, nvidia_available, setup_lock, environment_python, torch_install_options


def download(url, destination):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, Path(destination).open('wb') as target:
                while block := response.read(1024 * 1024):
                    target.write(block)
            return
        except (OSError, TimeoutError):
            if attempt == 2:
                raise ValueError('Download failed. Check the connection, proxy and certificates, then Run again')
            time.sleep(1 + attempt)


def setup(job):
    root = Path(job["runtime"])
    with setup_lock(root):
        setup_locked(job, root)


def setup_locked(job, root):
    python = environment_python(root)
    # Reject unsupported architectures before touching an existing environment.
    torch_install_options(False)
    config = root / 'pyvenv.cfg'
    config_values = {}
    if root.exists() and any(root.iterdir()) and not config.is_file():
        raise ValueError('Choose an empty directory for the dedicated environment; this folder contains unrelated files')
    if config.is_file():
        config_values = {key.strip(): value.strip() for line in config.read_text(encoding='utf-8').splitlines()
                         if '=' in line for key, value in [line.split('=', 1)]}
        version = config_values.get('version', '')
        if version and version.split('.')[:2] != [str(v) for v in sys.version_info[:2]]:
            raise ValueError('This environment uses another Python version. Choose a new empty environment directory')
    marker = root / 'geocalib_build.json'
    incomplete = config.is_file() and not marker.exists()
    marker.unlink(missing_ok=True)
    write_json(job["status"], {"message": "Creating dedicated Python environment", "progress": 0.05})
    # Refresh only when needed. Rewriting an in-use Windows venv launcher fails.
    expected_home = os.path.normcase(str(Path(sys.executable).parent.resolve()))
    previous_home = os.path.normcase(str(Path(config_values.get('home', '.')).resolve()))
    if not python.is_file() or previous_home != expected_home:
        venv.EnvBuilder(with_pip=True, symlinks=os.name != 'nt').create(root)

    def pip(*args):
        subprocess.run([str(python), "-m", "pip", '--isolated', '--no-input', "--disable-pip-version-check",
                        '--timeout', '60', '--retries', '3', *args], check=True)

    write_json(job["status"], {"message": "Installing PyTorch (first setup may take several minutes)", "progress": 0.15})
    use_cuda = sys.platform != 'darwin' and job.get('cuda', True) and nvidia_available()
    build, index, build_label = torch_install_options(use_cuda)
    # Reinstall pinned packages only if the import/device health check failed.
    repair_needed = bool(job.get('repair'))
    if incomplete and not repair_needed:
        # A model download may have failed after all dependencies were installed.
        # Probe them before needlessly reinstalling several GB of working wheels.
        probe = (f'import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); '
                 'from runtime_support import PACKAGES, configure_blender_dll_paths; '
                 'configure_blender_dll_paths(); '
                 'import torch, torchvision, cv2, numpy, kornia, matplotlib, PIL, geocalib; '
                 'from importlib.metadata import version; '
                 'assert all(version(k).split("+")[0] == v for k, v in PACKAGES.items())')
        repair_needed = subprocess.run([str(python), '-c', probe], capture_output=True).returncode != 0
    repair = ['--force-reinstall'] if repair_needed else []
    pip("install", *repair, "torch==" + PACKAGES['torch'] + build,
        "torchvision==" + PACKAGES['torchvision'] + build, "--index-url", index)
    write_json(job["status"], {"message": "Installing GeoCalib dependencies", "progress": 0.60})
    dependencies = [name + '==' + version for name, version in PACKAGES.items()
                    if name not in ('torch', 'torchvision')]
    pip("install", *dependencies)
    if repair:
        pip('install', '--force-reinstall', '--no-deps', *dependencies)
    # Some bundled Python builds (notably macOS) have no usable default CA file.
    # Reuse pip's CA bundle in that case; never disable certificate verification.
    if not os.environ.get('SSL_CERT_FILE') and not ssl.get_default_verify_paths().cafile:
        result = subprocess.run([str(python), '-c', 'from pip._vendor.certifi import where; print(where())'],
                                capture_output=True, text=True, check=True)
        bundle = Path(result.stdout.strip())
        if bundle.is_file():
            os.environ['SSL_CERT_FILE'] = str(bundle)
    with tempfile.TemporaryDirectory(prefix="geocalib_setup_") as tmp:
        archive = Path(tmp) / "source.zip"
        download(f"https://github.com/cvg/GeoCalib/archive/{UPSTREAM_COMMIT}.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        source = Path(tmp) / f"GeoCalib-{UPSTREAM_COMMIT}"
        pip("install", "--no-deps", str(source))
    pip('check')
    with (root / "requirements-validated.txt").open("w", encoding="utf-8") as freeze:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=freeze, check=True)
    write_json(job["status"], {"message": "Downloading models and checking CUDA", "progress": 0.85})
    subprocess.run([str(python), str(Path(__file__).with_name("worker.py")), job["diagnose_job"]], check=True)
    diagnostics = json.loads(Path(job['output']).read_text(encoding='utf-8'))
    if 'error' in diagnostics:
        raise ValueError(diagnostics['error'])
    write_json(marker, {'commit': UPSTREAM_COMMIT, 'identity': identity(root, sys.executable, job.get('cuda', True)),
                        'torch_build': build_label, 'device': diagnostics['device']})


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        setup(job)
    except Exception as exc:
        traceback.print_exc()
        write_json(job["output"], {"error": str(exc)})
        sys.exit(1)
