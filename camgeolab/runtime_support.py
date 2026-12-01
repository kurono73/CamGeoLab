"""Small runtime checks shared by Blender and the external installer."""
from contextlib import contextmanager
import os
import platform
from pathlib import Path
import signal
import subprocess
import sys

RUNTIME_SCHEMA = 1
PACKAGES = {'torch': '2.11.0', 'torchvision': '0.26.0', 'numpy': '2.3.5' if sys.version_info < (3, 12) else '2.5.4',
            'opencv-python': '4.13.0.92', 'kornia': '0.8.3',
            'matplotlib': '3.10.8', 'pillow': '13.0.0'}
_dll_handles = []


def configure_blender_dll_paths():
    """Older Windows builds keep stable-ABI Python DLLs beside blender.exe."""
    if os.name != 'nt' or _dll_handles:
        return
    prefix = Path(sys.base_prefix)
    for directory in (prefix / 'bin', prefix.parent.parent):
        if directory.is_dir() and any(directory.glob('python*.dll')):
            _dll_handles.append(os.add_dll_directory(str(directory)))


def default_runtime_path(system=None, environ=None, home=None, blender_version=None):
    system = system or sys.platform
    environ = os.environ if environ is None else environ
    home = Path.home() if home is None else Path(home)
    if system == 'win32':
        base = Path(environ.get('LOCALAPPDATA', home))
    elif system == 'darwin':
        base = home / 'Library/Application Support'
    else:
        candidate = Path(environ.get('XDG_DATA_HOME', ''))
        base = candidate if candidate.is_absolute() else home / '.local/share'
    name = 'runtime'
    if blender_version and tuple(blender_version[:2]) != (5, 3):
        name = f'runtime-blender-{blender_version[0]}.{blender_version[1]}'
    return base / 'CamGeoLab' / name


def environment_python(root, system=None):
    return Path(root) / ('Scripts/python.exe' if (system or sys.platform) == 'win32' else 'bin/python')


def find_blender_python(prefix, system=None, version=None):
    system = system or sys.platform
    version = version or sys.version_info[:2]
    names = ['python.exe'] if system == 'win32' else [f'python{version[0]}.{version[1]}', 'python3', 'python']
    for name in names:
        candidate = Path(prefix) / 'bin' / name
        if candidate.is_file() and (system == 'win32' or os.access(candidate, os.X_OK)):
            return str(candidate)
    raise ValueError(f'Blender Python not found: {Path(prefix) / "bin"}')


def torch_install_options(cuda, system=None, machine=None):
    system = system or sys.platform
    machine = (machine or platform.machine()).lower()
    if system == 'darwin' and machine in ('arm64', 'aarch64'):
        # macOS wheels have no +cpu suffix and are distributed through PyPI.
        return '', 'https://pypi.org/simple', 'macos-cpu'
    if system in ('win32', 'linux') and machine in ('amd64', 'x86_64'):
        build = '+cu128' if cuda else '+cpu'
        return build, 'https://download.pytorch.org/whl/' + ('cu128' if cuda else 'cpu'), build
    raise ValueError('Supported platforms: Windows x64, Linux x64 and Apple Silicon macOS')


def stop_process_tree(process, windows=None):
    if process.poll() is not None:
        return
    windows = os.name == 'nt' if windows is None else windows
    if windows:
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True)
    else:
        # Worker/installer starts a new session, shared by pip and download children.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if windows:
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=20)


def identity(root, base_python, cuda):
    return {'schema': RUNTIME_SCHEMA, 'runtime': os.path.normcase(str(Path(root).resolve())),
            'platform': sys.platform, 'machine': platform.machine().lower(),
            'base_python': os.path.normcase(str(Path(base_python).resolve())),
            'python_version': list(sys.version_info[:2]), 'cuda_requested': bool(cuda),
            'packages': PACKAGES}


def nvidia_available():
    """A driver query avoids downloading the CUDA build on CPU-only machines."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=10,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def select_device(torch, requested='AUTO'):
    """Validate a kernel before choosing CUDA; Auto can safely use the CPU."""
    if requested == 'CPU':
        return 'cpu', None
    try:
        if not torch.cuda.is_available():
            if requested == 'AUTO':
                return 'cpu', None
            raise RuntimeError('CUDA is unavailable')
        (torch.ones(4, device='cuda') * 2).sum().item()
        return 'cuda', None
    except Exception as exc:
        if requested == 'CUDA':
            raise ValueError('CUDA could not run. Select Auto or CPU, or update the NVIDIA driver') from exc
        return 'cpu', f'CUDA could not run; using CPU: {exc}'


@contextmanager
def setup_lock(root):
    """OS locks are released even if the installer is cancelled or killed."""
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    path = root.with_name(root.name + '.setup.lock')
    with path.open('a+b') as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Another Blender is setting up this environment. Wait for it to finish, then Run again') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
