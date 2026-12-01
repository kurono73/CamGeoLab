"""Installer failure paths without modifying the real inference environment."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

SOURCE = Path(__file__).resolve().parents[1] / 'camgeolab'
sys.path.insert(0, str(SOURCE))
import bootstrap
import runtime_support as runtime


class RuntimeTests(unittest.TestCase):
    def test_platform_paths_and_torch_wheels(self):
        home = Path('home').resolve()
        self.assertEqual(runtime.default_runtime_path('darwin', {}, home), home/'Library/Application Support/CamGeoLab/runtime')
        self.assertEqual(runtime.default_runtime_path('linux', {}, home), home/'.local/share/CamGeoLab/runtime')
        self.assertEqual(runtime.default_runtime_path('linux', {}, home, (4, 2)), home/'.local/share/CamGeoLab/runtime-blender-4.2')
        self.assertEqual(runtime.default_runtime_path('linux', {}, home, (5, 2)), home/'.local/share/CamGeoLab/runtime-blender-5.2')
        self.assertEqual(runtime.default_runtime_path('linux', {}, home, (5, 3)), home/'.local/share/CamGeoLab/runtime')
        self.assertEqual(runtime.default_runtime_path('linux', {'XDG_DATA_HOME': 'relative'}, home), home/'.local/share/CamGeoLab/runtime')
        self.assertEqual(runtime.default_runtime_path('linux', {'XDG_DATA_HOME': str(home/'data')}, home), home/'data/CamGeoLab/runtime')
        self.assertEqual(runtime.environment_python(home, 'darwin'), home/'bin/python')
        self.assertEqual(runtime.environment_python(home, 'linux'), home/'bin/python')
        self.assertEqual(runtime.environment_python(home, 'win32'), home/'Scripts/python.exe')
        self.assertEqual(runtime.torch_install_options(True, 'darwin', 'arm64'), ('', 'https://pypi.org/simple', 'macos-cpu'))
        self.assertEqual(runtime.torch_install_options(True, 'linux', 'x86_64')[0], '+cu128')
        self.assertEqual(runtime.torch_install_options(False, 'linux', 'x86_64')[0], '+cpu')
        with self.assertRaises(ValueError):
            runtime.torch_install_options(False, 'darwin', 'x86_64')
        with self.assertRaises(ValueError):
            runtime.torch_install_options(False, 'linux', 'aarch64')
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder)
            (prefix/'bin').mkdir()
            python = prefix/'bin/python3.13'
            python.touch()
            python.chmod(0o755)
            self.assertEqual(runtime.find_blender_python(prefix, 'darwin', (3, 13)), str(python))
            python.unlink()
            python = prefix/'bin/python3'
            python.touch()
            python.chmod(0o755)
            self.assertEqual(runtime.find_blender_python(prefix, 'linux', (3, 13)), str(python))

    def test_posix_cancellation_stops_process_group(self):
        process = Mock(pid=123, poll=Mock(return_value=None))
        with patch.object(runtime.os, 'killpg', create=True) as killpg:
            runtime.stop_process_tree(process, windows=False)
            killpg.assert_called_once_with(123, runtime.signal.SIGTERM)
        process.wait.side_effect = [subprocess.TimeoutExpired('worker', 5), 0]
        with patch.object(runtime.os, 'killpg', create=True) as killpg, patch.object(runtime.signal, 'SIGKILL', 9, create=True):
            runtime.stop_process_tree(process, windows=False)
            self.assertEqual(killpg.call_args_list[-1].args, (123, 9))

    def test_lock_exclusion_and_release(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / '環境'
            script = "import sys; sys.path.insert(0,sys.argv[1]); from runtime_support import setup_lock\ntry:\n with setup_lock(sys.argv[2]): pass\nexcept ValueError: sys.exit(42)"
            with runtime.setup_lock(root):
                result = subprocess.run([sys.executable, '-c', script, str(SOURCE), str(root)], timeout=10)
                self.assertEqual(result.returncode, 42)
            result = subprocess.run([sys.executable, '-c', script, str(SOURCE), str(root)], timeout=10)
            self.assertEqual(result.returncode, 0)
            with runtime.setup_lock(root):
                pass

    def test_device_fallback_and_explicit_cuda(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        self.assertEqual(runtime.select_device(torch), ('cpu', None))
        torch.cuda.is_available.return_value = True
        torch.ones.side_effect = RuntimeError('unsupported GPU')
        device, warning = runtime.select_device(torch)
        self.assertEqual(device, 'cpu')
        self.assertIn('unsupported GPU', warning)
        with self.assertRaises(ValueError):
            runtime.select_device(torch, 'CUDA')
        self.assertEqual(runtime.select_device(torch, 'CPU'), ('cpu', None))

    def test_driver_query_failures_choose_cpu_build(self):
        with patch.object(runtime.subprocess, 'run', side_effect=FileNotFoundError):
            self.assertFalse(runtime.nvidia_available())
        with patch.object(runtime.subprocess, 'run', return_value=Mock(returncode=0, stdout='GPU\n')):
            self.assertTrue(runtime.nvidia_available())

    def test_macos_installer_uses_unsuffixed_pypi_wheels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'runtime'
            job = {'runtime': str(root), 'status': str(Path(folder)/'status.json'), 'cuda': True}
            commands = []

            def create(_builder, destination):
                destination.mkdir()

            def run(command, **kwargs):
                commands.append(command)
                if 'install' in command and ('numpy==' + runtime.PACKAGES['numpy']) in command:
                    raise RuntimeError('stop before download')
                return Mock(returncode=0)

            with patch.object(bootstrap.sys, 'platform', 'darwin'), patch.object(runtime.platform, 'machine', return_value='arm64'), \
                 patch.object(bootstrap.venv.EnvBuilder, 'create', create), patch.object(bootstrap.subprocess, 'run', run), \
                 patch.object(bootstrap, 'nvidia_available') as nvidia:
                with self.assertRaisesRegex(RuntimeError, 'stop before download'):
                    bootstrap.setup(job)
                nvidia.assert_not_called()
            torch_command = commands[0]
            self.assertEqual(torch_command[0], str(root/'bin/python'))
            self.assertIn('torch==2.11.0', torch_command)
            self.assertIn('torchvision==0.26.0', torch_command)
            self.assertIn('https://pypi.org/simple', torch_command)
            self.assertFalse(any('+cpu' in arg or '+cu128' in arg for arg in torch_command))
            self.assertFalse((root/'geocalib_build.json').exists())

    def test_download_retry_and_failure(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bootstrap.time, 'sleep'):
            target = Path(folder) / 'source.zip'
            with patch.object(bootstrap.urllib.request, 'urlopen', side_effect=[TimeoutError(), io.BytesIO(b'zip')]) as request:
                bootstrap.download('https://example.invalid/source.zip', target)
                self.assertEqual(target.read_bytes(), b'zip')
                self.assertEqual(request.call_count, 2)
                self.assertEqual(request.call_args.kwargs['timeout'], 60)
            with patch.object(bootstrap.urllib.request, 'urlopen', side_effect=TimeoutError()) as request:
                with self.assertRaisesRegex(ValueError, 'Download failed'):
                    bootstrap.download('https://example.invalid/source.zip', target)
                self.assertEqual(request.call_count, 3)

    def test_marker_only_after_diagnosis_and_cpu_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / '環境'
            job = {'runtime': str(root), 'status': str(Path(folder)/'status.json'),
                   'output': str(Path(folder)/'output.json'), 'diagnose_job': str(Path(folder)/'diagnose.json'), 'cuda': True}
            commands = []
            fail = True

            def create(_builder, destination):
                destination.mkdir(parents=True, exist_ok=True)
                (destination/'pyvenv.cfg').write_text('version = ' + '.'.join(str(v) for v in sys.version_info[:3]), encoding='utf-8')

            def download(_url, destination):
                with zipfile.ZipFile(destination, 'w') as archive:
                    archive.writestr(f'GeoCalib-{bootstrap.UPSTREAM_COMMIT}/setup.py', '')

            def run(command, **kwargs):
                commands.append(command)
                if '-c' in command:
                    return Mock(returncode=1)  # Existing dependencies fail the repair probe.
                if any(str(part).endswith('worker.py') for part in command):
                    if fail:
                        raise subprocess.CalledProcessError(1, command)
                    Path(job['output']).write_text(json.dumps({'device': 'cpu'}))
                return Mock(returncode=0)

            with patch.object(bootstrap.venv.EnvBuilder, 'create', create), patch.object(bootstrap, 'download', download), \
                 patch.object(bootstrap.ssl, 'get_default_verify_paths', return_value=Mock(cafile='trusted')), \
                 patch.object(runtime.platform, 'machine', return_value='AMD64'), \
                 patch.object(bootstrap, 'nvidia_available', return_value=False), patch.object(bootstrap.subprocess, 'run', run):
                with self.assertRaises(subprocess.CalledProcessError):
                    bootstrap.setup(job)
                self.assertFalse((root/'geocalib_build.json').exists())
                self.assertTrue(any('torch==2.11.0+cpu' in command for command in commands))
                fail = False
                commands.clear()
                bootstrap.setup(job)
                marker = json.loads((root/'geocalib_build.json').read_text(encoding='utf-8'))
                self.assertEqual(marker['device'], 'cpu')
                self.assertEqual(marker['identity'], runtime.identity(root, sys.executable, True))
                self.assertTrue(any('--force-reinstall' in command for command in commands))

    def test_unrelated_folder_and_python_mismatch_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'unrelated'
            root.mkdir()
            document = root / 'keep.txt'
            document.write_text('keep')
            with self.assertRaisesRegex(ValueError, 'unrelated files'):
                bootstrap.setup_locked({}, root)
            self.assertEqual(document.read_text(), 'keep')
            (root/'pyvenv.cfg').write_text('version = 0.0.0')
            with self.assertRaisesRegex(ValueError, 'another Python version'):
                bootstrap.setup_locked({}, root)
            self.assertEqual(document.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
