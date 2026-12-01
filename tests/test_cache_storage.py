"""Only generated files within checked cache roots may be removed."""
from pathlib import Path
import sys,tempfile,threading,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from cache_storage import inspect
HASH='a'*64


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve()
        self.paths={}
        for key,path in {'analysis':f'cache/images/{HASH}.pt','field':f'cache/fields/{HASH}.pt',
             'unknown':'cache/keep.txt','depth':f'scene_cache/{HASH}/depth.npz',
             'image':f'scene_cache/{HASH}/image.png','mesh':f'scene_mesh_cache/{HASH}/mesh.npz',
             'model':'models/model.pt','python':'runtime/python.exe','input':'input.png'}.items():
            target=self.root/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(key.encode())
            self.paths[key]=target
    def tearDown(self):self.temp.cleanup()

    def test_measure_is_read_only(self):
        result=inspect(self.root)
        self.assertEqual(result['CALIBRATION']['bytes'],len(b'analysisfieldunknown'))
        self.assertEqual(result['DEPTH']['bytes'],len(b'depthimage'))
        self.assertTrue(all(path.exists() for path in self.paths.values()))

    def test_scoped_clear(self):
        result=inspect(self.root,'CALIBRATION',True)
        self.assertEqual(result['CALIBRATION']['removed_files'],2)
        self.assertFalse(self.paths['analysis'].exists())
        self.assertTrue(self.paths['depth'].exists() and self.paths['unknown'].exists())

    def test_keep_used_image_models_runtime_and_unrelated_files(self):
        result=inspect(self.root,clear=True,protected=[self.paths['image']])
        self.assertTrue(all(self.paths[key].exists() for key in ('image','model','python','input','unknown')))
        self.assertTrue(all(not self.paths[key].exists() for key in ('analysis','field','depth','mesh')))
        self.assertEqual(result['DEPTH']['bytes'],len(b'image'))

    def test_used_sequences_keep_their_directory(self):
        inspect(self.root,clear=True,protected_dirs=[self.paths['image'].parent])
        self.assertTrue(self.paths['depth'].exists() and self.paths['image'].exists())

    def test_cancellation_never_deletes(self):
        stop=threading.Event();stop.set();inspect(self.root,clear=True,stop=stop)
        self.assertTrue(all(path.exists() for path in self.paths.values()))

    def test_symlink_escape_is_never_followed(self):
        link=self.paths['depth'].parent/'linked'
        try:link.symlink_to(self.root/'models',target_is_directory=True)
        except OSError:self.skipTest('Symlinks unavailable for this account')
        inspect(self.root,clear=True)
        self.assertTrue(self.paths['model'].exists())
        link.unlink()


if __name__=='__main__':unittest.main()
