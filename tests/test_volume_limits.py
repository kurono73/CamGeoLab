"""Grid limits preserve coverage; child worker errors retain their cause."""
from pathlib import Path
import json,subprocess,sys,tempfile,unittest
from unittest.mock import patch,Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_volume_grid import volume_grid,MAX_VOXELS
import scene_mesh_worker


class VolumeLimits(unittest.TestCase):
    def test_default_resolution_fits_full_cubic_bounds(self):
        lower=np.array([-5.,-3.,-2.]);upper=lower+10
        origin,spacing,shape,info=volume_grid(lower,upper,640)
        self.assertGreater(info['requested_voxel_count'],MAX_VOXELS)
        self.assertLessEqual(info['voxel_count'],MAX_VOXELS)
        self.assertTrue(info['resolution_limited'])
        self.assertTrue((origin<=lower-2*spacing).all())
        self.assertTrue((origin+(shape-1)*spacing>=upper+2*spacing-1e-10).all())
        _,_,_,higher=volume_grid(lower,upper,info['effective_resolution']+1,max_voxels=10**12)
        self.assertGreater(higher['voxel_count'],MAX_VOXELS)

    def test_small_or_thin_grid_keeps_requested_density(self):
        for upper,resolution in (([10,10,10],128),([100,1,1],640)):
            origin,spacing,shape,info=volume_grid([0,0,0],upper,resolution)
            self.assertEqual(info['effective_resolution'],resolution)
            self.assertFalse(info['resolution_limited'])
            self.assertAlmostEqual(spacing,max(upper)/resolution)

    def test_degenerate_axis_and_large_coordinates(self):
        lower=np.array([100000.,-50000.,30.]);upper=lower+[20,0,10]
        origin,spacing,shape,info=volume_grid(lower,upper,768,max_voxels=50000)
        self.assertLessEqual(info['voxel_count'],50000)
        self.assertTrue((origin+(shape-1)*spacing>=upper).all())

    def test_invalid_grid_fails_without_allocating(self):
        for lower,upper,resolution,limit in (([0]*3,[0]*3,640,MAX_VOXELS),([0]*3,[1]*3,0,MAX_VOXELS),([0]*3,[np.nan,1,1],640,MAX_VOXELS),([0]*3,[1]*3,640,1)):
            with self.assertRaises(ValueError):volume_grid(lower,upper,resolution,limit)

    def test_child_error_survives_parent_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'output.json'
            output.write_text('{"error":"stale error"}')
            job=dict(settings=dict(output='MESH'),output=str(output))
            def child(*args,**kwargs):
                self.assertFalse(output.exists())
                output.write_text(json.dumps({'error':'Specific reconstruction failure'}))
                return subprocess.CompletedProcess([],1)
            with patch.object(scene_mesh_worker,'mesh_environment',return_value=Path('python')),patch.object(scene_mesh_worker.subprocess,'run',side_effect=child):
                with self.assertRaisesRegex(ValueError,'Specific reconstruction failure'):
                    scene_mesh_worker.run(job,Mock())


if __name__=='__main__':unittest.main()
