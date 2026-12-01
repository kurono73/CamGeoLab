"""Analytic depth anchors: scale, drift, outliers, boundaries and missing data."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_refinement import refine_depth


class RefinementTests(unittest.TestCase):
    def grid(self):
        x, y = np.meshgrid(np.arange(12, 120, 12)+.5, np.arange(12, 88, 12)+.5)
        return np.stack((x.ravel(), y.ravel()), -1)

    def test_scale_and_outlier(self):
        d = np.full((96, 128), 5., np.float32)
        p = self.grid()
        z = np.full(len(p), 15.)
        z[-1] = 400
        out, correction, info = refine_depth(d, np.ones_like(d, bool), p, z)
        self.assertAlmostEqual(info['scale'], 3)
        self.assertEqual(info['used'], len(p)-1)
        self.assertEqual(info['reasons'][-1], 'Depth ratio outlier')
        self.assertTrue(np.allclose(out, 15))
        self.assertTrue(np.array_equal(d, np.full_like(d, 5)))

    def test_local_drift_improves_and_bound(self):
        yy, xx = np.mgrid[:96, :128]
        d = (5*np.exp(.13*(xx/127-.5)*2)).astype('float32')
        p = self.grid()
        out, correction, info = refine_depth(d, np.ones_like(d, bool), p, np.full(len(p), 10.))
        self.assertEqual(info['status'], 'Local correction applied')
        self.assertLess(info['after'], info['before']*.9)
        self.assertLess(np.median(np.abs(out-10)), np.median(np.abs(d*info['scale']-10)))
        self.assertLessEqual(np.max(np.abs(correction)), .35*np.log1p(.2)+1e-7)

    def test_mask_and_discontinuity_do_not_bridge(self):
        d = np.full((96, 128), 5., np.float32)
        d[:, 64:] = 20
        valid = np.ones_like(d, bool)
        valid[:, 58:66] = False
        p = self.grid()
        z = np.where(p[:, 0] < 64, 10*np.exp((p[:, 1]/96-.5)*.2), 40.)
        # Left-side anchors only; right component must retain the global scale.
        p, z = p[p[:, 0] < 58], z[p[:, 0] < 58]
        out, correction, info = refine_depth(d, valid, p, z)
        self.assertEqual(info['status'], 'Local correction applied')
        self.assertTrue(np.all(correction[:, 68:] == 0))
        self.assertTrue(np.array_equal(out[~valid], d[~valid]))
        p2 = np.array([[64.5, 40.5], [63.5, 20.5], [20.5, 20.5]])
        _, _, info2 = refine_depth(d, np.ones_like(valid), p2, [10, 10, 10])
        self.assertEqual(info2['reasons'][0], 'Depth boundary')
        flat=np.full_like(d,5)
        thin=np.ones_like(valid)
        thin[:,64]=False
        _,correction,info=refine_depth(flat,thin,p,z)
        self.assertEqual(info['status'],'Local correction applied')
        self.assertTrue(np.all(correction[:,68:]==0))

    def test_no_or_sparse_anchors(self):
        d = np.full((96, 128), 5., np.float32)
        for p, z in [(np.empty((0, 2)), []), ([[10.5, 10.5]], [10])]:
            out, _, info = refine_depth(d, np.ones_like(d, bool), p, z)
            self.assertTrue(np.array_equal(out, d))
            self.assertEqual(info['used'], 0)
        p = np.array([[10.5+i, 10.5+i] for i in range(8)])
        _, _, info = refine_depth(d, np.ones_like(d, bool), p, np.full(8, 10))
        self.assertEqual(info['status'], 'Local anchors too sparse')

    def test_strength_zero_scale_only_and_invalid_retention(self):
        d = np.full((96, 128), 5., np.float32)
        d[0, :3] = [np.nan, 0, -1]
        p = self.grid()
        for mode, strength in [('SCALE', .35), ('LOCAL', 0)]:
            out, correction, info = refine_depth(d, np.isfinite(d)&(d > 0), p, np.full(len(p), 10), mode=mode, strength=strength)
            self.assertTrue(np.all(out[1:] == 10))
            self.assertTrue(np.isnan(out[0, 0]))
            self.assertEqual(out[0, 2], -1)
            self.assertTrue(np.all(correction == 0))

    def test_nonfinite_weight_and_invalid_anchor(self):
        d=np.full((32,32),5.,np.float32)
        p=np.array([[8.5,8.5],[16.5,16.5],[24.5,24.5],[np.nan,12],[10,10]])
        _,_,info=refine_depth(d,np.ones_like(d,bool),p,[10,10,10,10,10],[1,1,1,1,np.nan])
        self.assertEqual(info['used'],3)
        self.assertEqual(info['reasons'][-2:],['Invalid track','Invalid track'])

    def test_validated_affine_depth_and_scene_units(self):
        yy,xx=np.mgrid[:96,:128]
        depth=(2+xx*.05).astype('float64')
        p=self.grid()
        x=np.floor(p[:,0]).astype(int)
        targets=1.4*(2+x*.05)-.9
        out,_,info=refine_depth(depth,np.ones_like(depth,bool),p,targets,alignment='AUTO')
        self.assertEqual(info['global_fit']['model'],'AFFINE')
        self.assertTrue(np.allclose(out,1.4*depth-.9,atol=1e-6))
        self.assertAlmostEqual(info['offset'],-.9,places=6)
        self.assertLess(info['global_fit']['cv_affine'],info['global_fit']['cv_scale']*.7)
        scaled,_,units=refine_depth(depth,np.ones_like(depth,bool),p,targets*10000,alignment='AUTO')
        self.assertEqual(units['global_fit']['model'],'AFFINE')
        self.assertTrue(np.allclose(scaled,out*10000,rtol=1e-6))

    def test_affine_safety_and_no_unneeded_offset(self):
        yy,xx=np.mgrid[:96,:128]
        depth=(2+xx*.05).astype('float64')
        p=self.grid()
        x=np.floor(p[:,0]).astype(int)
        targets=1.4*(2+x*.05)-.9
        depth[0,0]=.1  # Outside anchor depth range: offset would make it negative.
        out,_,info=refine_depth(depth,np.ones_like(depth,bool),p,targets,alignment='AUTO')
        self.assertEqual(info['global_fit']['model'],'SCALE')
        self.assertEqual(info['global_fit']['validation'],'Unsafe depth offset rejected')
        self.assertTrue((out>0).all())
        depth[0,0]=2
        _,_,info=refine_depth(depth,np.ones_like(depth,bool),p,2*(2+x*.05),alignment='AUTO')
        self.assertEqual(info['global_fit']['model'],'SCALE')


if __name__ == '__main__':
    unittest.main()
