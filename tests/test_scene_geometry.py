"""Analytic checks for scene rays, distortion, depth edges and scale fitting."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_geometry import mesh_arrays, adaptive_mesh_arrays, raw_pixels, fit_bundle_scale
from geometry import display_projection


class SceneGeometryTests(unittest.TestCase):
    def test_flat_mesh_pixel_center_projection(self):
        k = [100, 100, 32, 24]
        vertices, uv, faces = mesh_arrays(np.full((48, 64), 5.), np.ones((48, 64), bool), k, 8)
        projected = vertices[:, :2]/vertices[:, 2:]*100+[32, 24]
        self.assertTrue(np.allclose(uv[:, 0], projected[:, 0]/64))
        self.assertTrue(np.allclose(uv[:, 1], 1-projected[:, 1]/48))
        self.assertTrue((faces >= 0).all())
        a, b, c = vertices[faces[0, :3]]
        self.assertLess(np.cross(b-a, c-a)[2], 0)

    def test_depth_discontinuities_and_masks(self):
        depth = np.ones((10, 10))*2
        depth[:, 5:] = 20
        valid = np.ones_like(depth, bool)
        vertices, _, faces = mesh_arrays(depth, valid, [10, 10, 5, 5], 1, edge_limit=.1)
        self.assertTrue((np.ptp(vertices[faces, 2], axis=1) == 0).all())
        valid[:, :5] = False
        vertices, _, faces = mesh_arrays(depth, valid, [10, 10, 5, 5], 1)
        self.assertEqual(len(vertices), 50)
        self.assertTrue((vertices[faces, 2] == 20).all())

    def test_inverse_distortion_roundtrip(self):
        pixels = np.array([[32, 24], [5, 8], [55, 40]], float)
        for model, coefficients in [('polynomial', [-.03, .002, 0]), ('division', [.02, .001, 0]), ('nuke', [-.08, .005, 0, 0])]:
            lens = {'model': model, 'k': coefficients, 'f': [50, 50], 'c': [32, 24], 'half': 32}
            self.assertTrue(np.allclose(display_projection(raw_pixels(pixels, lens), lens), pixels, atol=1e-6), model)

    def test_adaptive_boundary_retains_observed_area_without_bridging_mask(self):
        d=np.full((48,64),5.);valid=np.ones_like(d,bool);valid[20:25,20:25]=False
        k=[100,100,32,24]
        v,uv,faces=adaptive_mesh_arrays(d,valid,k,8)
        xy=uv*[64,-48]+[0,48]-.5
        self.assertTrue(np.allclose(xy,np.rint(xy)))
        self.assertEqual(len(v),len(np.unique(xy,axis=0)))
        self.assertTrue(valid[np.rint(xy[:,1]).astype(int),np.rint(xy[:,0]).astype(int)].all())
        area=lambda p:abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))/2
        total=sum(area(xy[f]) for f in faces)
        old,old_uv,old_faces=mesh_arrays(d,valid,k,8)
        old_xy=old_uv*[64,-48]
        self.assertGreater(total,sum(area(old_xy[f]) for f in old_faces)+50)
        self.assertLess(total,63*47-16)
        # Adjacent refined/coarse regions share all edge vertices.
        for face in faces:
            for a,b in zip(face,face[1:]+face[:1]):
                delta=xy[b]-xy[a]
                if delta[0] and delta[1]:continue
                cross=(xy[:,0]-xy[a,0])*delta[1]-(xy[:,1]-xy[a,1])*delta[0]
                along=(xy-xy[a])@delta
                self.assertFalse(((abs(cross)<1e-7)&(along>1e-7)&(along<delta@delta-1e-7)).any())

    def test_adaptive_depth_step_is_preserved_with_pixel_width_gap(self):
        d=np.full((32,48),2.);d[:,23:]=20
        v,uv,faces=adaptive_mesh_arrays(d,np.ones_like(d,bool),[50,50,24,16],8,edge_limit=.15)
        self.assertTrue(all(np.ptp(v[f,2])==0 for f in faces))
        x=np.rint(uv[:,0]*48-.5).astype(int)
        self.assertTrue((x==22).any() and (x==23).any())

    def test_bundle_scale_rejects_outliers(self):
        depth = np.full((48, 64), 5.)
        valid = np.ones_like(depth, bool)
        points = [[(x-32)/100*10, (y-24)/100*10, 10] for x, y in [(5, 5), (15, 15), (25, 25), (40, 35), (55, 40)]]
        points += [[0, 0, 1000], [0, 0, -3]]
        scale, count = fit_bundle_scale(depth, valid, [100, 100, 32, 24], points)
        self.assertAlmostEqual(scale, 2)
        self.assertEqual(count, 5)
        with self.assertRaises(ValueError):
            fit_bundle_scale(depth, valid, [100, 100, 32, 24], [])


if __name__ == '__main__':
    unittest.main()
