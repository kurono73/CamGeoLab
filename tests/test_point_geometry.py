"""Point sampling, coordinates, masks and colour conversion without Blender."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_points import point_arrays,srgb_to_linear


class PointGeometryTests(unittest.TestCase):
    def fixture(self):
        d=np.full((2,8,12),4,np.float32);valid=np.ones_like(d,bool)
        k=np.repeat(np.array([[[10.,0,6],[0,10.,4],[0,0,1]]]),2,0)
        e=np.repeat(np.eye(4)[None],2,0);e[1,0,3]=1
        image=np.full((2,8,12,3),.25,np.float32)
        return d,valid,k,e,image

    def test_reference_coordinates_and_source_views(self):
        points=point_arrays(*self.fixture(),step=4)
        self.assertEqual(len(points['positions']),12)
        np.testing.assert_allclose(points['positions'][6:],points['positions'][:6]-[1,0,0],atol=1e-6)
        np.testing.assert_array_equal(points['views'],[0]*6+[1]*6)
        self.assertTrue((points['radius']>0).all())

    def test_mask_and_invalid_samples(self):
        d,v,k,e,im=self.fixture();v[0,0,0]=False;d[1,0,0]=np.nan
        mask=np.zeros((8,12),bool);mask[:,:6]=True
        points=point_arrays(d,v,k,e,im,step=2,mask=mask,mask_intrinsics=[10,10,6,4])
        x=points['positions'][:,0]/points['positions'][:,2]*10+6
        self.assertTrue(((x>=0)&(x<6)).all());self.assertTrue(np.isfinite(points['positions']).all())

    def test_empty_mask_reports_no_points(self):
        with self.assertRaisesRegex(ValueError,'No valid depth points'):
            point_arrays(*self.fixture(),mask=np.zeros((8,12),bool),mask_intrinsics=[10,10,6,4])

    def test_srgb_values(self):
        np.testing.assert_allclose(srgb_to_linear([0,.5,1]),[0,.21404114,1],atol=1e-7)


if __name__=='__main__':unittest.main()
