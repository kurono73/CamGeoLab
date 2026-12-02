"""Adaptive resource limits retain views, framing, and immutable inputs."""
from pathlib import Path
import sys,unittest
from unittest.mock import Mock,patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
import scene_geometry,scene_surfaces,scene_limits
from scene_limits import bounded_image_size,sample_allocations,memory_retry,VertexBudgetError,validate_support,anchor_indices
from scene_points import point_arrays


class OOM(RuntimeError):pass


class DynamicLimits(unittest.TestCase):
    def test_anchor_limit_retains_image_distribution_and_good_tracks(self):
        positions=np.array([[.1,.1],[.1,.1],[.1,.1],[.9,.9],[.9,.9]])
        ids=anchor_indices(positions,[5,1,3,4,2],limit=2)
        np.testing.assert_array_equal(ids,[1,4])
        np.testing.assert_array_equal(anchor_indices(positions,[5,1,3,4,2],limit=10),np.arange(5))

    def test_unreachable_support_threshold_fails_before_processing(self):
        with self.assertRaisesRegex(ValueError,'exceeds the frame count'):validate_support(5,3)
        validate_support(3,3)
        validate_support(5,3,reject=False)

    def test_point_budget_retains_every_nonempty_view(self):
        allocation=sample_allocations([999999,1,20,0],100)
        self.assertEqual(allocation.sum(),100)
        self.assertTrue((allocation[:3]>0).all())
        self.assertEqual(allocation[3],0)
        self.assertTrue((allocation<=[999999,1,20,0]).all())

    def test_point_arrays_limit_actual_points_without_mutation(self):
        d=np.full((2,8,12),4,np.float32);valid=np.ones_like(d,bool)
        ks=np.repeat(np.array([[[10.,0,6],[0,10,4],[0,0,1]]]),2,0)
        poses=np.repeat(np.eye(4)[None],2,0);poses[1,0,3]=1
        colors=np.full((2,8,12,3),.5,np.float32);report={}
        original=d.copy()
        points=point_arrays(d,valid,ks,poses,colors,step=1,max_points=20,report=report)
        self.assertEqual(len(points['positions']),20)
        self.assertEqual(set(points['views']),{0,1})
        self.assertEqual(report['requested_points'],192)
        self.assertTrue(report['limited'])
        np.testing.assert_array_equal(d,original)
        self.assertTrue(np.isfinite(points['positions']).all())

    def test_mask_small_enough_does_not_reduce_points(self):
        d=np.full((1,8,12),4,np.float32);v=np.ones_like(d,bool)
        k=np.array([[[10.,0,6],[0,10,4],[0,0,1]]]);e=np.eye(4)[None]
        mask=np.zeros((8,12),bool);mask[0,0]=True;report={}
        points=point_arrays(d,v,k,e,np.ones((1,8,12,3)),step=1,mask=mask,mask_intrinsics=[10,10,6,4],max_points=8,report=report)
        self.assertEqual(len(points['positions']),1)
        self.assertFalse(report['limited'])

    def test_grid_capacity_preserves_frame_coverage(self):
        w,h=bounded_image_size(2048,1024,15,1000000)
        self.assertLessEqual(w*h*15,1000000)
        self.assertAlmostEqual(w/h,2,delta=.02)

    def test_single_grid_preserves_field_of_view(self):
        d=np.full((12,16),4.);v=np.ones_like(d,bool);k=[10.,10.,8.,6.]
        with patch.object(scene_limits,'MAX_VERTICES',80):
            vertices,uv,faces,report=scene_geometry.limited_mesh_arrays(d,v,k,step=1)
        self.assertLessEqual(len(vertices),80)
        self.assertTrue(report['grid_sampling']['limited'])
        expected=(vertices[:,:2]/vertices[:,2:])*[10,10]+[8,6]
        np.testing.assert_allclose(uv[:,0],expected[:,0]/16)
        np.testing.assert_allclose(uv[:,1],1-expected[:,1]/12)

    def test_multiview_retry_preserves_camera_poses_and_all_views(self):
        d=np.ones((3,12,16));v=np.ones_like(d,bool)
        k=np.repeat(np.array([[[10.,0,8],[0,10.,6],[0,0,1]]]),3,0);poses=np.repeat(np.eye(4)[None],3,0)
        calls=[]
        def build(depth,valid,ks,es,*args):
            calls.append(depth.shape)
            if len(calls)==1:raise VertexBudgetError('limit')
            self.assertEqual(len(depth),3);np.testing.assert_array_equal(es,poses)
            np.testing.assert_allclose(ks[:,0,0]/depth.shape[2],k[:,0,0]/16)
            return np.empty((0,3)),np.empty((0,2)),[],np.empty(0),{}
        with patch.object(scene_surfaces,'MAX_VERTICES',100),patch.object(scene_surfaces,'_surface_mesh',side_effect=build):
            result=scene_surfaces.surface_mesh(d,v,k,poses,0)
        self.assertEqual(len(calls),2);self.assertLessEqual(np.prod(calls[1]),100)
        self.assertTrue(result[-1]['grid_sampling']['limited'])

    def test_memory_retries_until_fit(self):
        calls=[];cleanup=Mock();notice=Mock()
        def infer(res):
            calls.append(res)
            if res>224:raise OOM()
            return 'prediction'
        value,info=memory_retry(infer,504,224,lambda r:(r*.8//14)*14,OOM,cleanup,notice)
        self.assertEqual(value,'prediction');self.assertEqual(info['effective'],224)
        self.assertTrue(info['limited']);self.assertEqual(cleanup.call_count,len(calls)-1)
        self.assertTrue(all(a>b for a,b in zip(calls,calls[1:])))

    def test_minimum_oom_stops_with_specific_message(self):
        with self.assertRaisesRegex(ValueError,'minimum depth resolution'):
            memory_retry(Mock(side_effect=OOM()),224,224,lambda r:r-1,OOM,Mock(),Mock())

    def test_other_inference_errors_are_not_retried(self):
        infer=Mock(side_effect=ValueError('camera problem'))
        with self.assertRaisesRegex(ValueError,'camera problem'):
            memory_retry(infer,504,224,lambda r:r-1,OOM,Mock(),Mock())
        self.assertEqual(infer.call_count,1)


if __name__=='__main__':unittest.main()
