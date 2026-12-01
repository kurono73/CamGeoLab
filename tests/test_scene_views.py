"""Frame selection and Blender-to-CV pose conversion without bpy."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_views import camera_extrinsics
from core import clip_frames
from types import SimpleNamespace


class ViewTests(unittest.TestCase):
    def test_frame_count_and_endpoints_without_inserting_current(self):
        props=SimpleNamespace(mode='AUTO',range_mode='CLIP',sample_count=5,quality_sampling=False)
        source={'frame_start':1,'frame_offset':0,'duration':101}
        for frame in (1,17,51,101):
            result=clip_frames(props,source,frame,1,101,[])
            self.assertEqual(result,[1,26,51,76,101])
            self.assertEqual(len(result),5)
            self.assertEqual(len(set(result)),5)
            self.assertIn(1,result)
            self.assertIn(101,result)
        props.quality_sampling=True
        self.assertEqual(len(clip_frames(props,source,17,1,101,[])),15)
        props.mode='CURRENT'
        with self.assertRaises(ValueError):clip_frames(props,source,0,1,101,[])

    def test_pose_convention_and_rejections(self):
        camera=np.eye(4)
        camera[:3,3]=[2,3,4]
        ext=camera_extrinsics(camera)
        self.assertTrue(np.allclose(ext@np.array([2,3,-1,1]),[0,0,5,1]))
        camera[0,0]=-1
        with self.assertRaises(ValueError):camera_extrinsics(camera)
        camera[0,0]=2
        with self.assertRaises(ValueError):camera_extrinsics(camera)


if __name__=='__main__':unittest.main()
