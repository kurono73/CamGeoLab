"""Input media numbering, mask sequences and fixed masks without Blender."""
import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from scene_fusion_worker import input_frame,mask_path,mask_signature


class MappingTests(unittest.TestCase):
    def view(self,kind='SEQUENCE',index=2,path='plate.1001.exr',frame=103,**source):
        return dict(source=dict(type=kind,path=path,**source),entry=dict(source_index=index,frame=frame))

    def test_clip_sequence_uses_filename_and_offset(self):
        view=self.view()
        self.assertEqual(input_frame(view),1003)
        self.assertEqual(mask_path('mask.1001.png',view).name,'mask.1003.png')
        self.assertEqual(mask_path('mask_{frame:04d}.png',view).name,'mask_1003.png')

    def test_image_user_resolved_path_including_cycles(self):
        view=self.view(index=1002,frame_path='plate.1003.exr')
        self.assertEqual(mask_path('mask.1001.png',view).name,'mask.1003.png')
        view['source']['frame_path']='plate.1001.exr';view['entry']['frame']=117
        self.assertEqual(mask_path('mask.1001.png',view).name,'mask.1001.png')

    def test_movie_offset_is_one_based_media_frame(self):
        view=self.view(kind='MOVIE',path='movie2026.mp4',index=12,frame=1013)
        self.assertEqual(mask_path('mask.0001.png',view).name,'mask.0013.png')

    def test_fixed_mask_and_non_numbered_filename(self):
        view=self.view()
        self.assertEqual(mask_path('mask.1001.png',view,False).name,'mask.1001.png')
        self.assertEqual(mask_path('mask.png',view).name,'mask.png')

    def test_signatures_resolve_actual_mask_files(self):
        with tempfile.TemporaryDirectory() as folder:
            pattern=str(Path(folder)/'mask.1001.png');actual=Path(folder)/'mask.1003.png';actual.write_bytes(b'fixture')
            self.assertEqual(mask_signature(pattern,[self.view()])[0][0],str(actual))
            actual.unlink()
            with self.assertRaises(FileNotFoundError):mask_signature(pattern,[self.view()])
        self.assertEqual(mask_signature('',[self.view()]),[])

    def test_invalid_patterns_fail(self):
        for pattern in ('mask_{frame:099d}.png','mask_{bad}.png'):
            with self.assertRaises(ValueError):mask_path(pattern,self.view())


if __name__=='__main__':unittest.main()
