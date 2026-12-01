"""Endpoint inclusion overrides quality ranking while preserving sample count."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camgeolab'))
from quality import select_indices
from core import clip_frames


class EndpointTests(unittest.TestCase):
    def test_poor_endpoints_are_optional(self):
        scores=[0,10,9,8,7,6,9,10,0]
        self.assertNotIn(0,select_indices(scores,3))
        self.assertNotIn(8,select_indices(scores,3))
        selected=select_indices(scores,3,True)
        self.assertEqual(len(selected),3);self.assertEqual(selected[0],0);self.assertEqual(selected[-1],8)

    def test_counts_and_short_ranges(self):
        for n in range(1,20):
            for count in range(1,22):
                selected=select_indices(list(range(n)),count,True)
                self.assertEqual(len(selected),min(n,max(2,count)))
                self.assertEqual(len(set(selected)),len(selected))
                self.assertEqual(selected[0],0);self.assertEqual(selected[-1],n-1)

    def test_single_requested_sample_uses_two_endpoints(self):
        props=SimpleNamespace(mode='AUTO',range_mode='CLIP',sample_count=1,quality_sampling=False,include_endpoints=True)
        source=dict(frame_start=101,frame_offset=2,duration=12)
        self.assertEqual(clip_frames(props,source,105,1,250,[]),[101,110])
        props.include_endpoints=False
        self.assertEqual(len(clip_frames(props,source,105,1,250,[])),1)

    def test_candidates_follow_effective_range(self):
        props=SimpleNamespace(mode='AUTO',range_mode='CUSTOM',range_start=104,range_end=107,
                              sample_count=3,quality_sampling=True,include_endpoints=True)
        source=dict(frame_start=101,frame_offset=2,duration=12)
        frames=clip_frames(props,source,105,1,250,[])
        self.assertEqual((frames[0],frames[-1]),(104,107))
        indices=select_indices([0,9,8,0],3,True)
        self.assertEqual([frames[i] for i in indices],[104,105,107])


if __name__=='__main__':unittest.main()
