import unittest

import torch

from pipeline.one_take import history_scores, should_refresh
from pipeline.anchor_sink import ONE_TAKE_MODE, parse_anchor_sink_count


class TestOneTake(unittest.TestCase):
    def setUp(self):
        frame = torch.randn(1,24,1,12,12,generator=torch.Generator().manual_seed(123))
        self.root = frame.repeat(1,1,47,1,1)
        self.clean = self.root[:,:,-12:].clone()
        self.drift = self.clean.clone()
        self.drift[:,7] += 1.5

    def test_consistent_drift_only(self):
        self.assertEqual(parse_anchor_sink_count(ONE_TAKE_MODE),0)
        self.assertFalse(should_refresh(self.root,self.clean))
        old = self.drift.clone()
        self.assertTrue(should_refresh(self.root,self.drift))
        self.assertTrue(torch.equal(old,self.drift))
        self.drift[:,7,::2] -= 3
        self.assertFalse(should_refresh(self.root,self.drift))

    def test_reject_changes_in_framing_and_recent_motion(self):
        self.assertFalse(should_refresh(self.root,self.drift.flip(-1)))
        self.drift[:,:,-7:-5] = self.drift[:,:,-7:-5].flip(-1)
        scores = history_scores(self.root,self.drift)
        self.assertGreater(scores[2],.9)
        self.assertLess(scores[3],.93)
        self.assertFalse(should_refresh(self.root,self.drift))

    def test_incompatible_data(self):
        for prefix in (self.drift[:,:,:2],self.drift[:,:,:8],self.drift[:,:,:,:,:10],
                       self.drift[0],self.drift*float("nan")):
            self.assertFalse(should_refresh(self.root,prefix))
        self.assertFalse(should_refresh(self.root[:,:,:7],self.drift))
        self.assertTrue(should_refresh(self.root,self.drift[:,:,:7]))
