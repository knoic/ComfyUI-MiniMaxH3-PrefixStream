import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch

import nodes
from pipeline.refresh_auto import Run, sigma_plan
from pipeline.refresh_v2 import legacy_guard, RefreshV2
from pipeline.refresh_drift import PhaseDrift


class TestAuto(unittest.TestCase):
    def test_drift_batches_are_independent(self):
        from pipeline.refresh_drift import phase_means
        root = torch.zeros(1,24,47,4,4)
        drift = PhaseDrift(root,'C')
        x = root.repeat(2,1,1,1,1)
        x[0,7] = .5
        x[1,7] = -.8
        for operation in (lambda t: phase_means(t,2,drift.proj), drift.history):
            expected = torch.cat([operation(t) for t in x.split(1)])
            torch.testing.assert_close(operation(x), expected)
        grid = torch.linspace(1,0,5)
        run = Run(grid,'sample_euler',drift)
        for i in range(3):
            video = x.clone()
            if i == 2:
                video[1] *= .1
            out = run.observe(i,float(grid[i]),video,torch.zeros_like(x),12)
        self.assertGreater(out[0].count_nonzero(),0)
        self.assertEqual(out[1].count_nonzero(),0)

    def test_short_root_matches_real_seam(self):
        root = torch.zeros(1,24,7,4,4)
        target = torch.arange(47.).view(1,1,47,1,1).expand(1,24,47,4,4)
        class Selected(Exception):
            pass
        with patch('pipeline.refresh_v2.select_window',side_effect=Selected) as select:
            with self.assertRaises(Selected):
                RefreshV2().patch(None,{'samples':target,'minimax_prefix_frames':39},
                                  {'samples':root},2,0,True,'0')
        _, seam, match, span = select.call_args.args
        self.assertTrue(match)
        self.assertEqual(span,5)
        torch.testing.assert_close(seam,target[:,:,10:12])

    def test_head_trim_bypasses(self):
        root={'samples':torch.zeros(1,24,47,4,4),'minimax_video_start_step':5}
        target={'samples':root['samples'],'minimax_prefix_frames':39}
        self.assertEqual(RefreshV2().patch(42,target,root,2,0,False,'0'),(42,))

    def test_schedule(self):
        dmad = torch.tensor([1.,.98368,.96006,.92308,.85751,.70638,.20689,0.])
        self.assertEqual(sigma_plan(dmad), (1,[0,0,0,0,1,1,0]))
        for n in (2,3,4,6,8,12,20,30,50):
            grid = torch.linspace(1,0,n+1)
            for s in (grid, 12*grid/(1+11*grid), grid.square()):
                start, weights = sigma_plan(s)
                self.assertGreaterEqual(start,1)
                self.assertEqual(weights[-1],0)
                self.assertLessEqual(sum(weights),2.00001)
                self.assertLessEqual(max(weights),1)
                if n>=4:
                    self.assertGreater(sum(weights),0)
        for s in ([1,0],[1,.7,.7,0],[1,.3,.6,0],[1,float('nan'),0]):
            self.assertIsNone(sigma_plan(torch.tensor(s)))

    def test_correction_protects_seam_and_bounds_long_runs(self):
        for prefix, count in [(7,4),(12,7),(17,8),(22,20),(27,30)]:
            grid = torch.linspace(1,0,count+1)
            root = torch.zeros(1,24,37,4,4)
            d = PhaseDrift(root,'C')
            run = Run(grid,'sample_euler',d)
            x = torch.zeros(1,24,prefix+15,4,4)
            x[:,7] = .7
            vel = torch.zeros_like(x)
            total = 0
            for i,s in enumerate(grid[:-1]):
                out = run.observe(i,float(s),x,vel,prefix)
                self.assertEqual(out[:,:,:prefix+2].count_nonzero(),0)
                total += float((out*s).square().mean(1).sqrt().max())
            self.assertTrue(0<total<=.28001)
            self.assertIs(out,vel)

    def test_multistage_and_repeat(self):
        s = torch.linspace(1,0,9)
        self.assertFalse(Run(s,'sample_heun',None).correct)
        run = Run(s,'sample_euler',None)
        self.assertIsNone(run.observe(1,float(s[1]),None,None,7))
        self.assertFalse(run.correct)
        _, outer = legacy_guard((None,None))
        self.assertEqual(outer(lambda *a: 42,None,None,SimpleNamespace(),s),42)

    def test_short_overlap_bypasses(self):
        self.assertEqual(RefreshV2().patch(42,{'minimax_prefix_frames':5},{},2,0,False,'0'),(42,))

    def test_branch_and_cut(self):
        ctx={'minimax_clip_source':dict(project='p',clip_id='child')}
        root=torch.zeros(1,24,47,2,2)
        clips=[dict(clip_id='root',link_type='scene_cut',parent_clip_id='earlier'),
               dict(clip_id='child',parent_clip_id='root',parent_end_steps=18)]
        with patch.object(nodes,'load_project_index',return_value={'clips':clips}), \
             patch.object(nodes,'load_clip_asset',return_value=(root,)) as load:
            self.assertEqual(nodes._talking_head_root(ctx,root).shape[2],17)
            load.assert_called_once_with('p','root')
            clips[1]['parent_clip_id']='child'
            self.assertIsNone(nodes._talking_head_root(ctx,root))
