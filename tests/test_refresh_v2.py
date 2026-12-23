import unittest
from types import SimpleNamespace
import torch
from pipeline.refresh_v2 import gap_layout, make_wrappers, select_window


class RefreshTests(unittest.TestCase):
    def test_drift_offset_and_scope(self):
        from pipeline.refresh_drift import PhaseDrift
        from pipeline.anchor_sink import _H3_LATENT_RGB_FACTORS as rgb
        root=torch.zeros(1,24,47,2,2)
        root[:,0]=torch.arange(47)[:,None,None]%5
        d=PhaseDrift(root,'C')
        self.assertLess(d.delta(root[:,:,12:],2).abs().max(),1e-5)
        x=root.clone()
        x[:,7]+=.5
        y=d.history(x)
        self.assertTrue(torch.equal(x[:,:,10:],y[:,:,10:]))
        self.assertLess(y[:,7,:,:,:][:,:10].mean(),.5)
        self.assertLess(((x-y).movedim(1,-1)@rgb).abs().max(),1e-5)
        v=torch.zeros_like(x)
        for step in range(1,8):
            got=d.velocity(step,x,v,.7)
            self.assertTrue(torch.equal(got[:,:,:14],v[:,:,:14]))
            if step in (5,6):
                self.assertGreater(got[:,7,18:].mean(),0)
            else:
                self.assertTrue(torch.equal(got,v))

    def test_full_middle_only_on_steps_5_and_6(self):
        sigmas=torch.linspace(1,0,8)
        x=torch.zeros(1,24,47,2,2)
        root=torch.ones_like(x[:,:,:12])
        mask=torch.zeros_like(x[:,:1])
        mask[:,:,12:]=1
        f,_=make_wrappers(root,2,0,0,True)
        for s,count in zip(sigmas[:-1], [0,10,10,10,12,12,10]):
            y=f(lambda inp,*args,**kw:inp[0], [x,None], s[None]*1000, None,
                dict(sample_sigmas=sigmas), denoise_mask=mask)
            self.assertTrue((y[:,:,:count]==1).all())
            self.assertEqual(y[:,:,count:].count_nonzero(),0)
            self.assertEqual(x.count_nonzero(),0)
        with self.assertRaises(ValueError):
            f(None, [x,None], torch.ones(1), None, dict(sample_sigmas=sigmas[:-1]))

    def test_schedule_and_input_immutability(self):
        sigmas = torch.tensor([1., .9837, .9601, .9231, .8575, .7064, .2069, 0.])
        video = torch.zeros(1,24,47,4,4)
        audio = torch.ones(1,32,2,263)
        mask = torch.zeros(1,1,47,4,4)
        mask[:,:,12:] = 1
        f,_ = make_wrappers(torch.ones_like(video[:,:,:10]), 3, 6, 0)
        for i, s in enumerate(sigmas[:-1], 1):
            result = f(lambda x,*args,**kwargs: x, [video,audio], s[None]*1000, None,
                       dict(sample_sigmas=sigmas), denoise_mask=mask)
            self.assertTrue((result[0][:,:,:10] == int(3<=i<=6)).all())
            self.assertEqual(result[0][:,:,10:].count_nonzero(),0)
            self.assertIs(result[1],audio)
            self.assertEqual(video.count_nonzero(),0)

    def test_gap(self):
        origin = SimpleNamespace(position_ids=torch.zeros(100,3),signature=(2,47,4,2,2),
                                 segments=[(0,2,'text'),(2,6,'audio'),(6,100,'video')])
        shifted = gap_layout(origin,51)
        self.assertEqual(origin.position_ids.count_nonzero(),0)
        self.assertTrue((shifted.position_ids[2:6,0]==85).all())
        self.assertTrue((shifted.position_ids[6:26,0]==0).all())
        self.assertTrue((shifted.position_ids[26:,0]==85).all())

    def test_match_contiguous(self):
        r=torch.randn(1,24,47,32,32,generator=torch.Generator().manual_seed(17))
        self.assertEqual(select_window(r,r[:,:,20:22],False)[0],35)
        self.assertEqual(select_window(r,r[:,:,20:22],True)[0],10)

    def test_select_quiet_window_prefers_silent_phase0_window(self):
        from pipeline.refresh_v2 import select_quiet_window

        root_v = torch.zeros(1, 24, 47, 4, 4)
        # Default tail window [35:45] is loud speech; window [10:20] is quiet pause
        root_a = torch.full((1, 32, 2, 263), 0.25)
        # Frame boundaries for steps 10..20: 10->34, 20->68 frames -> ticks 57..113
        root_a[..., 57:113] = 0.01
        got = select_quiet_window(root_v, root_a, span=10)
        self.assertEqual(got, 10)

        # Already quiet tail -> returns None (keep default)
        quiet_a = torch.full((1, 32, 2, 263), 0.05)
        self.assertIsNone(select_quiet_window(root_v, quiet_a, span=10))

        # Missing root audio -> returns None
        self.assertIsNone(select_quiet_window(root_v, None, span=10))
