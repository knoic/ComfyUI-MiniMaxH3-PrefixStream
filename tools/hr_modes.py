"""Local-only matched continuation experiments. No changes to existing clips."""
import copy
import json
import sys
import hr_minute as h

h.port=8196
bins=h.out/'minimax_h3_bins'

def graph(case,mode):
    assert case in ('move','deep','turn','clean') and mode in ('base','B','C','Off','zero','smart')
    deep=case=='deep'
    h.project='55' if deep else 'HR_Minute_6plus1_control'
    d=bins/h.project
    parent=next(d.glob('*_Shot6' if deep else '*_Shot5'))
    root=next(d.glob('*_Shot5' if deep else '*_Shot1'))
    g=h.make(5,parent.name,control=True)
    del g['376']
    g['105']['inputs']['filename_prefix']=f'HR_OtherModes/{case}_{mode}'
    if deep:
        child=next(d.glob('*_Shot7'))
        prompt=json.loads((child/'meta.json').read_text(encoding='utf8'))['prompt']
        g['92']['inputs']['value']=prompt[prompt.index('integrated_multimodal_description:'):]
        g['366']['inputs'].update(anchor_sink_mode='Deep Sink (60s+ 相对锚定)',tail_noise_aug=.05 if mode=='base' else 0.)
        del g['99']['inputs']['ref_images.ref_image_0']
        del g['434']
        g['99']['inputs'].update(width=784,height=528,length=124)
    else:
        desc=g['92']['inputs']['value'].split('summary:')[0]
        g['92']['inputs']['value']=desc+'''summary:
One continuous pullback tracking shot of Huang Rong turning away and walking along the lake.
detailed_description:
[Shot 1] She stops speaking, turns to her left into a clear side profile facing screen right, then turns her back to the viewer and walks briskly away along the lakeside path. The camera steadily dollies backwards and widens from a chest-up portrait to a full-body rear view. By the end both shoes and the path are visible, her back still facing the viewer, braids and ribbons swinging. Pink blossoms sweep through the foreground with pronounced parallax. Bright steady daylight. No cut or captions.
overall_soundscape:
Quiet footsteps and wind in the trees. No dialogue.
non_diegetic_music:
None.'''
    if case in ('turn','clean'):
        n=10 if case=='turn' else 7
        h.project='HR_TalkingHead_50s'
        meta=json.loads(next((bins/h.project).glob(f'*_Shot{n}/meta.json')).read_text(encoding='utf8'))
        g=h.make(n-1,meta['parent_clip_id'],control=True)
        del g['376']
        g['92']['inputs']['value']=meta['prompt']
        g['105']['inputs']['filename_prefix']=f'HR_OtherModes/{case}_{mode}'
    if mode=='smart':
        g['366']['inputs'].update(anchor_sink_mode='One-Take (智能刷新)',tail_noise_aug=0.)
    elif mode not in ('base','zero'):
        g['501']=copy.deepcopy(g['368'])
        g['501']['inputs']['clip_selection']=root.name
        g['502']=dict(class_type='MiniMaxRefreshV2',inputs=dict(model=['367',0],target=['367',3],
                      scene_root=['501',0],first_step=2,last_step=0,match_window=False,
                      gap_frames='0',phase_drift=mode,schedule='Auto'))
        g['77']['inputs']['model']=['502',0]
    return g

if __name__=='__main__':
    for mode in sys.argv[2:]:
        print(sys.argv[1],mode,flush=True)
        h.run(graph(sys.argv[1],mode))
