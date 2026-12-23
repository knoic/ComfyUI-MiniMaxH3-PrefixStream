import sys,json,shutil
import hr_minute as h
import hr_short as a

def trial(mode,n):
    source=a.bins/('HR_Base7' if n==4 else 'HR_Minute_6plus1_control')
    h.project=f'HR_AB_{mode}_{n}'
    h.root=a.bins/h.project
    parent_source=a.bins/f'HR_AB_{mode}_6' if n==7 else source
    index=json.loads((parent_source/'.bin_index.json').read_text(encoding='utf8'))
    clips=sorted(index['clips'],key=lambda c:c['clip_id'])[:n-1]
    assert len(clips)==n-1 and not h.root.exists()
    for item in clips:
        item['project_name']=h.project
        p=h.root/item['clip_id']
        p.mkdir(parents=True)
        for name in ['latent.safetensors','first_frame.png','tail_frame.png']:
            shutil.copyfile(parent_source/p.name/name,p/name)
        (p/'meta.json').write_text(json.dumps(item),encoding='utf8')
    index.update(project_name=h.project,clips=clips,total_clips=len(clips))
    (h.root/'.bin_index.json').write_text(json.dumps(index),encoding='utf8')
    g=h.make(n-1,p.name,control=True)
    cfg=g['366']['inputs']
    if mode.startswith("talk"):
        cfg['anchor_sink_mode']='Talking Head (口播模式)'
        if mode!='talk7':
            g['79']['inputs']['sigmas']=['103',0]
            del g['413']
            g['103']['inputs']['steps']=int(mode[4:])
            if mode=='talk4':
                cfg['continuation_frames']='22'
                g['99']['inputs']['length']=141
            elif mode=='talk8':
                cfg['continuation_frames']='56'
                g['99']['inputs']['length']=175
                g['255']['inputs']['lora_name']='h3\\minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors'
    elif mode.startswith(('v2','v3')):
        import copy
        variant,first,last,match,gap=mode.split('-')
        g['501']=copy.deepcopy(g['368'])
        g['501']['inputs']['clip_selection']=clips[0]['clip_id']
        g['502']=dict(class_type='MiniMaxRefreshV2',inputs=dict(model=['367',0],target=['367',3],
                      scene_root=['501',0],first_step=int(first),last_step=int(last),
                      match_window=bool(int(match)),gap_frames=gap))
        g['77']['inputs']['model']=['502',0]
        if variant.startswith('v3'):
            g['502']['inputs']['phase_drift']=variant[2:]
        if variant in ('v2A','v2AC'):
            g['502']['inputs']['full_middle']=True
        if variant in ('v2C','v2AC'):
            from hr_rank import choose
            g['502']['inputs']['root_start']=choose(source)
    elif mode=='guardoff':cfg['dit_feature_guard']=0.
    elif mode=='dense':g['388']['inputs']['enabled']=False
    elif mode=='short':cfg['continuation_frames']='5'
    elif mode=='key':cfg['anchor_sink_mode']='Fixed Shot Keystone (固定机位防劣化)'
    elif mode=='refresh':
        # Two whole 5-step cycles from the clean root, then 2 real steps.
        # Isolate the conditioning copy from the original decode lineage.
        import copy
        dest=h.root.with_name(h.project+'_history')/p.name
        dest.mkdir(parents=True)
        for name in ['meta.json','first_frame.png','tail_frame.png']:
            shutil.copyfile(p/name,dest/name)
        t=a.load_file(str(p/'latent.safetensors'))
        original=a.load_file(str(h.root/clips[0]['clip_id']/'latent.safetensors'))
        assert t['video'].shape==original['video'].shape
        t['video'][:,:,-12:-2]=original['video'][:,:,-12:-2]
        a.save_file(t,str(dest/'latent.safetensors'))
        g['500']=copy.deepcopy(g['368'])
        g['500']['inputs'].update(custom_clip_path=str(dest.resolve()),project_name=dest.parent.name)
        g['367']['inputs']['context_latent']=['500',0]
    else:raise ValueError(mode)
    (h.root/'trial.json').write_text(json.dumps(g,ensure_ascii=False,indent=2),encoding='utf8')
    h.run(g)
    if mode.startswith(('v2','v3','talk')):
        import numpy as np
        old=a.load_file(str(p/'latent.safetensors'))['video']
        new=a.load_file(str(next(h.root.glob(f'*_Shot{n}/latent.safetensors'))))['video']
        steps=2+5*((int(cfg['continuation_frames'])-5)//17)
        print('prefix max error',np.max(abs(old[:,:,-steps:]-new[:,:,:steps])),flush=True)
        assert np.array_equal(old[:,:,-steps:],new[:,:,:steps])
    a.setup(source/clips[0]['clip_id'])
    for folder in [source,h.root]:
        f=next(folder.glob(f'*_Shot{n}/latent.safetensors'))
        print(folder.name,a.stat(a.tail(a.load_file(str(f))['video'])),flush=True)

if __name__=='__main__':
    if len(sys.argv)>3:h.port=int(sys.argv[3])
    trial(sys.argv[1],int(sys.argv[2]))
