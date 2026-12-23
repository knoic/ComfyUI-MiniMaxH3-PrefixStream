import json, time, urllib.request as u, urllib.error, sys
import copy, shutil
from pathlib import Path
from PIL import Image

out = Path('../../output')
project = 'HR_Minute_6plus1'
root = out / 'minimax_h3_bins' / project
lines = """大家好，我是黄蓉。今天想和你聊聊，桃花岛上的春天。
每年春风一吹，岛上的桃花就开了，远远望去，像一片云霞。
我小时候最喜欢趁着清晨，沿着石头小路，一直走到海边。
那时候潮水刚退，沙滩上总能找到几枚漂亮的贝壳。
我把它们捡回去，洗干净，再用细细的丝线串起来。
挂在窗前，海风一吹，就能听见清脆的声音。
有一天，爹爹听见了，竟拿起玉箫，跟着风声吹了一曲。
我坐在窗边，听得入了神，连锅里的饭都忘了。
等我想起来的时候呀，厨房里早就飘出一股焦味了。
后来我走过许多地方，也尝过许多好吃的饭菜。
可每当听见风铃响，我还是会想起那一天的箫声。
等明年桃花再开，你也来岛上坐坐吧。我给你做一桌好菜。""".splitlines()

port=8188
def api(path,data=None):
    req=u.Request(f'http://127.0.0.1:{port}/'+path,None if data is None else json.dumps(data).encode(),{'Content-Type':'application/json'})
    try:
        return json.load(u.urlopen(req,timeout=90))
    except urllib.error.HTTPError as e:
        print(e.read().decode()[:3500])
        raise

def history(parent):
    import numpy as np
    import cv2
    from safetensors.numpy import load_file, save_file
    src=root/parent
    dest=root.with_name(project+'_history')/parent
    dest.mkdir(parents=True,exist_ok=True)
    tensors=load_file(str(src/'latent.safetensors'))
    v=tensors['video']
    x=v[0].transpose(1,2,3,0).astype('f')
    def blur(a):
        return cv2.GaussianBlur(a,(3,3),.85)
    def power(a):
        return np.mean(a*a,axis=2)
    low=np.stack([blur(a) for a in x])
    high=x-low
    y=x.copy()
    for t in range(len(x)-12,len(x)-2):
        # Local correspondence at equal temporal phase, with border exclusion.
        candidates=[(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)]
        costs=np.stack([blur(power(low[t]-np.roll(low[t-5],d,(0,1)))) for d in candidates])
        idx=costs.argmin(0)
        prev=sum(np.roll(high[t-5],d,(0,1))*(idx==j)[:,:,None] for j,d in enumerate(candidates))
        confidence=np.clip(1-costs.min(0)/(power(low[t])+0.01),0,1)
        p,q=power(high[t]),power(prev)
        corr=(high[t]*prev).mean(2)/np.sqrt(p*q+1e-8)
        weight=.35*confidence*np.clip((.6-corr)*2,0,1)*np.clip(p/(q+.0001)-1,0,1)
        weight[[0,-1],:]=0
        weight[:,[0,-1]]=0
        y[t]-=weight[:,:,None]*high[t]
    change=np.linalg.norm(y[-12:]-x[-12:])/np.linalg.norm(x[-12:])
    print('relative history change',change,flush=True)
    assert 0<=change<.05 and np.array_equal(x[-2:],y[-2:])
    tensors['video']=np.ascontiguousarray(y.transpose(3,0,1,2)[None],dtype=v.dtype)
    save_file(tensors,str(dest/'latent.safetensors'))
    for name in ['meta.json','tail_frame.png','first_frame.png']:
        shutil.copyfile(src/name,dest/name)
    return str(dest.resolve())

def make(i,parent,control=False):
    g=json.loads(Image.open(out/'h3_00856.png').info['prompt'])
    for k in '100 101 384 429 430 432 433 435'.split(): del g[k]
    def setnode(k,**kw):g[k]['inputs'].update(kw)
    setnode('388',model=['255',0])
    setnode('434',image='huangrong_sheet.jpg')
    del g['99']['inputs']['ref_images.ref_image_1']
    setnode('99',width=608,height=832,length=158)
    setnode('366',continuation_frames='39',ref_lighting_balance=1.6)
    setnode('368',project_name=project,clip_selection=parent or 'initial')
    setnode('376',project_name=project)
    if parent and not control:
        g['500']=copy.deepcopy(g['368'])
        setnode('500',custom_clip_path=history(parent),project_name=project+'_history')
        setnode('367',context_latent=['500',0])
    setnode('105',filename_prefix=project+'/part%02d'%(i+1))
    setnode('55',noise_seed=624100+i)
    setnode('92',value=f'''subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, Huang Rong, a young adult Chinese wuxia heroine with dark twin braids, blossom hairpins, pearl earrings, and a celadon fur-trimmed robe. Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. Her face remains centered, front facing and sharply focused in soft steady daylight. A softly blurred pink blossom tree and calm water behind her. She maintains warm eye contact, blinks and makes subtle natural expressions as she says with clear synchronized lips: “{lines[i]}” She takes a short breath. Keep framing and lighting constant. No captions, text, cuts or other people.
overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
non_diegetic_music:
None.''')
    return g

def run(g):
    start=time.time()
    pid=api('prompt',{'prompt':g})['prompt_id']
    print('queued',pid,flush=True)
    while True:
        time.sleep(4)
        h=api('history/'+pid).get(pid)
        if h:
            if h['status']['status_str']!='success':
                for kind,m in h['status']['messages']:
                    if kind=='execution_error':print(m['node_id'],m['exception_message'],str(m['traceback'])[-1000:])
                raise RuntimeError(pid)
            print('done',round(time.time()-start),flush=True)
            return

def export(parent):
    import subprocess, imageio_ffmpeg
    g=make(0,None)
    g={k:g[k] for k in ['7','8','368','105']}
    g['368']['inputs']['clip_selection']=parent
    g['379']={'class_type':'MiniMaxClipBinLineageDecode','inputs':dict(
        video_vae=['7',0],audio_vae=['8',0],lineage=['368',5],use_context_halo=True)}
    g['105']['inputs'].update(filename_prefix=project+'/joint',crf=14)
    run(g)
    source=max((out/project).glob('joint_*-audio.mp4'),key=lambda p:p.stat().st_mtime)
    target=out/project/(project+'.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n','-i',str(source),
                    '-t','60','-c:v','libx264','-crf','15','-c:a','aac','-b:a','192k',
                    '-movflags','+faststart',str(target)],check=True)
    print(target)

if __name__=='__main__':
    control='--control' in sys.argv
    if control:
        original=root
        project+='_control'
        root=original.with_name(project)
        if not root.exists():
            index=json.loads((original/'.bin_index.json').read_text(encoding='utf8'))
            first=next(c for c in index['clips'] if c['shot_tag']=='Shot 1')
            first['project_name']=project
            index.update(project_name=project,clips=[first],total_clips=1)
            dest=root/first['clip_id']
            shutil.copytree(original/first['clip_id'],dest)
            (dest/'meta.json').write_text(json.dumps(first),encoding='utf8')
            (root/'.bin_index.json').write_text(json.dumps(index),encoding='utf8')
    clips=sorted(root.glob('*/meta.json'))
    parent=None
    for p in clips:
        m=json.loads(p.read_text(encoding='utf8'))
        assert m['parent_clip_id']==parent
        parent=m['clip_id']
    for i in range(len(clips),int(sys.argv[1])):
        print('shot',i+1,flush=True)
        run(make(i,parent,control))
        clips=sorted(root.glob('*/meta.json'))
        assert len(clips)==i+1
        parent=clips[-1].parent.name
    if '--export' in sys.argv:
        assert len(clips)==12
        export(parent)
