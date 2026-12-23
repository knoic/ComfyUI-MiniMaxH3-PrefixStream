"""New 50s talking head demo. Run from plugin root against local port 8196."""
import json
import subprocess
import sys
import imageio_ffmpeg
import hr_minute as h

h.port=8196
h.project='HR_TalkingHead_50s'
h.root=h.root.with_name(h.project)
h.lines=h.lines[:9]+['下回你来，我一定看好火候。']
actions={
    6:"With an amused, disbelieving smile she visibly shakes her head 'no' twice, turning left, right, left, then right, about 25 degrees each way. Her earrings and twin braids swing behind the motion. She finishes looking at the viewer with her head tilted a little to her right.",
    7:"She lifts her right hand from below frame on the viewer's LEFT, palm inward. Her open palm cups her right cheek, fingers relaxed beside her ear. She leans her head sideways into the supporting palm with a dreamy smile. Keep her cheek resting on her hand through the last frame, elbow down, lips unobstructed.",
    8:"Her right cheek is still resting in her right palm on the viewer's LEFT. Keep that exact pose for a beat. Her eyes widen in comic realization. She lifts her cheek off the palm, lowers the hand past her shoulder out of view, and turns her head toward her left to glance away with an embarrassed smile.",
    9:"She turns back to the viewer with a playful grin, raises her eyebrows, nods once emphatically, then smiles warmly with relaxed shoulders."
}

def generate():
    parent=None
    clips=sorted(h.root.glob('*/meta.json'))
    for i,p in enumerate(clips):
        meta=json.loads(p.read_text(encoding='utf8'))
        assert meta['parent_clip_id']==parent and h.lines[i] in meta['prompt']
        parent=p.parent.name
    for i in range(len(clips),int(sys.argv[1]) if len(sys.argv)>1 else 10):
        g=h.make(i,parent,control=True)
        g['366']['inputs']['anchor_sink_mode']='Talking Head (口播模式)'
        if i in actions:
            prompt=g['92']['inputs']['value']
            prompt=prompt.replace('Her face remains centered, front facing and sharply focused in soft steady daylight.','Her face and hands stay in sharp focus under the same steady daylight.').replace('She maintains warm eye contact, blinks and makes subtle natural expressions as she says',actions[i]+' Throughout this action she says')
            g['92']['inputs']['value']=prompt
        if i==9:
            g['92']['inputs']['value']+='\nShe finishes the short line within three seconds, then holds a gentle closed-mouth smile in silence.'
        print('shot',i+1,flush=True)
        h.run(g)
        clips=sorted(h.root.glob('*/meta.json'))
        assert len(clips)==i+1
        meta=json.loads(clips[-1].read_text(encoding='utf8'))
        assert meta['parent_clip_id']==parent and meta['frames']==(119 if i else 158)
        parent=meta['clip_id']
    return parent

def export(parent):
    g=h.make(0,None)
    g={k:g[k] for k in ['7','8','368','105']}
    g['368']['inputs']['clip_selection']=parent
    g['379']={'class_type':'MiniMaxClipBinLineageDecode','inputs':dict(
        video_vae=['7',0],audio_vae=['8',0],lineage=['368',5],use_context_halo=True)}
    g['105']['inputs'].update(filename_prefix=h.project+'/joined',crf=13)
    h.run(g)
    folder=h.out/h.project
    source=max(folder.glob('joined_*-audio.mp4'),key=lambda p:p.stat().st_mtime)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n','-i',str(source),
        '-t','50','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k',
        '-af','afade=t=out:st=49.9:d=0.1','-movflags','+faststart',str(folder/'HuangRong_50s.mp4')],check=True)

if __name__=='__main__':
    parent=generate()
    if len(list(h.root.glob('*/meta.json')))==10:
        export(parent)
