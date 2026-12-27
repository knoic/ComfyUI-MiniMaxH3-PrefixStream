"""Matched Shot 6 or 7 statistics for HR phase drift experiments."""
import sys
import cv2
import numpy as np
import hr_short as a
import hr_minute as h
from hr_roll import early_frames, roll_diff

base='HR_Minute_6plus1_control'
root=next((a.bins/base).glob('*_Shot1'))
a.setup(root)
template=cv2.imread(str(root/'tail_frame.png'),0)[189:258,241:384]

def eye_stats(name,n):
    cap=cv2.VideoCapture(str(h.out/name/f'part{n:02d}_00001.mp4'))
    scores=[]
    try:
        for i in range(119):
            ok,frame=cap.read()
            assert ok
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            corr=cv2.matchTemplate(gray[100:390,120:490],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv2.minMaxLoc(corr)
            eye=gray[100+y+25:100+y+65,120+x:120+x+143].astype('f')
            scores.append([score,(eye-cv2.GaussianBlur(eye,(5,5),1)).std()])
    finally:
        cap.release()
    return np.median(scores,axis=0)

if __name__=='__main__':
    samples={}
    masks=[]
    n=int(sys.argv[1]) if len(sys.argv)>1 else 6
    ref=list(early_frames(base,n))
    for name in [base]+['HR_AB_'+s+f'_{n}' for s in ['refresh','v2-2-0-0-0','v3A-2-0-0-0','v3B-2-0-0-0','v3C-2-0-0-0']]:
        path=next((a.bins/name).glob(f'*_Shot{n}/latent.safetensors'),None)
        if not path:continue
        v=a.load_file(str(path))['video'][0,:,12:].transpose(1,2,3,0).astype(float)
        assert len(v)==35
        z,g=a.split(v)
        b=np.digitize(g,a.edges)
        ratio=(a.norms(z)/a.limits[b])[a.area]
        valid=b[a.area]<4
        masks.append(valid)
        samples[name]=(ratio,valid)
    common=np.logical_and.reduce(masks)
    print('common counts',common.sum(),common[-12:-2].sum())
    print('name, full%, tail%, common full%, common tail%, template, eye HF, roll')
    for name,(r,m) in samples.items():
        angles=[roll_diff(x,y) for x,y in zip(ref,early_frames(name,n))]
        stats=[100*np.mean(r[s][mask[s]]>1) for mask in [m,common] for s in [slice(None),slice(-12,-2)]]
        print(name,np.round([*stats,*eye_stats(name,n),np.nanmedian(angles)],3))
