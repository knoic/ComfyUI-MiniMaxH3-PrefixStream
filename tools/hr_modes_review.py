"""Matched, local HR motion comparisons. Preserve new frames, use baseline audio."""
import subprocess,sys
from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg

folder=Path('../../output/HR_OtherModes')
case=sys.argv[1]
deep=case=='deep'
labels=['base','zero','B','C'] if deep else ['base','B','C']
if case=='turn':
    labels=['base','C']
if case=='factor':
    labels=['base','B','Off','C']
def video_path(label):
    if case=='turn':
        return folder.parent/'HR_TalkingHead_50s'/('control10_00001-audio.mp4' if label=='base' else 'part10_00001-audio.mp4')
    return folder/f'{"move" if case=="factor" else case}_{label}_00001-audio.mp4'
def read(label):
    path=video_path(label)
    cap=cv2.VideoCapture(str(path))
    frames=[]
    while True:
        ok,frame=cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    assert len(frames)==(85 if deep else 119),(path,len(frames))
    return frames

source='55' if deep else 'HR_Minute_6plus1_control'
if case=='turn':source='HR_TalkingHead_50s'
parent=next((folder.parent/'minimax_h3_bins'/source).glob('*_Shot9' if case=='turn' else '*_Shot6' if deep else '*_Shot5'))
tail=cv2.imread(str(parent/'tail_frame.png'),0)
groups=[read(label) for label in labels]
h,w=groups[0][0].shape[:2]
for label,frames in zip(labels,groups):
    motion=[]
    travel=[]
    prev=tail
    for frame in frames:
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        motion.append(cv2.absdiff(gray,prev).mean())
        a,b=[cv2.resize(img,(w//2,h//2),interpolation=cv2.INTER_AREA) for img in (prev,gray)]
        flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,21,4,7,1.5,0)
        travel.append(2*np.linalg.norm(flow,axis=-1).mean())
        prev=gray
    print(label,'join, join ratio, mean flow, 90th flow',np.round([motion[0],motion[0]/np.median(motion[1:9]),np.mean(travel[1:]),np.percentile(travel[1:],90)],3))

cols=2 if deep or case=='factor' else len(labels)
width,height=w*cols,(h+40)*(len(labels)//cols)
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
     '-s',f'{width}x{height}','-r','24','-i','-','-i',str(video_path('base')),
     '-map','0:v','-map','1:a','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-c:a','copy',
     '-movflags','+faststart',str(folder/f'{case}_comparison.mp4')]
titles={'base':'Original preset','zero':'No history noise','B':'Drift only','C':'Refresh + drift','Off':'Refresh only'}
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for i,frames in enumerate(zip(*groups)):
        sheet=np.full((height,width,3),24,np.uint8)
        for j,(frame,label) in enumerate(zip(frames,labels)):
            x,y=j%cols*w,j//cols*(h+40)
            sheet[y+40:y+h+40,x:x+w]=frame
            cv2.putText(sheet,titles[label]+f'   {i/24:.2f}s',(x+10,y+27),0,.68,(255,255,255),1,cv2.LINE_AA)
        proc.stdin.write(sheet.tobytes())
        if i in (4,24,48,len(groups[0])-5):
            cv2.imwrite(str(folder/f'{case}_{i}.jpg'),cv2.resize(sheet,(width//2,height//2),interpolation=cv2.INTER_AREA))
    proc.stdin.close()
    assert proc.wait()==0
