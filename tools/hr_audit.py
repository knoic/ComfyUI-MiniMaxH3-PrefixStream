"""Local paired audit for the fixed HR framing. Image statistics are proxies."""
from pathlib import Path
import csv, subprocess
import cv2
import imageio_ffmpeg
import numpy as np

base = Path('../../output')
project = 'HR_Minute_6plus1'
template = cv2.imread(str(next((base/'minimax_h3_bins'/project).glob('*_Shot1/tail_frame.png'))),0)[189:258,241:384]
cuts = np.arange(158,1440,119)

def audit(path):
    cap=cv2.VideoCapture(str(path))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==24
    audio=np.frombuffer(subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error',
        '-i',str(path),'-vn','-ac','1','-ar','16000','-f','f32le','-']),dtype='<f4')
    assert abs(len(audio)/16000-60)<.1
    rows=[]
    diffs=[]
    previous=None
    i=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        assert gray.shape==(832,608)
        diffs.append(cv2.absdiff(gray,previous).mean() if i else 0)
        previous=gray
        if i%6==0:
            score=cv2.matchTemplate(gray[70:480,90:520],template,cv2.TM_CCOEFF_NORMED)
            _,quality,_,(x,y)=cv2.minMaxLoc(score)
            x,y=x+161,y+114
            face=gray[y-75:y+75,x-80:x+80].astype('f')
            hf=face-cv2.GaussianBlur(face,(5,5),1)
            skin=np.concatenate([hf[100:126,16:46],hf[100:126,114:144]])
            a=audio[round(i*16000/24):round((i+6)*16000/24)]
            rows.append([i,quality,hf[56:89].std(),skin.std(),face.mean(),10*np.log10(1e-10+np.mean(a*a))])
        i+=1
    cap.release()
    assert i==1440
    with path.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','eye_template','eye_hf','cheek_hf','face_luma','audio_dbfs'])
        writer.writerows(rows)
    d=np.array(diffs)
    ratio=np.array([d[c]/max(.01,np.median(np.r_[d[c-6:c],d[c+1:c+7]])) for c in cuts])
    print(path,i,len(audio)/16000)
    print('seam vs local',ratio.round(2),'median',np.median(ratio))
    for chunk in np.array_split(np.array(rows),6):
        print(int(chunk[0,0]/24),np.median(chunk[:,1:],axis=0).round(3))

if __name__=='__main__':
    for label in (project,project+'_control'):
        audit(base/label/(label+'.mp4'))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n',
        '-i',str(base/project/(project+'.mp4')),
        '-i',str(base/(project+'_control')/(project+'_control.mp4')),
        '-filter_complex','[0:v]crop=320:384:144:48[a];[1:v]crop=320:384:144:48[b];[a][b]hstack=inputs=2,scale=1280:768:flags=bilinear[v]',
        '-map','[v]','-map','0:a','-c:a','copy','-c:v','libx264','-crf','14',
        str(base/project/'faces_experiment_vs_control.mp4')],check=True)
