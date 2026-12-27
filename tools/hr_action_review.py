"""Two independent same-parent motion tests. Left off, right auto, audio on right."""
import cv2
import numpy as np
import imageio_ffmpeg
import subprocess
import hr_talk50 as t

folder=t.h.out/t.h.project
ff=imageio_ffmpeg.get_ffmpeg_exe()
cmd=[ff,'-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1216x880','-r','24','-i','-']
for n in (7,8):
    cmd+=['-i',str(folder/f'part{n:02d}_00001-audio.mp4')]
cmd+=['-filter_complex','[1:a]apad,atrim=end=4.958333[a];[2:a]apad,atrim=end=4.958333[b];[a][b]concat=n=2:v=0:a=1[au]',
      '-map','0:v','-map','[au]','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-c:a','aac','-movflags','+faststart',str(folder/'Motion_AB.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for n in (7,8):
        readers=[cv2.VideoCapture(str(folder/f'{label}{n:02d}_00001.mp4')) for label in ('control','part')]
        for i in range(119):
            frame=np.full((880,1216,3),20,np.uint8)
            for j,r in enumerate(readers):
                ok,img=r.read()
                assert ok
                x=j*608
                frame[48:,x:x+608]=img
                label=['OFF','TALKING HEAD   /   AUTO'][j]
                cv2.putText(frame,label,(x+16,31),0,.65,(245,245,245),1,cv2.LINE_AA)
                cv2.putText(frame,f'{n:02d}   +{i/24:.2f}s',(x+461,31),0,.58,(200,200,200),1,cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
        for r in readers:r.release()
    proc.stdin.close()
    assert proc.wait()==0
