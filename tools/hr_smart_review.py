"""Compare the adaptive decision against existing off runs. Left audio is used."""
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np

out=Path('../../output')
folder=out/'HR_OtherModes'
cases=[
    ('move','Pullback',folder/'move_base_00001-audio.mp4',folder/'move_Off_00001-audio.mp4'),
    ('turn','Turn',out/'HR_TalkingHead_50s/control10_00001-audio.mp4',None),
    ('clean','Head shake',out/'HR_TalkingHead_50s/control07_00001-audio.mp4',None),
]
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
     '-s','1216x880','-r','24','-i','-']
for _,_,path,_ in cases:
    cmd+=['-i',str(path)]
filters=''.join(f'[{i}:a]apad,atrim=end=4.958333,asetpts=PTS-STARTPTS[a{i}];' for i in range(1,4))
cmd+=['-filter_complex',filters+'[a1][a2][a3]concat=n=3:v=0:a=1[au]',
      '-map','0:v','-map','[au]','-c:v','libx264','-pix_fmt','yuv420p','-crf','14','-c:a','aac',
      '-movflags','+faststart',str(folder/'OneTake_Smart_AB.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for case,title,base,forced in cases:
        paths=[base,folder/f'{case}_smart_00001-audio.mp4']
        if forced:paths.append(forced)
        caps=[cv2.VideoCapture(str(p)) for p in paths]
        same=0
        for i in range(119):
            frames=[cap.read()[1] for cap in caps]
            assert all(f is not None for f in frames)
            same+=int(np.array_equal(frames[1],frames[-1] if forced else frames[0]))
            sheet=np.full((880,1216,3),20,np.uint8)
            for col,label in enumerate(['Off','Smart / '+('refresh' if forced else 'bypass')]):
                x=608*col
                sheet[48:,x:x+608]=frames[col]
                cv2.putText(sheet,f'{title}     {label}    +{i/24:.2f}s',(x+15,32),0,.72,(250,250,250),1,cv2.LINE_AA)
            proc.stdin.write(sheet.tobytes())
        print(case,same,'of 119 match expected branch')
        for cap in caps:cap.release()
    proc.stdin.close()
    assert proc.wait()==0
