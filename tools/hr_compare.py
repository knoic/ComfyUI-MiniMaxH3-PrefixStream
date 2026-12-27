"""Three synchronized 1:1 face crops from HR short-run preview frames, silent."""
from pathlib import Path
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np

out=Path('output/HR_Snap7')
names=['Base','Static','Mid']
with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n','-f','rawvideo',
        '-pix_fmt','bgr24','-s','960x416','-r','24','-i','-','-c:v','libx264','-pix_fmt','yuv420p',
        '-crf','13','-movflags','+faststart',str(out/'compare.mp4')],stdin=subprocess.PIPE) as proc:
    for n in range(1,5):
        readers=[cv2.VideoCapture(f'../../output/HR_{m if n>1 else "Snap"}7/part{n:02d}_00001.mp4') for m in names]
        count=158 if n==1 else 119
        for r in readers:
            assert r.get(cv2.CAP_PROP_FRAME_COUNT)==count
        for i in range(count):
            frame=np.zeros((416,960,3),np.uint8)
            for k,r in enumerate(readers):
                ok,img=r.read()
                assert ok
                frame[32:,k*320:(k+1)*320]=img[48:432,144:464]
                cv2.putText(frame,f'{names[k]}    Shot {n}   {i+1}/{count}',(k*320+12,22),
                    cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
            if n==4 and i in (20,60,100):
                cv2.imwrite(str(out/f'check{i}.png'),frame)
        for r in readers:r.release()
    proc.stdin.close()
    assert proc.wait()==0
check=cv2.VideoCapture(str(out/'compare.mp4'))
assert check.get(cv2.CAP_PROP_FRAME_COUNT)==515 and check.get(cv2.CAP_PROP_FPS)==24
check.release()
