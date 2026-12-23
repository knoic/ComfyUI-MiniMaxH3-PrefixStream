"""Compare the first 119 newly generated frames of each branch."""
import sys, cv2, numpy as np, subprocess, imageio_ffmpeg
from pathlib import Path
import hr_short as a
import hr_minute as h

n=int(sys.argv[1])
base='HR_Base7' if n==4 else 'HR_Minute_6plus1_control'
labels=['Base']+sys.argv[2:]
folder=Path('output/HR_Snap7')
target=folder/f'ab{n}_{labels[-1]}'
sources=[base]+[f'HR_AB_{x}_{n}' for x in labels[1:]]
a.setup(next((a.bins/base).glob('*_Shot1')))
strips=[]
for label,name in zip(labels,sources):
    p=h.out/name/f'part{n:02d}_00001.mp4'
    c=cv2.VideoCapture(str(p))
    size=int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    assert size>=119,(p,size)
    frames=[]
    old=cv2.imread(str(next((a.bins/name).glob(f'*_Shot{n-1}/tail_frame.png'))),0)
    motion=[]
    for i in range(119):
        ok,im=c.read()
        assert ok
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        motion.append(cv2.absdiff(gray,old).mean())
        old=gray
        face=im[72:424,144:464]
        frames.append(face.copy())
    c.release()
    strips.append(frames)
    v=a.load_file(str(next((a.bins/name).glob(f'*_Shot{n}/latent.safetensors'))))['video']
    end=v.shape[2]-(size-119)//17*5
    print(label,size,'same time',a.stat(a.tail(v[:,:,:end])),'join',round(motion[0],2),'local',round(np.median(motion[1:9]),2))
w=320*len(labels)
with subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x384','-r','24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','13',str(target)+'.mp4'],stdin=subprocess.PIPE) as proc:
    for i in range(119):
        img=np.zeros((384,w,3),np.uint8)
        for k,name in enumerate(labels):
            img[32:,320*k:320*k+320]=strips[k][i]
            title={'refresh':'V1','v2-3-0-0-0':'V2 step 3','v2-2-0-0-0':'V2 step 2',
                   'talk4':'DMAD 4','talk7':'DMAD 6+1','talk8':'Turbo 8',
                   'v3A-2-0-0-0':'V3 A','v3B-2-0-0-0':'V3 B','v3C-2-0-0-0':'V3 C',
                   'v2A-2-0-0-0':'A dynamic','v2C-2-0-0-0':'C ranked','v2AC-2-0-0-0':'A + C',
                   'v2R-2-0-0-0':'V2 repeat',
                   'v2-3-0-1-0':'V2 match','v2-3-0-0-51':'V2 gap 51'}.get(name,name)
            cv2.putText(img,f'{title}   +{i/24:.2f}s',(320*k+8,23),0,.6,(255,255,255),1,cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
        if i in [8,60,110]:cv2.imwrite(f'{target}_{i}.png',img)
    proc.stdin.close()
    assert proc.wait()==0
