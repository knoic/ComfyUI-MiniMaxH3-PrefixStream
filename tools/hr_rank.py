"""Rank eight root windows for the fixed 608x832 HR shot, without child data."""
import cv2
import numpy as np
import hr_short as a


def choose(source):
    root=next(source.glob('*_Shot1'))
    parent=next(source.glob('*_Shot5'))
    a.setup(root)
    v=a.load_file(str(root/'latent.safetensors'))['video']
    assert v.shape==(1,24,47,52,38)
    cap=cv2.VideoCapture(str(root/'video.mp4'))
    try:
        frames=[]
        for _ in range(158):
            ok,img=cap.read()
            if not ok:raise ValueError('Missing decoded HR root frames')
            frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    def feature(frame):
        roi=frame[145:369,220:404]
        low=cv2.resize(roi,(24,28),interpolation=cv2.INTER_AREA).astype(float).ravel()
        low-=low.mean()
        return low/max(1e-8,np.linalg.norm(low))
    ref=feature(cv2.imread(str(parent/'tail_frame.png'),0))
    feat=np.array([feature(f) for f in frames])
    median=np.median(feat,axis=0)
    sharp=np.array([cv2.Laplacian(f[200:270,232:390],cv2.CV_32F).std() for f in frames])
    values=[]
    for k in range(8):
        j=17*k
        section=feat[j:j+34]
        z,g=a.split(a.tail(v[:,:,5*k:5*k+12]))
        b=np.digitize(g,a.edges)
        ratio=(a.norms(z)/a.limits[b])[a.area][b[a.area]<4]
        values.append([-np.mean(ratio>1),np.median(sharp[j:j+34]),
                       np.median(section@median),np.mean(feat[j+34:j+39]@ref),
                       -np.median(np.linalg.norm(np.diff(section,axis=0),axis=1))])
    x=np.array(values)
    if not np.isfinite(x).all():raise ValueError('Invalid root window')
    weights=np.array([.35,.15,.15,.25,.10])
    scores=((x-x.mean(0))/x.std(0).clip(min=1e-8))@weights
    print('start, -excess, eye, face, seam, -motion, score')
    print(np.column_stack((np.arange(8)*5,x,scores)).round(4),flush=True)
    return int(scores.argmax())*5

if __name__=='__main__':
    print(choose(a.bins/'HR_Minute_6plus1_control'))
