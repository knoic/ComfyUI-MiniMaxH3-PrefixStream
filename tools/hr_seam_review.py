"""Read-only HR audit. Run from the plugin root. No sampling or media writes."""
from pathlib import Path
import cv2
import numpy as np


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(path)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def ratio(diffs):
    if len(diffs) != 9:
        raise ValueError("Need one join and eight following differences")
    median = float(np.median(diffs[1:]))
    return diffs[0], median, diffs[0]/median if median else float('nan')


def aligned_changes(before, after):
    a,b = [cv2.GaussianBlur(frame.astype('f'),(0,0),3) for frame in (before,after)]
    flow = cv2.calcOpticalFlowFarneback(before,after,None,.5,4,21,4,7,1.5,0)
    y,x = np.indices(a.shape,dtype='f')
    warped = cv2.remap(after,x+flow[:,:,0],y+flow[:,:,1],cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
    return cv2.absdiff(a,b).mean(),cv2.absdiff(before,warped).mean()


def band(gray, template):
    # Two 32x32 cheek patches relative to the best eye match, fixed HR framing.
    scores = cv2.matchTemplate(gray[100:390,120:490],template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv2.minMaxLoc(scores)
    if score < .60:
        return np.nan
    y += 100+73
    x += 120+71
    patches = np.stack([gray[y:y+32,x+i:x+i+32] for i in (-65,33)]).astype(float)
    # Mean removal, separable Hann window, radial 1/32..1/8 cycles/pixel.
    w = np.outer(np.hanning(32),np.hanning(32))
    patches -= (patches*w).sum((1,2),keepdims=True)/w.sum()
    power = abs(np.fft.fft2(patches*w))**2
    freq = np.fft.fftfreq(32)
    r = np.hypot(freq[:,None],freq)
    return power[:,(r>=1/32)&(r<=1/8)].sum(1).mean()/(32**2*(w*w).sum())


def main(out):
    bins = out/'minimax_h3_bins'
    base = 'HR_Minute_6plus1_control'
    template = cv2.imread(str(next((bins/base).glob('*_Shot1/tail_frame.png'))),0)[189:258,241:384]
    for n in (6,7):
        names = [base, f'HR_AB_v2-2-0-0-0_{n}', f'HR_AB_v3C-2-0-0-0_{n}']
        energies = []
        for name in names:
            last = cv2.imread(str(next((bins/name).glob(f'*_Shot{n-1}/tail_frame.png'))),0)
            diffs, values, checks = [], [], []
            for gray in frames(out/name/f'part{n:02d}_00001.mp4'):
                if n==7 and len(diffs)<9:
                    checks.append(aligned_changes(last,gray))
                diffs.append(cv2.absdiff(gray,last).mean())
                values.append(band(gray, template))
                last = gray
            if len(values)!=119:
                raise ValueError("Expected 119 new frames")
            energies.append(values)
            print(n, name, 'join / median / ratio', np.round(ratio(diffs[:9]),4))
            if checks:
                print('blur / warped',np.round([ratio(v) for v in zip(*checks)],3))
        valid = np.isfinite(energies).all(axis=0)
        print(n,'shared frames',valid.sum(),'8-32px median energy',
              np.round(np.median(np.array(energies)[:,valid],axis=1),3))
    diffs = [0.]
    last = None
    checks = []
    for i,gray in enumerate(frames(out/'HR_TalkingHead_50s'/'HuangRong_50s.mp4')):
        if 753<=i<762:
            checks.append(aligned_changes(last,gray))
        if last is not None:
            diffs.append(cv2.absdiff(gray,last).mean())
        last = gray
    if len(diffs)!=1200:
        raise ValueError("Expected 1200 frames")
    print('50s Shot 7 blur / warped',np.round([ratio(v) for v in zip(*checks)],3))
    for n,cut in enumerate(range(158,1200,119),2):
        print('50s',n,'at',round(cut/24,3),np.round(ratio(diffs[cut:cut+9]),3))


if __name__=='__main__':
    main(Path('../../output'))
