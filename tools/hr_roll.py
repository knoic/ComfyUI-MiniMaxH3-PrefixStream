"""Early head roll difference from Base, measured on the HR eye region only."""
from pathlib import Path
import sys
import cv2
import numpy as np

def early_frames(name,n=6):
    cap=cv2.VideoCapture(str(Path('../../output')/name/f'part{n:02d}_00001.mp4'))
    try:
        for _ in range(24):
            ok,frame=cap.read()
            if not ok:
                raise ValueError(name)
            yield cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()

def roll_diff(base,other):
    mask=np.zeros_like(base)
    mask[183:297,228:385]=255
    pts=cv2.goodFeaturesToTrack(base,80,.01,5,mask=mask)
    kwargs=dict(winSize=(19,19),maxLevel=3)
    tracked,ok,_=cv2.calcOpticalFlowPyrLK(base,other,pts,None,**kwargs)
    back,valid,_=cv2.calcOpticalFlowPyrLK(other,base,tracked,None,**kwargs)
    good=(ok.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm((back-pts)[:,0],axis=1)<1.5)
    if good.sum()<8:
        return np.nan
    matrix,inliers=cv2.estimateAffinePartial2D(pts[good],tracked[good],ransacReprojThreshold=2.)
    if matrix is None or inliers.sum()<8:
        return np.nan
    return abs(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))

if __name__=='__main__':
    base=list(early_frames('HR_Minute_6plus1_control'))
    for label in sys.argv[1:]:
        diff=np.array([roll_diff(a,b) for a,b in zip(base,early_frames(f'HR_AB_{label}_6'))])
        print(label,'valid',np.isfinite(diff).sum(),'median degrees',round(np.nanmedian(diff),3),
              'first 12 median',round(np.nanmedian(diff[:12]),3))
