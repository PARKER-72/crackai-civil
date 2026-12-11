from functools import lru_cache
import os
import cv2
import numpy as np
from huggingface_hub import hf_hub_download
import onnxruntime as ort

@lru_cache(maxsize=1)
def session():
    path=os.environ.get('FISSURAI_MODEL') or hf_hub_download(repo_id='Dihao/crackevo-unet-r34',filename='crackevo_unet_r34_A.onnx')
    return ort.InferenceSession(path,providers=['CPUExecutionProvider'])

def refine(rgb, prob):
    # Conservative colour exclusion for saturated foreign objects.
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hue,sat,val=cv2.split(hsv)
    foreign=(((hue<=25)&(sat>65)&(val>65))|((hue>=85)&(hue<=135)&(sat>38)&(val>65))).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(foreign,8)
    large=np.zeros_like(foreign)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=max(120,rgb.shape[0]*rgb.shape[1]*.0007):
            large[labels==i]=1
    large=cv2.morphologyEx(large,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    large=cv2.dilate(large,np.ones((9,9),np.uint8))
    mask=((prob>.3)&(large==0)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area<10 and max(w,h)<8:
            mask[labels==i]=0
            continue
        # Remove only nearly straight, long, isolated segments.
        if max(w,h)<60: continue
        yy,xx=np.where(labels[y:y+h,x:x+w]==i)
        pts=np.column_stack((xx,yy)).astype(np.float32)
        mean,axes,ev=cv2.PCACompute2(pts,mean=None)
        if ev[0,0]<=0: continue
        proj=(pts-mean)@axes.T
        length=float(np.ptp(proj[:,0]))
        deviation=float(np.sqrt(ev[1,0]))
        if length>80 and deviation<max(1.1,length*.006) and deviation/length<.009:
            mask[labels==i]=0
    return mask

def detect(rgb, filtered=True):
    h,w=rgb.shape[:2]
    im=cv2.copyMakeBorder(rgb,0,max(0,512-h),0,max(0,512-w),cv2.BORDER_REPLICATE)
    H,W=im.shape[:2]
    scores=np.zeros((H,W),np.float32)
    weights=np.zeros_like(scores)
    def starts(n): return sorted(set(list(range(0,n-511,384))+[n-512]))
    win=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype(np.float32)
    sess=session()
    for y in starts(H):
        for x in starts(W):
            tile=im[y:y+512,x:x+512].astype(np.float32)/255
            tile=(tile-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            logits=sess.run(None,{'image':tile.transpose(2,0,1)[None].copy()})[0][0,0]
            prob=1/(1+np.exp(-np.clip(logits,-50,50)))
            scores[y:y+512,x:x+512]+=prob*win
            weights[y:y+512,x:x+512]+=win
    prob=(scores/weights)[:h,:w]
    mask=refine(rgb,prob) if filtered else (prob>.3).astype(np.uint8)
    overlay=rgb.copy()
    overlay[mask>0]=(rgb[mask>0]*.25+np.array([255,25,25])*.75).astype(np.uint8)
    return mask,overlay
