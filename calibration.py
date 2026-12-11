import cv2
import numpy as np

def cylinder_candidate(rgb, diameter, height):
    h,w=rgb.shape[:2]
    margin=max(3,int(min(h,w)*.035))
    if min(h,w)<100: return None
    mask=np.zeros((h,w),np.uint8)
    try:
        cv2.grabCut(rgb.copy(),mask,(margin,margin,w-2*margin,h-2*margin),None,None,4,cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg=np.uint8((mask==1)|(mask==3))
    contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    c=max(contours,key=cv2.contourArea)
    x,y,bw,bh=cv2.boundingRect(c)
    if bw<60 or bh<120 or x<=margin+2 or y<=margin+2 or x+bw>=w-margin-2 or y+bh>=h-margin-2: return None
    if not .85 <= (bh/bw)/(height/diameter) <= 1.15: return None
    if cv2.contourArea(c)/(bw*bh)<.75: return None
    preview=rgb.copy()
    cv2.drawContours(preview,[c],-1,(0,180,80),3)
    cv2.rectangle(preview,(x,y),(x+bw-1,y+bh-1),(0,180,80),2)
    return float(bh),preview
