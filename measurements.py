import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

def measure(mask):
    m=np.asarray(mask,dtype=bool)
    s=skeletonize(m)
    if not s.any(): return None
    length=0.
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        p=np.pad(s,1)
        h,w=s.shape
        links=s & p[1+dy:1+dy+h,1+dx:1+dx+w]
        if dy and dx:
            links &= ~(p[1+dy:1+dy+h,1:1+w] | p[1:1+h,1+dx:1+dx+w])
        length+=links.sum()*np.hypot(dx,dy)
    widths=np.maximum(1.,2*distance_transform_edt(np.pad(m,1))[1:-1,1:-1][s]-1)
    return dict(length=float(length),maximum=float(widths.max()),mean=float(widths.mean()),area=int(m.sum()))
