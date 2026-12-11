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

def detect(rgb):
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
    mask=((scores/weights)[:h,:w]>.3).astype(np.uint8)
    overlay=rgb.copy()
    overlay[mask>0]=(rgb[mask>0]*.25+np.array([255,25,25])*.75).astype(np.uint8)
    return mask,overlay
