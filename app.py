import io, hashlib
from datetime import datetime
import streamlit as st
import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
from transformers import ConvNextImageProcessor, AutoModelForImageClassification
from skimage.morphology import skeletonize
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape

MODEL='sensei-ml/concrete_crack_images_classification'
st.set_page_config(page_title='CrackAI Civil 2.0',page_icon='🔎',layout='wide')
@st.cache_resource
def load():
    p=ConvNextImageProcessor(size={'shortest_edge':224},image_mean=[.485,.456,.406],image_std=[.229,.224,.225])
    return p,AutoModelForImageClassification.from_pretrained(MODEL).eval()

def geometry(rgb, threshold, min_area):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    mask=(response>=threshold).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=np.zeros_like(mask)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=min_area: keep[labels==i]=1
    sk=skeletonize(keep.astype(bool)); dist=cv2.distanceTransform(keep,cv2.DIST_L2,5)
    length=0.
    for dy,dx,w in [(0,1,1),(1,0,1),(1,1,2**.5),(1,-1,2**.5)]:
        a=sk[:sk.shape[0]-dy, max(0,-dx):sk.shape[1]-max(0,dx)]
        b=sk[dy:,max(0,dx):sk.shape[1]-max(0,-dx)]
        length+=w*np.count_nonzero(a&b)
    ys,xs=np.where(sk); orientation='No estimable'
    if len(xs)>2:
        pts=np.column_stack([xs,ys]).astype(float); vals,vecs=np.linalg.eigh(np.cov(pts.T))
        if vals[-1]>0:
            angle=abs(np.degrees(np.arctan2(*vecs[:, -1][::-1])))%180; angle=min(angle,180-angle)
            orientation='Sin dirección dominante' if vals[0]/vals[-1]>.35 else ('Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal')
    overlay=rgb.copy(); overlay[keep>0]=(0.35*rgb[keep>0]+0.65*np.array([255,35,35])).astype('uint8')
    return overlay, length, float(np.median(2*dist[sk])) if sk.any() else None, orientation, 100*keep.mean()

def pdf_report(lines, images):
    buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[Paragraph('CrackAI Civil 2.0 | Ficha experimental',styles['Title'])]
    for line in lines: story.extend([Paragraph(escape(str(line)),styles['BodyText']),Spacer(1,7)])
    for name,arr in images:
        b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); b.seek(0)
        h,w=arr.shape[:2]; factor=min(430/w,190/h)
        story.extend([Paragraph(name,styles['Heading3']),PDFImage(b,width=w*factor,height=h*factor)])
    SimpleDocTemplate(buf).build(story); return buf.getvalue()

st.title('CrackAI Civil 2.0')
st.caption('Inspección inteligente de concreto | Chanchamayo 2026 | Prototipo académico')
st.warning('Uso experimental. No determina seguridad estructural. Etiquetas, licencia y preprocesamiento del modelo pendientes de verificación. La máscara es procesamiento clásico, no segmentación neuronal.')
element=st.sidebar.selectbox('Elemento',['Columna','Viga','Losa','Muro','Pavimento','Otro']); site=st.sidebar.text_input('Ubicación (sin datos personales)')
mode=st.radio('Origen',['Archivo','Cámara'],horizontal=True); f=st.file_uploader('Fotografía de concreto',type=['jpg','jpeg','png']) if mode=='Archivo' else st.camera_input('Fotografía')
if 'history' not in st.session_state: st.session_state.history=[]
if f:
    raw=f.getvalue(); key=hashlib.sha256(raw).hexdigest(); im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB'); im.thumbnail((1200,1200)); rgb=np.array(im)
    st.caption(f'Imagen de trabajo: {im.width} × {im.height} px. Recorta previamente la zona de interés para reducir falsos positivos.')
    a,b=st.columns(2); a.image(rgb,caption='Original',use_container_width=True)
    if st.button('Analizar con IA',type='primary'):
        try:
            with st.spinner('Ejecutando red neuronal...'):
                p,m=load()
                with torch.inference_mode(): probs=m(**p(images=im,return_tensors='pt')).logits.softmax(-1)[0]
                st.session_state.pred=(key,[(str(m.config.id2label.get(i,i)),float(v)) for i,v in enumerate(probs)])
        except Exception as e: st.error(str(e))
    pred=st.session_state.get('pred'); rows=pred[1] if pred and pred[0]==key else []
    for label,v in sorted(rows,key=lambda x:-x[1]): st.write(f'{label}: {v:.2%}'); st.progress(v)
    st.subheader('Caracterización experimental por contraste')
    threshold=st.slider('Umbral de contraste',5,80,20); area=st.slider('Área mínima de región (px²)',5,300,30)
    overlay,length,width,orient,coverage=geometry(rgb,threshold,area); b.image(overlay,caption='Regiones candidatas en rojo (no confirmadas)',use_container_width=True)
    calibrated=st.checkbox('Tengo una referencia de escala en el mismo plano de la fisura')
    scale=None
    if calibrated:
        mm=st.number_input('Longitud conocida (mm)',min_value=.1,value=100.); px=st.number_input('Longitud medida en la imagen de trabajo (px)',min_value=1.,value=100.); scale=mm/px
    unit='mm' if scale else 'px'; k=scale or 1
    c,d,e=st.columns(3); c.metric('Longitud de trazos candidatos',f'{length*k:.1f} {unit}'); d.metric('Ancho mediano aparente',f'{width*k:.2f} {unit}' if width is not None else 'No estimable'); e.metric('Orientación dominante',orient)
    st.caption(f'Cobertura de máscara: {coverage:.2f} %. La longitud suma ramas y puede sobreestimar; el ancho depende de la resolución y del umbral. Sombras, juntas y manchas pueden aparecer en rojo.')
    lines=[f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',f'Elemento: {element} | Ubicación: {site}',f'Modelo: {MODEL}', 'IA: '+(', '.join(f'{l}: {v:.2%}' for l,v in rows) or 'No ejecutada'),f'Longitud candidata: {length*k:.1f} {unit}',f'Ancho mediano aparente: {width*k:.2f} {unit}' if width is not None else 'Ancho no estimable',f'Orientación: {orient}; cobertura: {coverage:.2f} %',f'Umbral: {threshold}; área mínima: {area}; escala: {scale if scale else "sin calibrar"}', 'Resultados experimentales. No equivalen a diagnóstico estructural. Etiquetas y configuración del modelo no verificadas. Confirmar mediante inspección profesional.']
    st.download_button('Descargar ficha PDF',pdf_report(lines,[('Original',rgb),('Máscara experimental',overlay)]),'inspeccion.pdf','application/pdf')
    if st.button('Guardar en historial de sesión'): st.session_state.history.append({'Fecha':lines[0],'Elemento':element,'Ubicación':site,'Longitud':f'{length*k:.1f} {unit}','Orientación':orient,'IA':lines[3]})
if st.session_state.history: st.subheader('Historial temporal'); st.dataframe(st.session_state.history); st.caption('Se pierde al finalizar la sesión.')
st.markdown(f'[Fuente del modelo](https://huggingface.co/{MODEL})')
