import streamlit as st
from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
import csv, io
from datetime import datetime
st.set_page_config(page_title='CrackAI Civil',page_icon='🔍',layout='wide')
st.title('CrackAI Civil 1.0')
st.caption('Inspección preliminar de concreto · Chanchamayo 2026')
MODEL='sensei-ml/concrete_crack_images_classification'
@st.cache_resource
def load():
    from transformers import ConvNextImageProcessor
    p = ConvNextImageProcessor(
        size={"shortest_edge": 224},
        do_resize=True,
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225]
    )
    m = AutoModelForImageClassification.from_pretrained(MODEL).eval()
    return p, m
st.sidebar.header('Ficha de inspección')
element=st.sidebar.selectbox('Elemento',['Columna','Viga','Losa','Muro','Otro'])
site=st.sidebar.text_input('Ubicación')
mode=st.radio('Origen de imagen',['Archivo','Cámara'],horizontal=True)
f=st.file_uploader('Fotografía de concreto',type=['jpg','jpeg','png']) if mode=='Archivo' else st.camera_input('Capturar fotografía')
st.info('Modelo de clasificación de terceros. No mide fisuras, no localiza píxeles ni determina seguridad estructural.')
if f:
    try:
        im=ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        a,b=st.columns(2)
        a.image(im,caption='Fotografía original',use_container_width=True)
        if b.button('Analizar con IA',type='primary'):
            with st.spinner('Cargando red neuronal y analizando…'):
                p,m=load()
                with torch.inference_mode():
                    probs=m(**p(images=im,return_tensors='pt')).logits.softmax(-1)[0]
                rows=[(str(m.config.id2label.get(j,j)),float(v)) for j,v in enumerate(probs)]
                rows.sort(key=lambda x:x[1],reverse=True)
            b.subheader('Resultado del modelo')
            for label,score in rows:
                b.write(f'{label}: {score:.2%}')
                b.progress(score)
            b.warning('Confirmar mediante inspección profesional. La confianza no equivale a precisión validada.')
            buf=io.StringIO(); w=csv.writer(buf); w.writerow(['Fecha','Elemento','Ubicación','Modelo','Clase original','Confianza']);
            for label,score in rows: w.writerow([datetime.now().isoformat(),element,site,MODEL,label,score])
            b.download_button('Descargar ficha CSV',buf.getvalue().encode('utf-8-sig'),'inspeccion.csv','text/csv')
    except Exception as e:
        st.error(f'No se pudo completar el análisis: {e}')
st.markdown('[Fuente del modelo](https://huggingface.co/'+MODEL+')')
