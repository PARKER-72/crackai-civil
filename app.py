import io
from pathlib import Path
from datetime import datetime
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from detector import detect
from measurements import measure
from calibration import cylinder_candidate
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape
st.set_page_config(page_title='FissurAI 3.5',page_icon='🔎',layout='wide')
logo=Path(__file__).with_name('logo_upla.png')
a,b=st.columns([1,6])
if logo.exists(): a.image(str(logo),width=80)
b.title('FissurAI 3.5'); b.caption('Universidad Peruana Los Andes · Ingeniería Civil · Chanchamayo')
st.caption('Prototipo experimental de visión artificial. No certifica seguridad estructural.')
element=st.selectbox('Elemento',['Probeta cilíndrica','Columna','Viga','Muro','Losa','Otro'])
mode=st.radio('Origen',['Galería / archivo','Cámara'],horizontal=True)
f=st.file_uploader('Fotografía',type=['jpg','jpeg','png','webp']) if mode.startswith('Galería') else st.camera_input('Fotografía')
@st.cache_data(show_spinner=False)
def analyze(raw, filtered):
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    im.thumbnail((2000,2000))
    rgb=np.array(im)
    mask,overlay=detect(rgb, filtered=filtered)
    return rgb,mask,overlay
filtered=st.checkbox('Reducir marcas de objetos y bordes (experimental)',value=True)
if f:
    raw=f.getvalue()
    import hashlib
    key=hashlib.sha256(raw).hexdigest()
    if st.button('Analizar fotografía',type='primary'): st.session_state['analysis_key']=key
    if st.session_state.get('analysis_key')==key:
        try:
            with st.spinner('Cargando modelo y procesando fotografía...'): rgb,mask,overlay=analyze(raw, filtered)
            a,b=st.columns(2); a.image(rgb,caption='Original'); b.image(overlay,caption='Trayectorias candidatas en rojo')
            result='Posibles fisuras detectadas' if mask.any() else 'No se detectaron fisuras visibles mediante este algoritmo'
            st.subheader(result)
            st.warning('Verifique visualmente las regiones. Bordes, sombras y reglas pueden generar falsos positivos; las fisuras finas pueden pasar inadvertidas.')
            metrics=measure(mask)
            measurement_lines=[]
            if metrics:
                st.subheader('Dimensiones estimadas')
                st.caption(f'Imagen analizada: {rgb.shape[1]} × {rgb.shape[0]} px. Se mide la máscara completa, incluidos posibles falsos positivos.')
                scale=1.0
                unit='px'
                choices=['Sin escala (píxeles)','Referencia conocida']
                if element=='Probeta cilíndrica': choices[1:1]=['Probeta 150 × 300 mm','Probeta 100 × 200 mm']
                calibration=st.selectbox('Referencia de escala',choices,key='cal_'+key)
                pixels=0.0
                real=0.0
                if calibration.startswith('Probeta'):
                    real=300.0 if calibration.startswith('Probeta 150') else 200.0
                    st.caption('Fotografía la probeta completa, vertical, centrada, con fondo uniforme y espacio libre alrededor. Cámara de frente, sin inclinación.')
                    candidate=cylinder_candidate(rgb,real/2,real)
                    if candidate is not None:
                        proposed,preview=candidate
                        st.image(preview,caption='Silueta propuesta para calibración',width=320)
                        if st.checkbox('Confirmo que el contorno coincide con la probeta completa y que su altura real es la seleccionada',key='confirm_'+key+calibration):
                            pixels=proposed
                    else:
                        st.info('No se encontró una silueta suficientemente compatible. Repite la fotografía o usa una referencia conocida.')
                elif calibration=='Referencia conocida':
                    real=st.number_input('Distancia real de referencia (mm)',min_value=0.1,value=100.0,key='real_'+key)
                    pixels=st.number_input('Distancia medida en píxeles de la imagen analizada',min_value=0.0,value=0.0,step=1.0,key='pixels_'+key)
                    if not st.checkbox('Confirmo que medí la referencia en la imagen analizada',key='manual_'+key): pixels=0.0
                if pixels>0:
                    scale=real/pixels
                    unit='mm'
                    st.caption(f'Escala proyectada: {scale:.4f} mm/px')
                    st.warning('Estimación proyectada, no medición física validada. La curvatura y perspectiva afectan las medidas. El ancho corresponde a la máscara neuronal, no a la abertura verificada.')
                    measurement_lines.append(f'Escala: {scale:.6g} mm/px; referencia: {real:g} mm / {pixels:g} px.')
                cols=st.columns(2)
                for i,(label,key,power) in enumerate([('Longitud total','length',1),('Ancho máximo de máscara','maximum',1),('Ancho medio de máscara','mean',1),('Área de máscara','area',2)]):
                    value=metrics[key]*scale**power
                    suffix=unit+('²' if power==2 else '')
                    formatted=f'{value:.2f} {suffix}'
                    cols[i%2].metric(label,formatted)
                    measurement_lines.append(f'{label}: {formatted}')
                measurement_lines.append('Medidas de la máscara segmentada, no verificadas físicamente. Longitud proyectada acumulada; incluye ramificaciones y posibles falsos positivos.')
            notes=st.text_area('Observaciones de inspección')
            lines=[f'Elemento: {element}',f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',result,'Método: segmentación neuronal U-Net ResNet34 (CrackEvo), experimental. Filtro complementario: '+('activado' if filtered else 'desactivado')+'.', 'Sin diagnóstico estructural.',*measurement_lines,notes]
            buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[Paragraph('FissurAI | Ficha experimental',styles['Title'])]
            for line in lines: story.extend([Paragraph(escape(line),styles['BodyText']),Spacer(1,8)])
            for label,arr in [('Original',rgb),('Regiones candidatas',overlay)]:
                img=io.BytesIO(); Image.fromarray(arr).save(img,format='PNG'); img.seek(0); h,w=arr.shape[:2]; k=min(420/w,190/h); story.extend([Paragraph(label,styles['Heading3']),PDFImage(img,width=w*k,height=h*k)])
            SimpleDocTemplate(buf).build(story); st.download_button('Descargar informe PDF',buf.getvalue(),'inspeccion.pdf','application/pdf')
        except Exception as e: st.error(f'No se pudo procesar la fotografía: {e}')
with st.expander('Metodología y referencias técnicas'):
    st.write('Segmentación neuronal experimental con CrackEvo U-Net ResNet34. Modelo: https://huggingface.co/Dihao/crackevo-unet-r34. ASTM C39/C39M y NTP 339.034 contextualizan el ensayo de compresión; ACI 224.1R orienta la evaluación de fisuras y RNE E.060 el concreto armado. No se verifica cumplimiento normativo ni se determina resistencia a partir de una imagen.')
    st.write('Para mejores resultados, fotografíe de cerca la superficie, con iluminación uniforme y sin objetos ajenos. La detección no requiere regla.')
