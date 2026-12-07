import io
from pathlib import Path
from datetime import datetime
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps
import torch
from transformers import ConvNextImageProcessor, AutoModelForImageClassification
from skimage.morphology import skeletonize
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape

MODEL='sensei-ml/concrete_crack_images_classification'
LOGO=Path(__file__).with_name('logo_upla.png')
st.set_page_config(page_title='FissurAI',page_icon='🔎',layout='wide')
@st.cache_resource
def load():
    return ConvNextImageProcessor(size={'shortest_edge':224},image_mean=[.485,.456,.406],image_std=[.229,.224,.225]), AutoModelForImageClassification.from_pretrained(MODEL).eval()

def geometry(rgb,threshold,area):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    n,labels,stats,_=cv2.connectedComponentsWithStats((response>=threshold).astype('uint8'),connectivity=8)
    ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=area]
    return labels,stats,ids

def measure(mask):
    sk=skeletonize(mask.astype(bool)); dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    length=0.
    for dy,dx,w in [(0,1,1),(1,0,1),(1,1,2**.5),(1,-1,2**.5)]:
        a=sk[:sk.shape[0]-dy,max(0,-dx):sk.shape[1]-max(0,dx)]
        b=sk[dy:,max(0,dx):sk.shape[1]-max(0,-dx)]
        length+=w*np.count_nonzero(a&b)
    widths=2*dist[sk]; ys,xs=np.where(sk); angle=None
    if len(xs)>2:
        vals,vecs=np.linalg.eigh(np.cov(np.column_stack([xs,ys]).T))
        if vals[-1]>0 and vals[0]/vals[-1]<.35:
            angle=abs(np.degrees(np.arctan2(vecs[1,-1],vecs[0,-1])))%180; angle=min(angle,180-angle)
    return length,widths,angle,sk

def report(lines,rgb,overlay):
    buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[]
    if LOGO.exists(): story.append(PDFImage(str(LOGO),width=55,height=75))
    story.append(Paragraph('FissurAI | UPLA | Ficha experimental',styles['Title']))
    for line in lines: story.extend([Paragraph(escape(str(line)),styles['BodyText']),Spacer(1,7)])
    for name,arr in [('Original',rgb),('Region candidata',overlay)]:
        b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); b.seek(0); h,w=arr.shape[:2]; k=min(430/w,190/h)
        story.extend([Paragraph(name,styles['Heading3']),PDFImage(b,width=w*k,height=h*k)])
    SimpleDocTemplate(buf).build(story); return buf.getvalue()

st.markdown('''<style>[data-testid="stMetric"]{border:1px solid #42617e;border-radius:14px;padding:14px}.stButton button{border-radius:10px}</style>''',unsafe_allow_html=True)
a,b=st.columns([1,6]);
if LOGO.exists(): a.image(str(LOGO),width=90)
b.title('FissurAI 2.0'); b.markdown('**Universidad Peruana Los Andes · Ingeniería Civil · Chanchamayo**')
if LOGO.exists(): st.sidebar.image(str(LOGO),width=90)
page=st.sidebar.radio('Navegación',['Inicio','Dashboard','Inspección','Monitoreo','Metodología y manual'])
if 'history' not in st.session_state: st.session_state.history=[]
if 'photos' not in st.session_state: st.session_state.photos={}
st.caption('Prototipo académico de inspección visual. No certifica seguridad estructural.')
df=pd.DataFrame(st.session_state.history)
if page=='Inicio':
    st.header('Inspección inteligente de fisuras')
    st.write('Clasificación neuronal, medición digital calibrada, seguimiento e informes de elementos de concreto.')
    a,b,c=st.columns(3); a.info('Detección y clasificación'); b.info('Medición y calibración'); c.info('Monitoreo e informes')
    st.stop()
if page=='Dashboard':
    st.header('Panel de inspecciones'); a,b,c=st.columns(3); a.metric('Registros',len(df)); b.metric('Mediciones calibradas',int(df.Ancho_mm.notna().sum()) if len(df) else 0); c.metric('Proyectos',df.Proyecto.nunique() if len(df) else 0)
    if len(df): st.bar_chart(df.Elemento.value_counts()); st.dataframe(df)
    else: st.info('Aún no hay registros.')
    st.stop()
if page=='Metodología y manual':
    st.header('Metodología y manual')
    st.write('1. Fotografíe perpendicularmente con una regla en el mismo plano. 2. Seleccione el elemento y cargue la foto. 3. Ejecute la IA. 4. Ajuste el contraste y seleccione la región. 5. Introduzca la distancia real y su equivalente en píxeles. 6. Verifique con fisurómetro y exporte el informe.')
    st.write('La máscara se obtiene mediante black-hat y filtrado de regiones; no es segmentación neuronal. La longitud se estima por enlaces del esqueleto y el ancho mediante transformada de distancia. La profundidad no es medible con una sola fotografía.')
    st.write('Referencias de consulta: ACI 224.1R y RNE E.060. No se implementan límites normativos automáticos. La exactitud, licencia y correspondencia de clases requieren validación.')
    st.markdown(f'[Modelo utilizado](https://huggingface.co/{MODEL})'); st.stop()
if page=='Monitoreo':
    st.header('Seguimiento de fisuras'); old=st.file_uploader('Importar respaldo CSV',type=['csv'])
    if old and st.button('Importar registros'):
        try:
            imported=pd.read_csv(old)
            if not {'Proyecto','Elemento','Ubicación','ID','Fecha','Ancho_mm','Longitud_mm'}.issubset(imported.columns): raise ValueError('Formato de respaldo incompatible')
            st.session_state.history=pd.concat([df,imported],ignore_index=True).drop_duplicates().to_dict('records'); st.rerun()
        except Exception as e: st.error(str(e))
    if len(df):
        st.dataframe(df); st.download_button('Exportar CSV',df.to_csv(index=False).encode('utf-8-sig'),'historial.csv','text/csv')
        keys=df[['Proyecto','Elemento','Ubicación','ID']].fillna('').astype(str).agg(' | '.join,axis=1); choice=st.selectbox('Fisura',keys.unique()); sub=df[keys==choice].copy(); sub.Fecha=pd.to_datetime(sub.Fecha,errors='coerce'); sub=sub.dropna(subset=['Fecha']).sort_values('Fecha'); st.line_chart(sub.set_index('Fecha')[['Ancho_mm','Longitud_mm']].apply(pd.to_numeric,errors='coerce'))
        photos=[st.session_state.photos.get(str(x)) for x in sub.get('Registro',[])]; photos=[x for x in photos if x is not None]
        if len(photos)>=2:
            a,b=st.columns(2); a.image(photos[0],caption='Primera foto'); b.image(photos[-1],caption='Última foto')
    st.warning('Historial temporal. Exporte el CSV antes de cerrar; las fotos no se guardan en el CSV.'); st.stop()
project=st.sidebar.text_input('Proyecto','Proyecto 01'); element=st.sidebar.selectbox('Elemento',['Columna','Viga','Muro','Losa','Pavimento','Otro']); site=st.sidebar.text_input('Ubicación o código'); ident=st.sidebar.text_input('ID de fisura','F-001')
mode=st.radio('Origen',['Archivo','Cámara'],horizontal=True); f=st.file_uploader('Fotografía',type=['jpg','jpeg','png']) if mode=='Archivo' else st.camera_input('Fotografía')
if not f: st.stop()
import hashlib
raw=f.getvalue(); key=hashlib.sha256(raw).hexdigest()
try:
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB'); im.thumbnail((3000,3000)); rgb=np.array(im)
except Exception as e: st.error(str(e)); st.stop()
st.caption(f'Imagen de trabajo: {im.width} × {im.height} px. La calibración debe corresponder a esta resolución.')
buf=io.BytesIO(); im.save(buf,format='PNG'); st.download_button('Imagen de trabajo para calibración',buf.getvalue(),'referencia.png','image/png')
if st.button('Analizar con IA',type='primary'):
    try:
        with st.spinner('Analizando...'):
            p,m=load()
            with torch.inference_mode(): probs=m(**p(images=im,return_tensors='pt')).logits.softmax(-1)[0]
            st.session_state.pred=(key,[float(v) for v in probs])
    except Exception as e: st.error(str(e))
pred=st.session_state.get('pred'); probs=pred[1] if pred and pred[0]==key else []
verified=st.selectbox('Correspondencia de clases (solo seleccionar si fue verificada)',['Sin verificar','Clase A = presencia de fisura','Clase B = presencia de fisura'])
names=['Clase A (sin verificar)','Clase B (sin verificar)'] if verified=='Sin verificar' else (['Presencia de fisura','Sin fisura detectada'] if verified.startswith('Clase A') else ['Sin fisura detectada','Presencia de fisura'])
rows=[(names[i] if i<2 else f'Clase {i+1}',v) for i,v in enumerate(probs)]
for name,v in sorted(rows,key=lambda x:-x[1]): st.write(f'{name}: {v:.2%}'); st.progress(v)
st.caption('Probabilidad del modelo, no exactitud validada.')
threshold=st.slider('Umbral de contraste',5,80,20); area=st.slider('Área mínima (px²)',5,500,30)
labels,stats,ids=geometry(rgb,threshold,area); ids=sorted(ids,key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)
selected=st.selectbox('Región candidata',['Todas']+ids[:100],format_func=lambda x:'Todas' if x=='Todas' else f'Región {ids.index(x)+1}')
mask=np.isin(labels,ids if selected=='Todas' else [selected]).astype('uint8'); length,widths,angle,sk=measure(mask)
scale=None
if st.checkbox('Calibrar en milímetros'):
    a,b=st.columns(2); mm=a.number_input('Referencia real (mm)',min_value=.01,value=50.); px=b.number_input('Referencia medida en imagen de trabajo (px)',min_value=1.,value=500.)
    if st.checkbox('Confirmo referencia en el mismo plano y resolución'): scale=mm/px
k=scale or 1.; unit='mm' if scale else 'px'; orient='No estimable' if angle is None else ('Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal')
fmt=lambda v:f'{v*k:.2f} {unit}'
med=float(np.median(widths)) if len(widths) else None
metrics=[('Longitud candidata',fmt(length)),('Abertura mínima aparente',fmt(widths.min()) if len(widths) else 'No estimable'),('Abertura máxima aparente',fmt(widths.max()) if len(widths) else 'No estimable'),('Abertura promedio aparente',fmt(widths.mean()) if len(widths) else 'No estimable'),('Orientación',orient),('Área de máscara',f'{mask.sum()*k*k:.2f} {unit}²')]
for i in range(0,len(metrics),3):
    for col,(name,value) in zip(st.columns(3),metrics[i:i+3]): col.metric(name,value)
if scale: st.caption(f'Resolución nominal: {scale:.4f} mm/px. No equivale a exactitud.'); st.write(f'Longitud candidata: {length*scale/10:.2f} cm')
else: st.info('Sin escala confirmada solo se muestran píxeles.')
overlay=rgb.copy(); overlay[mask>0]=(.35*rgb[mask>0]+.65*np.array([255,35,35])).astype('uint8'); a,b=st.columns(2); a.image(rgb,caption='Original'); b.image(overlay,caption='Región candidata')
with st.expander('Mapa de concentración y esqueleto'):
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(cv2.GaussianBlur(mask.astype('float32'),(0,0),12)*255,0,255)),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB); a,b=st.columns(2); a.image(heat,caption='Concentración de máscara, no riesgo'); b.image(sk.astype('uint8')*255,caption='Esqueleto')
st.warning('Sombras, manchas y juntas pueden confundirse con fisuras. Verifique con fisurómetro. La orientación no determina la causa ni la seguridad estructural.')
notes=st.text_area('Observaciones de campo'); lines=[f'Proyecto: {project} | Elemento: {element} | Ubicación: {site} | ID: {ident}',f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',* [f'{n}: {v}' for n,v in metrics], 'IA: '+(', '.join(f'{n}: {v:.2%}' for n,v in rows) or 'No ejecutada'),f'Escala: {scale} mm/px' if scale else 'Sin calibración',notes,'Resultados experimentales. Confirmar mediante inspección profesional.']
st.download_button('Descargar informe PDF',report(lines,rgb,overlay),'inspeccion.pdf','application/pdf')
if st.button('Guardar inspección'):
    if not all(x.strip() for x in [project,site,ident]): st.error('Complete proyecto, ubicación e ID.')
    else:
        import uuid
        rec=str(uuid.uuid4()); st.session_state.history.append(dict(Registro=rec,Proyecto=project,Elemento=element,Ubicación=site,ID=ident,Fecha=datetime.now().isoformat(),Ancho_mm=med*scale if scale and med is not None else None,Longitud_mm=length*scale if scale else None,Orientación=orient,Observaciones=notes)); photo=im.copy(); photo.thumbnail((800,800)); st.session_state.photos[rec]=np.array(photo); st.success('Guardado en sesión. Exporte el CSV en Monitoreo.')
