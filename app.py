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

def geometry(rgb,threshold,area,min_length=20,thinness=2.5):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    n,labels,stats,_=cv2.connectedComponentsWithStats((response>=threshold).astype('uint8'),connectivity=8)
    ids=[]
    for i in range(1,n):
        x,y,w,h,a=stats[i]
        if a<area or max(w,h)<min_length:
            continue
        region=(labels[y:y+h,x:x+w]==i)
        path=skeletonize(region)
        count=int(path.sum())
        if count>=min_length and count*count/max(int(a),1)>=thinness:
            ids.append(i)
    return labels,stats,ids

def measure(mask):
    sk=skeletonize(mask.astype(bool)); dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    length=0.
    for dy,dx,w in [(0,1,1),(1,0,1),(1,1,2**.5),(1,-1,2**.5)]:
        a=sk[:sk.shape[0]-dy,max(0,-dx):sk.shape[1]-max(0,dx)]
        b=sk[dy:,max(0,dx):sk.shape[1]-max(0,-dx)]
        length+=w*np.count_nonzero(a&b)
    widths=np.maximum(1,2*dist[sk]-1); ys,xs=np.where(sk); angle=None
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
b.title('FissurAI 2.3'); b.markdown('**Universidad Peruana Los Andes · Ingeniería Civil · Chanchamayo**')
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
    st.write('Referencias de consulta: ACI 224.1R y RNE E.060. Se incluyen valores orientativos de ACI 224R-01, tabla 4.1, para concreto armado bajo cargas de servicio; no constituyen diagnóstico de seguridad ni límites obligatorios del RNE. La exactitud, licencia y correspondencia de clases requieren validación.')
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
original=im.copy()
photo_key=key
st.subheader('1. Calibración en fotografía completa')
scale=None
from streamlit_image_coordinates import streamlit_image_coordinates
if st.checkbox('Calibrar en milímetros'):
    st.write('Seleccione dos marcas conocidas de la regla en la imagen. Use una foto perpendicular y una referencia coplanar.')
    mm=st.number_input('Distancia real entre marcas (mm)',min_value=0.01,value=10.)
    preview=im.copy(); preview.thumbnail((650,650))
    click=streamlit_image_coordinates(preview,key='points'+key)
    state='calpoints'+key
    if state not in st.session_state: st.session_state[state]=[]
    a,b,c=st.columns(3)
    if a.button('Registrar punto 1',key='p1'+key) and click:
        st.session_state[state]=[click]
    if b.button('Registrar punto 2',key='p2'+key) and click and st.session_state[state]:
        st.session_state[state]=[st.session_state[state][0],click]
    if c.button('Reiniciar puntos',key='reset'+key): st.session_state[state]=[]
    pts=st.session_state[state]
    st.write('Puntos registrados:',len(pts))
    if len(pts)==2:
        px=float(np.hypot((pts[1]['x']-pts[0]['x'])*im.width/preview.width,(pts[1]['y']-pts[0]['y'])*im.height/preview.height))
        st.write(f'Distancia en imagen de trabajo: {px:.2f} px')
        if px>0 and st.checkbox('Confirmo referencia coplanar y marcas correctas',key='cal'+key+str(pts)+str(mm)): scale=mm/px

st.subheader('2. Seleccionar únicamente la fisura')
st.info('Marque dos esquinas opuestas de un rectángulo que contenga la fisura, sin incluir regla, mano ni sombras. La escala de la foto completa se conserva.')
from PIL import ImageDraw
preview_roi=original.copy(); preview_roi.thumbnail((700,700))
roi_state='roi'+photo_key
if roi_state not in st.session_state: st.session_state[roi_state]=[]
pts_roi=st.session_state[roi_state]
click_roi=streamlit_image_coordinates(preview_roi,key='roi_click'+photo_key)
a,b,c=st.columns(3)
if a.button('Registrar esquina 1',key='r1'+photo_key) and click_roi:
    st.session_state[roi_state]=[click_roi]
if b.button('Registrar esquina 2',key='r2'+photo_key) and click_roi and st.session_state[roi_state]:
    st.session_state[roi_state]=[st.session_state[roi_state][0],click_roi]
if c.button('Reiniciar zona',key='rr'+photo_key): st.session_state[roi_state]=[]
pts_roi=st.session_state[roi_state]
if len(pts_roi)!=2:
    st.info(f'Esquinas registradas: {len(pts_roi)}/2. Complete la selección para analizar.')
    st.stop()
x0,x1=sorted(round(v['x']*original.width/preview_roi.width) for v in pts_roi)
y0,y1=sorted(round(v['y']*original.height/preview_roi.height) for v in pts_roi)
x0,x1=max(0,x0),min(original.width,x1)
y0,y1=max(0,y0),min(original.height,y1)
if x1-x0<20 or y1-y0<20:
    st.warning('Zona demasiado pequeña. Reinicie y seleccione otra zona.'); st.stop()
marked=original.copy(); ImageDraw.Draw(marked).rectangle((x0,y0,x1-1,y1-1),outline='lime',width=max(2,original.width//300))
st.image(marked,caption='Zona seleccionada en la fotografía completa')
im=original.crop((x0,y0,x1,y1)); rgb=np.array(im)
key=hashlib.sha256(rgb.tobytes()+str((x0,y0,x1,y1)).encode()).hexdigest()
st.image(im,caption='Solo esta zona se analizará')
if not st.checkbox('Confirmo que la zona no contiene regla, mano ni otros objetos',key='roi_confirm'+key): st.stop()
st.caption(f'Zona: {im.width} × {im.height} px. Recorte sin redimensionar: conserva la escala original.')
if st.button('Analizar con IA',type='primary'):
    try:
        with st.spinner('Analizando...'):
            p,m=load()
            with torch.inference_mode(): probs=m(**p(images=im,return_tensors='pt')).logits.softmax(-1)[0]
            st.session_state.pred=(key,[float(v) for v in probs])
    except Exception as e: st.error(str(e))
pred=st.session_state.get('pred'); probs=pred[1] if pred and pred[0]==key else []
verified=st.selectbox('Correspondencia de clases (solo seleccionar si fue verificada)',['Sin verificar','Clase A = presencia de fisura','Clase B = presencia de fisura'])
names=['Clase 0 — significado pendiente','Clase 1 — significado pendiente'] if verified=='Sin verificar' else (['Presencia de fisura','Sin fisura detectada'] if verified.startswith('Clase A') else ['Sin fisura detectada','Presencia de fisura'])
rows=[(names[i] if i<2 else f'Clase {i+1}',v) for i,v in enumerate(probs)]
for name,v in sorted(rows,key=lambda x:-x[1]): st.write(f'{name}: {v:.2%}'); st.progress(v)
st.caption('Puntuación del modelo, no exactitud validada. No confirma seguridad estructural.')
if rows and verified=='Sin verificar':
    st.info('Clasificación experimental: falta verificar la correspondencia de clases con datos etiquetados.')
st.subheader('Medición de regiones candidatas')
threshold=st.slider('Umbral de contraste',5,80,20); area=st.slider('Área mínima (px²)',5,500,30)
min_length=st.slider('Longitud mínima de región (px)',5,150,20)
thinness=st.slider('Filtro de regiones alargadas',1.0,20.0,2.5)
labels,stats,ids=geometry(rgb,threshold,area,min_length,thinness); ids=sorted(ids,key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)
selected=st.selectbox('Región candidata',['Todas']+ids[:100],index=1 if ids else 0,format_func=lambda x:'Todas (solo exploración)' if x=='Todas' else f'Región {ids.index(x)+1}')
mask=np.isin(labels,ids if selected=='Todas' else [selected]).astype('uint8'); length,widths,angle,sk=measure(mask)

k=scale or 1.; unit='mm' if scale else 'px'; orient='No estimable' if angle is None else ('Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal')
fmt=lambda v:f'{v*k:.2f} {unit}'
med=float(np.mean(widths)) if len(widths) else None
metrics=[('Longitud candidata',fmt(length)),('Abertura mínima aparente',fmt(widths.min()) if len(widths) else 'No estimable'),('Abertura máxima aparente',fmt(widths.max()) if len(widths) else 'No estimable'),('Abertura promedio aparente',fmt(widths.mean()) if len(widths) else 'No estimable'),('Orientación',orient),('Área de máscara',f'{mask.sum()*k*k:.2f} {unit}²')]
for i in range(0,len(metrics),3):
    for col,(name,value) in zip(st.columns(3),metrics[i:i+3]): col.metric(name,value)
if scale: st.caption(f'Resolución nominal: {scale:.4f} mm/px. No equivale a exactitud.'); st.write(f'Longitud candidata: {length*scale/10:.2f} cm')
else: st.info('Sin escala confirmada solo se muestran píxeles.')
overlay=rgb.copy(); overlay[mask>0]=(.35*rgb[mask>0]+.65*np.array([255,35,35])).astype('uint8'); a,b=st.columns(2); a.image(rgb,caption='Original'); b.image(overlay,caption='Región candidata')
with st.expander('Mapa de concentración y esqueleto'):
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(cv2.GaussianBlur(mask.astype('float32'),(0,0),12)*255,0,255)),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB); a,b=st.columns(2); a.image(heat,caption='Concentración de máscara, no riesgo'); b.image(sk.astype('uint8')*255,caption='Esqueleto')
st.warning('Sombras, manchas y juntas pueden confundirse con fisuras. Verifique con fisurómetro. La orientación no determina la causa ni la seguridad estructural.')
st.subheader('Evaluación técnica preliminar')
recommendations={
'Columna':'Revisar continuidad de la fisura, desprendimientos y deformaciones; solicitar evaluación profesional si afecta el elemento resistente.',
'Viga':'Registrar posición respecto a apoyos y centro de luz; verificar posibles deformaciones y solicitar evaluación estructural.',
'Muro':'Revisar juntas, humedad y movimientos diferenciales; identificar si el muro es portante.',
'Losa':'Revisar distribución de fisuras, humedad, deformaciones y condiciones de apoyo.',
'Pavimento':'Registrar ubicación, patrón, juntas y posibles escalonamientos.',
'Otro':'Identificar material, función y condiciones de exposición antes de interpretar el daño.'}
recommendation=recommendations[element]
st.write(recommendation)
confirmed=st.checkbox('Verifiqué visualmente que la región seleccionada corresponde a una fisura individual',key='confirm'+key+str(selected)+str(threshold)+str(area)+str(min_length)+str(thinness))
if not confirmed or selected=='Todas' or not len(widths):
    st.info('Seleccione y confirme una región individual antes de guardar mediciones.')
st.subheader('Comparación referencial y validación')
refs={'No aplica / exposición no determinada':None,'Seco o protegido':0.41,'Húmedo o suelo':0.30,'Sales de deshielo':0.18,'Agua de mar / ciclos húmedo-seco':0.15,'Retención de agua':0.10}
exposure=st.selectbox('Exposición del concreto armado (ACI 224R-01, tabla 4.1)',list(refs))
limit=refs[exposure]; comparison='No evaluado'; validation='No realizada'
if scale and confirmed and selected!='Todas' and len(widths):
    maximum=float(widths.max()*scale)
    if limit is not None and maximum/scale>=3:
        comparison=f'{maximum:.3f} mm frente a {limit:.2f} mm: '+('supera referencia' if maximum>limit else 'no supera referencia')
        st.write(comparison)
    if maximum/scale<3: st.warning('Abertura representada por menos de 3 píxeles: resolución insuficiente para una estimación robusta.')
    if st.checkbox('Registrar comparación experimental con fisurómetro'):
        reference=st.number_input('Abertura máxima de referencia en la misma región (mm)',min_value=0.001,value=0.30,format='%.3f')
        error=abs(maximum-reference); validation=f'Referencia: {reference:.3f} mm; error absoluto: {error:.3f} mm; error relativo: {100*error/reference:.2f}%'
        st.write(validation)
st.caption('ACI 224R-01: valores orientativos bajo cargas de servicio. RNE E.060: marco nacional. No determina seguridad estructural. Comparar solo regiones y magnitudes equivalentes.')
notes=st.text_area('Observaciones de campo'); lines=[f'Proyecto: {project} | Elemento: {element} | Ubicación: {site} | ID: {ident}',f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',* [f'{n}: {v}' for n,v in metrics], 'IA: '+(', '.join(f'{n}: {v:.2%}' for n,v in rows) or 'No ejecutada'),f'Escala: {scale} mm/px' if scale else 'Sin calibración',f'Recomendación: {recommendation}',f'Región verificada visualmente: {confirmed and selected != "Todas" and bool(len(widths))}',f'Exposición: {exposure}',f'Comparación ACI 224R-01: {comparison}',f'Validación: {validation}',notes,'Resultados experimentales. Confirmar mediante inspección profesional.']
st.download_button('Descargar informe PDF',report(lines,rgb,overlay),'inspeccion.pdf','application/pdf')
if st.button('Guardar inspección'):
    if not confirmed or selected=='Todas' or not len(widths): st.error('Confirme una región individual antes de guardar.')
    elif not all(x.strip() for x in [project,site,ident]): st.error('Complete proyecto, ubicación e ID.')
    else:
        import uuid
        rec=str(uuid.uuid4()); st.session_state.history.append(dict(Registro=rec,Proyecto=project,Elemento=element,Ubicación=site,ID=ident,Fecha=datetime.now().isoformat(),Ancho_mm=med*scale if scale and med is not None else None,Longitud_mm=length*scale if scale else None,Orientación=orient,Observaciones=notes)); photo=im.copy(); photo.thumbnail((800,800)); st.session_state.photos[rec]=np.array(photo); st.success('Guardado en sesión. Exporte el CSV en Monitoreo.')
