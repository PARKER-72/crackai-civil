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

@st.cache_resource
def load_segformer():
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    model_id='onebeans/segformer_crack_detection'
    revision='07c359b7df0b909c58b080f21609d3a77135815e'
    return SegformerImageProcessor.from_pretrained(model_id,revision=revision), SegformerForSemanticSegmentation.from_pretrained(model_id,revision=revision).eval()

@st.cache_data(max_entries=4,show_spinner=False)
def segment_cracks(rgb):
    processor,model=load_segformer()
    def predict(tile):
        with torch.inference_mode():
            logits=model(**processor(images=Image.fromarray(tile),return_tensors='pt')).logits
            logits=torch.nn.functional.interpolate(logits,size=tile.shape[:2],mode='bilinear',align_corners=False)
            return logits.softmax(dim=1)[0,1].cpu().numpy()
    h,w=rgb.shape[:2]
    full=predict(rgb)
    # Four overlapping crops preserve fine details without drawing artificial bridges.
    th,tw=max(1,int(h*.65)),max(1,int(w*.65))
    acc=np.zeros((h,w),np.float32)
    weights=np.zeros((h,w),np.float32)
    window=np.maximum(np.outer(np.hanning(th) if th>2 else np.ones(th),np.hanning(tw) if tw>2 else np.ones(tw)),.15).astype(np.float32)
    for y in sorted(set([0,h-th])):
        for x in sorted(set([0,w-tw])):
            p=predict(rgb[y:y+th,x:x+tw])
            acc[y:y+th,x:x+tw]+=p*window
            weights[y:y+th,x:x+tw]+=window
    return np.maximum(full,acc/np.maximum(weights,1e-6))

def photo_quality(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    if max(h,w)>800:
        k=800/max(h,w)
        gray=cv2.resize(gray,(max(1,round(w*k)),max(1,round(h*k))),interpolation=cv2.INTER_AREA)
    brightness=float(gray.mean())
    sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    warnings=[]
    if brightness<55: warnings.append('Imagen posiblemente oscura.')
    if brightness>215: warnings.append('Imagen posiblemente sobreexpuesta.')
    if sharpness<45: warnings.append('Posible desenfoque o bajo contraste.')
    return warnings

def branch_pattern(sk):
    if not sk.any(): return 'No evaluable'
    binary=sk.astype('uint8')
    neighbors=cv2.filter2D(binary,cv2.CV_16S,np.ones((3,3),np.uint8))-binary
    junctions=((neighbors>=3)&sk).astype('uint8')
    n,_,stats,_=cv2.connectedComponentsWithStats(junctions,connectivity=8)
    return 'Posibles ramificaciones' if n>1 else 'Sin ramificaciones detectadas'

def orientation(mask):
    sk=skeletonize(mask.astype(bool)); ys,xs=np.where(sk); angle=None
    if len(xs)>2:
        vals,vecs=np.linalg.eigh(np.cov(np.column_stack([xs,ys]).T))
        if vals[-1]>0 and vals[0]/vals[-1]<.35:
            angle=abs(np.degrees(np.arctan2(vecs[1,-1],vecs[0,-1])))%180; angle=min(angle,180-angle)
    return angle,sk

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
b.title('FissurAI 2.4'); b.markdown('**Universidad Peruana Los Andes · Ingeniería Civil · Chanchamayo**')
if LOGO.exists(): st.sidebar.image(str(LOGO),width=90)
page=st.sidebar.radio('Navegación',['Inicio','Dashboard','Inspección','Monitoreo','Metodología y manual'])
if 'history' not in st.session_state: st.session_state.history=[]
if 'photos' not in st.session_state: st.session_state.photos={}
st.caption('Prototipo académico de inspección visual. No certifica seguridad estructural.')
df=pd.DataFrame(st.session_state.history)
if page=='Inicio':
    st.header('Inspección inteligente de fisuras')
    st.write('Clasificación neuronal experimental, detección visual, seguimiento e informes de elementos de concreto.')
    a,b,c=st.columns(3); a.info('Detección y clasificación'); b.info('Visualización de fisuras'); c.info('Monitoreo e informes')
    st.stop()
if page=='Dashboard':
    st.header('Panel de inspecciones'); a,b,c=st.columns(3); a.metric('Registros',len(df)); b.metric('Registros confirmados',len(df)); c.metric('Proyectos',df.Proyecto.nunique() if len(df) else 0)
    if len(df): st.bar_chart(df.Elemento.value_counts()); st.dataframe(df)
    else: st.info('Aún no hay registros.')
    st.stop()
if page=='Metodología y manual':
    st.header('Metodología y manual')
    st.write('1. Fotografíe con buena iluminación. 2. Seleccione el elemento y cargue la foto. 3. Seleccione la zona de concreto. 4. Ajuste la detección. 5. Confirme visualmente y exporte el informe.')
    st.write('La máscara estándar se obtiene mediante black-hat y filtrado de regiones. El modo SegFormer experimental utiliza segmentación neuronal por fragmentos superpuestos. No se estiman dimensiones físicas ni seguridad estructural. La clasificación neuronal requiere validación de sus clases.')
    st.markdown(f'[Modelo utilizado](https://huggingface.co/{MODEL})'); st.stop()
if page=='Monitoreo':
    st.header('Seguimiento de fisuras'); old=st.file_uploader('Importar respaldo CSV',type=['csv'])
    if old and st.button('Importar registros'):
        try:
            imported=pd.read_csv(old)
            if not {'Proyecto','Elemento','Ubicación','ID','Fecha'}.issubset(imported.columns): raise ValueError('Formato de respaldo incompatible')
            st.session_state.history=pd.concat([df,imported],ignore_index=True).drop_duplicates().to_dict('records'); st.rerun()
        except Exception as e: st.error(str(e))
    if len(df):
        df=df.drop(columns=['Ancho_mm','Longitud_mm'],errors='ignore'); st.dataframe(df); st.download_button('Exportar CSV',df.to_csv(index=False).encode('utf-8-sig'),'historial.csv','text/csv')
        keys=df[['Proyecto','Elemento','Ubicación','ID']].fillna('').astype(str).agg(' | '.join,axis=1); choice=st.selectbox('Fisura',keys.unique()); sub=df[keys==choice].copy(); sub.Fecha=pd.to_datetime(sub.Fecha,errors='coerce'); sub=sub.dropna(subset=['Fecha']).sort_values('Fecha'); st.write('Comparación visual de registros ordenados por fecha.')
        photos=[st.session_state.photos.get(str(x)) for x in sub.get('Registro',[])]; photos=[x for x in photos if x is not None]
        if len(photos)>=2:
            a,b=st.columns(2); a.image(photos[0],caption='Primera foto'); b.image(photos[-1],caption='Última foto')
    st.warning('Historial temporal. Exporte el CSV antes de cerrar; las fotos no se guardan en el CSV.'); st.stop()
project=st.sidebar.text_input('Proyecto','Proyecto 01'); element=st.sidebar.selectbox('Elemento',['Probeta cilíndrica','Columna','Viga','Muro','Losa','Pavimento','Otro']); site=st.sidebar.text_input('Ubicación o código'); ident=st.sidebar.text_input('ID de fisura','F-001')
mode=st.radio('Origen',['Archivo','Cámara'],horizontal=True); f=st.file_uploader('Fotografía',type=['jpg','jpeg','png']) if mode=='Archivo' else st.camera_input('Fotografía')
if not f: st.stop()
import hashlib
raw=f.getvalue(); key=hashlib.sha256(raw).hexdigest()
try:
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB'); im.thumbnail((3000,3000)); rgb=np.array(im)
except Exception as e: st.error(str(e)); st.stop()
original=im.copy()
photo_key=key
from PIL import ImageDraw

def select_two(image, token, rectangle=False):
    # Native Streamlit controls remain usable even if image clicks fail.
    w,h=image.size
    st.caption('Ajusta las coordenadas con los controles. La vista previa muestra los puntos y la zona en tiempo real.')
    a,b=st.columns(2)
    with a:
        x1=st.slider('Punto 1 — X',0,w-1,int(w*.15),key=token+'x1')
        y1=st.slider('Punto 1 — Y',0,h-1,int(h*.2),key=token+'y1')
    with b:
        x2=st.slider('Punto 2 — X',0,w-1,int(w*.75),key=token+'x2')
        y2=st.slider('Punto 2 — Y',0,h-1,int(h*.8),key=token+'y2')
    marked=image.copy(); d=ImageDraw.Draw(marked)
    if rectangle: d.rectangle((min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2)),outline='lime',width=3)
    else: d.line((x1,y1,x2,y2),fill='lime',width=3)
    for x,y,c,n in [(x1,y1,'red','1'),(x2,y2,'blue','2')]:
        d.ellipse((x-5,y-5,x+5,y+5),fill=c,outline='white',width=2); d.text((x+8,y),n,fill=c,stroke_width=1,stroke_fill='white')
    st.image(marked,caption='Puntos 1 y 2 — ajusta hasta que coincidan con las marcas o esquinas')
    return [{'x':x1,'y':y1},{'x':x2,'y':y2}]

st.subheader('1. Seleccionar zona de concreto')
st.info('Ajusta las dos esquinas para encerrar la fisura sin incluir regla, mano ni sombras.')
preview_roi=original.copy(); preview_roi.thumbnail((900,900))
pts_roi=select_two(preview_roi,'roi24'+photo_key,True)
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
st.subheader('Control de calidad fotográfica')
quality=photo_quality(rgb)
if quality:
    for warning in quality: st.warning(warning)
else: st.success('Sin alertas básicas de iluminación o nitidez.')
st.caption('Control orientativo mediante umbrales experimentales; no garantiza una detección correcta.')
if not st.checkbox('Confirmo que la zona no contiene regla, mano ni otros objetos',key='roi_confirm'+key): st.stop()
st.caption(f'Zona: {im.width} × {im.height} px. Recorte de la fotografía original.')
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
st.subheader('2. Detección de regiones candidatas')
threshold=st.slider('Umbral de contraste',5,80,20); area=st.slider('Área mínima (px²)',5,500,30)
min_length=st.slider('Longitud mínima de región (px)',5,150,20)
thinness=st.slider('Filtro de regiones alargadas',1.0,20.0,2.5)
detection_mode=st.radio('Modo de detección',['Estándar (2.4)','Fisuras finas (experimental)','SegFormer (experimental)'],horizontal=True)
analysis_rgb=rgb
if detection_mode.startswith('Fisuras finas'):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    enhanced=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    analysis_rgb=cv2.cvtColor(enhanced,cv2.COLOR_GRAY2RGB)
    st.caption('Modo experimental: mejora el contraste local; puede aumentar falsos positivos. Seleccione Todas para revisar fragmentos desconectados.')
if detection_mode.startswith('SegFormer'):
    st.caption('Segmentación neuronal experimental por fragmentos superpuestos. Se combinan probabilidades sin dibujar conexiones artificiales.')
    confidence=st.slider('Umbral de probabilidad de fisura',0.10,0.95,0.30,0.05)
    try:
        with st.spinner('Cargando modelo y segmentando...'):
            prob=segment_cracks(rgb)
        candidate=(prob>=confidence).astype('uint8')
        n,labels,stats,_=cv2.connectedComponentsWithStats(candidate,connectivity=8)
        ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=3]
        clean=st.checkbox('Reducir manchas aisladas (experimental)',value=False)
        if clean:
            kept=[]
            for i in ids:
                x,y,w,h,a=stats[i]
                region=labels[y:y+h,x:x+w]==i
                length=int(skeletonize(region).sum())
                if length>=5 and length*length/max(int(a),1)>=2.0:
                    kept.append(i)
            ids=kept
        st.caption('El filtro puede omitir fragmentos cortos reales. Desactívelo para comparar.')
    except Exception as e:
        st.error('No se pudo ejecutar SegFormer. Seleccione el modo estándar para continuar.')
        st.caption(str(e))
        st.stop()
else:
    labels,stats,ids=geometry(analysis_rgb,threshold,area,min_length,thinness)
ids=sorted(ids,key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)
selected=st.selectbox('Región candidata',['Todas']+ids[:100],index=0 if detection_mode.startswith('SegFormer') else (1 if ids else 0),key='region_v3'+key+detection_mode+str(clean if detection_mode.startswith('SegFormer') else False),format_func=lambda x:'Todas (solo exploración)' if x=='Todas' else f'Región {ids.index(x)+1}')
mask=np.isin(labels,ids if selected=='Todas' else [selected]).astype('uint8'); angle,sk=orientation(mask)
orient='No estimable' if not mask.any() else ('Mixta o no definida' if angle is None else ('Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal'))

pattern=branch_pattern(sk)
metrics=[('Patrón geométrico',pattern),('Detección candidata','Presente' if mask.any() else 'No detectada'),('Orientación',orient)]
for col,(name,value) in zip(st.columns(3),metrics): col.metric(name,value)

overlay=rgb.copy(); overlay[mask>0]=(.35*rgb[mask>0]+.65*np.array([255,35,35])).astype('uint8'); a,b=st.columns(2); a.image(rgb,caption='Original'); b.image(overlay,caption='Región candidata')
with st.expander('Mapa de concentración y esqueleto'):
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(cv2.GaussianBlur(mask.astype('float32'),(0,0),12)*255,0,255)),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB); a,b=st.columns(2); a.image(heat,caption='Concentración de máscara, no riesgo'); b.image(sk.astype('uint8')*255,caption='Esqueleto')
st.warning('Sombras, manchas y juntas pueden confundirse con fisuras. Verifique visualmente. La orientación no determina la causa ni la seguridad estructural.')
st.subheader('Evaluación técnica preliminar')
recommendations={
'Probeta cilíndrica':'Registrar el patrón visible después del ensayo y contrastar con la inspección del laboratorio.',
'Columna':'Revisar continuidad de la fisura, desprendimientos y deformaciones; solicitar evaluación profesional si afecta el elemento resistente.',
'Viga':'Registrar posición respecto a apoyos y centro de luz; verificar posibles deformaciones y solicitar evaluación estructural.',
'Muro':'Revisar juntas, humedad y movimientos diferenciales; identificar si el muro es portante.',
'Losa':'Revisar distribución de fisuras, humedad, deformaciones y condiciones de apoyo.',
'Pavimento':'Registrar ubicación, patrón, juntas y posibles escalonamientos.',
'Otro':'Identificar material, función y condiciones de exposición antes de interpretar el daño.'}
recommendation=recommendations[element]
st.write(recommendation)
confirmed=st.checkbox('Verifiqué visualmente que la región seleccionada corresponde a una fisura individual',key='confirm'+key+detection_mode+str(confidence if detection_mode.startswith('SegFormer') else '')+str(selected)+str(threshold)+str(area)+str(min_length)+str(thinness))
notes=st.text_area('Observaciones de campo'); lines=[f'Proyecto: {project} | Elemento: {element} | Ubicación: {site} | ID: {ident}',f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',*[f'{n}: {v}' for n,v in metrics], 'IA: '+(', '.join(f'{n}: {v:.2%}' for n,v in rows) or 'No ejecutada'),f'Recomendación: {recommendation}',f'Verificación visual: {confirmed}',f'Modo de detección: {detection_mode}', 'Calidad fotográfica: '+('; '.join(quality) or 'Sin alertas básicas'),notes,'Resultados experimentales. No constituyen diagnóstico estructural.']
st.download_button('Descargar informe PDF',report(lines,rgb,overlay),'inspeccion.pdf','application/pdf')
if st.button('Guardar inspección'):
    if not confirmed or selected=='Todas' or not mask.any(): st.error('Confirme una región individual antes de guardar.')
    elif not all(x.strip() for x in [project,site,ident]): st.error('Complete proyecto, ubicación e ID.')
    else:
        import uuid
        rec=str(uuid.uuid4()); st.session_state.history.append(dict(Registro=rec,Proyecto=project,Elemento=element,Ubicación=site,ID=ident,Fecha=datetime.now().isoformat(),Detección='Presente' if mask.any() else 'No detectada',Orientación=orient,Patrón=pattern,Observaciones=notes)); photo=im.copy(); photo.thumbnail((800,800)); st.session_state.photos[rec]=np.array(photo); st.success('Guardado en sesión. Exporte el CSV en Monitoreo.')
