import io, hashlib
import plotly.graph_objects as go
from pathlib import Path
import pandas as pd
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

LOGO=Path(__file__).with_name('logo_upla.png')
MODEL='sensei-ml/concrete_crack_images_classification'
st.set_page_config(page_title='FissurAI 4.1',page_icon=Image.open(LOGO),layout='wide')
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
    neighbors=cv2.filter2D(sk.astype('uint8'),-1,np.ones((3,3),np.uint8))-sk.astype('uint8')
    branches=int(cv2.connectedComponents((sk & (neighbors>=3)).astype('uint8'))[0]-1)
    density=cv2.GaussianBlur(keep.astype('float32'),(0,0),12)
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(density*255,0,255)),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return sk,heat,branches,overlay, length, float(np.median(2*dist[sk])) if sk.any() else None, orientation, 100*keep.mean()

def individual_regions(rgb, threshold, min_area):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    n,labels,stats,centers=cv2.connectedComponentsWithStats((response>=threshold).astype('uint8'),connectivity=8)
    ids=sorted([i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=min_area],key=lambda i:-stats[i,cv2.CC_STAT_AREA])[:100]
    return labels,stats,centers,ids

def measure_region(mask):
    sk=skeletonize(mask.astype(bool)); dist=cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    length=0.
    for dy,dx,w in [(0,1,1),(1,0,1),(1,1,2**.5),(1,-1,2**.5)]:
        a=sk[:sk.shape[0]-dy,max(0,-dx):sk.shape[1]-max(0,dx)]
        b=sk[dy:,max(0,dx):sk.shape[1]-max(0,-dx)]
        length+=w*np.count_nonzero(a&b)
    y,x=np.where(sk); angle=None; pattern='No estimable'; ratio=0
    if len(x)>2:
        vals,vecs=np.linalg.eigh(np.cov(np.column_stack([x,y]).T))
        if vals[-1]>0:
            ratio=vals[0]/vals[-1]; angle=abs(np.degrees(np.arctan2(vecs[1,-1],vecs[0,-1])))%180; angle=min(angle,180-angle)
            pattern='Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal'
    neighbors=cv2.filter2D(sk.astype('uint8'),-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-sk.astype('uint8')
    branches=cv2.connectedComponents((sk&(neighbors>=3)).astype('uint8'))[0]-1
    if branches>=3 and ratio>.25: pattern='Red compleja candidata'
    elif branches>=1: pattern='Ramificada candidata'
    elif ratio>.35: pattern='Irregular candidata'
    widths=2*dist[sk]
    return length, widths, pattern, angle, branches

def pdf_report(lines, images):
    buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[PDFImage(str(LOGO),width=65,height=75),Paragraph('Universidad Peruana Los Andes | Proyecto académico',styles['Heading3']),Paragraph('FissurAI | Ficha experimental',styles['Title'])]
    for line in lines: story.extend([Paragraph(escape(str(line)),styles['BodyText']),Spacer(1,7)])
    for name,arr in images:
        b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); b.seek(0)
        h,w=arr.shape[:2]; factor=min(430/w,190/h)
        story.extend([Paragraph(name,styles['Heading3']),PDFImage(b,width=w*factor,height=h*factor)])
    SimpleDocTemplate(buf).build(story); return buf.getvalue()

st.markdown("""<style>[data-testid="stMetric"]{background:#172B43;border:1px solid #294966;border-radius:14px;padding:16px;color:#ffffff!important;} [data-testid="stMetric"] [data-testid="stMetricLabel"], [data-testid="stMetric"] [data-testid="stMetricLabel"] *{color:#c7def3!important;} [data-testid="stMetric"] [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] *{color:#ffffff!important;} .stButton button{border-radius:10px;} </style>""",unsafe_allow_html=True)
a0,b0=st.columns([1,5]); a0.image(str(LOGO),width=100)
b0.title('FissurAI 4.1'); b0.markdown('**Universidad Peruana Los Andes · Ingeniería Civil · Filial Chanchamayo**')
st.sidebar.image(str(LOGO),width=95)
page=st.sidebar.radio('Navegación',['Inspección','Monitoreo','Metodología'])
st.caption('Sistema inteligente de análisis de fisuras en concreto · Detecta, clasifica, cuantifica y monitorea | Chanchamayo 2026 | Prototipo académico')
st.warning('Uso experimental. No determina seguridad estructural. Etiquetas, licencia y preprocesamiento del modelo pendientes de verificación. La máscara es procesamiento clásico, no segmentación neuronal.')
element=st.sidebar.selectbox('Elemento',['Columna','Viga','Losa','Muro','Pavimento','Otro']); site=st.sidebar.text_input('Ubicación (sin datos personales)')
if 'history' not in st.session_state: st.session_state.history=[]
if page=='Metodología':
    st.header('Fundamento técnico'); st.write('Clasificación neuronal independiente de la máscara por contraste (black-hat). Esqueletización y suma de enlaces vecinos; ancho aparente mediano mediante transformada de distancia. Escala = distancia real / distancia en píxeles. No se ha validado la exactitud ni la correspondencia de etiquetas.'); st.markdown(f'[Modelo utilizado](https://huggingface.co/{MODEL})'); st.stop()
if page=='Monitoreo':
    st.header('Seguimiento de inspecciones'); st.caption('Historial temporal o CSV importado. Compare únicamente el mismo elemento y fisura, con escala y condiciones equivalentes.')
    old=st.file_uploader('Importar historial CSV',type=['csv']); df=pd.DataFrame(st.session_state.history)
    if old:
        try:
            imported=pd.read_csv(old)
            for old_col,new_col in [('Ancho_mm','Ancho_cm'),('Longitud_mm','Longitud_cm')]:
                if old_col in imported:
                    converted=pd.to_numeric(imported.pop(old_col),errors='coerce')/10
                    imported[new_col]=imported[new_col].fillna(converted) if new_col in imported else converted
            if 'Longitud' in imported and 'Longitud_cm' in imported:
                imported['Longitud']=[f'{v:.2f} cm' if pd.notna(v) else t for v,t in zip(imported.Longitud_cm,imported.Longitud)]
            df=pd.concat([imported,df],ignore_index=True).drop_duplicates()
        except Exception as e: st.error(str(e))
    if not df.empty:
        st.dataframe(df); st.download_button('Exportar historial CSV',df.to_csv(index=False).encode('utf-8-sig'),'historial.csv','text/csv')
        if {'ID','Fecha','Ancho_cm','Longitud_cm'}.issubset(df.columns):
            ident=st.selectbox('Identificador de fisura',df.ID.dropna().unique()); sub=df[df.ID==ident].copy(); sub['Fecha']=pd.to_datetime(sub.Fecha,errors='coerce'); sub=sub.dropna(subset=['Fecha']).sort_values('Fecha'); st.line_chart(sub.set_index('Fecha')[['Ancho_cm','Longitud_cm']].apply(pd.to_numeric,errors='coerce'))
    else: st.info('Guarda una inspección para comenzar.')
    st.stop()
ident=st.sidebar.text_input('Identificador de fisura', 'F-001')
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
    sk,heat,branches,overlay,length,width,orient,coverage=geometry(rgb,threshold,area); b.image(overlay,caption='Regiones candidatas en rojo (no confirmadas)',use_container_width=True)
    labels,stats,centers,ids=individual_regions(rgb,threshold,area)
    if not ids: st.warning('No se encontraron regiones con estos parámetros.'); st.stop()
    selected=st.selectbox('Región individual',range(len(ids)),format_func=lambda j:f'F-{j+1:03}')
    i=ids[selected]; x,y,w,h,_=stats[i]; local=(labels[y:y+h,x:x+w]==i)
    length,widths,orient,angle,branches=measure_region(local); width=float(np.median(widths)) if len(widths) else None
    highlight=rgb.copy(); highlight[labels==i]=(rgb[labels==i]*.3+np.array([255,30,30])*.7).astype('uint8'); st.image(highlight,caption='Región seleccionada')
    scale=None
    calibrated=st.selectbox('Modo de medición',['Sin escala (px)','Referencia métrica en el mismo plano'])!='Sin escala (px)'
    if calibrated:
        st.caption('Selecciona dos puntos sobre la referencia mediante clic o selección de puntos. Usa los campos de coordenadas para ajustar con precisión. La referencia debe estar en el mismo plano y sin perspectiva apreciable.')
        fig=go.Figure(go.Image(z=rgb)); step=max(1,int(max(im.size)/180)); xx,yy=np.meshgrid(np.arange(0,im.width,step),np.arange(0,im.height,step)); fig.add_trace(go.Scattergl(x=xx.ravel(),y=yy.ravel(),mode='markers',marker=dict(size=6,color='rgba(0,120,255,0.12)'),name='Puntos de referencia')); fig.update_layout(dragmode='select',height=500,margin=dict(l=0,r=0,t=0,b=0)); event=st.plotly_chart(fig,key='cal_'+key,on_select='rerun',selection_mode='points')
        pts=event.selection.points; defaults=[(0,0),(min(100,im.width-1),0)]
        if len(pts)==2: defaults=[(int(q['x']),int(q['y'])) for q in pts]
        cols=st.columns(4); coords=[]
        for j,(label,mx,val) in enumerate(zip(['X1','Y1','X2','Y2'],[im.width-1,im.height-1]*2,[*defaults[0],*defaults[1]])):
            coords.append(cols[j].number_input(label,0,mx,val,key=f'{key}_{j}_{val}'))
        px=float(np.hypot(coords[2]-coords[0],coords[3]-coords[1])); cm=st.number_input('Distancia real entre puntos (cm)',min_value=.01,value=10.)
        if px>0 and st.checkbox('Confirmo que los puntos corresponden a la referencia real'): scale=cm/px
        st.write(f'Distancia seleccionada: {px:.2f} px')
    unit='cm' if scale else 'px'; k=scale or 1
    c,d,e=st.columns(3); c.metric('Longitud de región',f'{length*k:.2f} {unit}'); d.metric('Abertura mediana aparente',f'{width*k:.3f} {unit}' if width is not None else 'No estimable'); e.metric('Patrón geométrico',orient)
    if len(widths): st.write(f'Abertura aparente: mínima {min(widths)*k:.3f} | promedio {np.mean(widths)*k:.3f} | máxima {max(widths)*k:.3f} {unit}. Inclinación: {round(angle,1) if angle is not None else "no estimable"}° respecto a la horizontal.')
    st.caption('La abertura se estima por distancia a los bordes de la máscara; no resuelve fisuras subpíxel. Una región puede contener varias fisuras o artefactos.')
    st.subheader('Validación con medición de campo')
    if scale and st.checkbox('Comparar con medición convencional'):
        ref_l=st.number_input('Longitud convencional (cm)',min_value=.001,value=10.); ref_w=st.number_input('Abertura convencional representativa (cm)',min_value=.001,value=.1)
        st.write(f'Error absoluto de longitud: {abs(length*scale-ref_l):.3f} cm; error relativo: {100*abs(length*scale-ref_l)/ref_l:.2f} %')
        if width is not None: st.write(f'Error absoluto de abertura mediana: {abs(width*scale-ref_w):.3f} cm; error relativo: {100*abs(width*scale-ref_w)/ref_w:.2f} %')
        st.caption('Comparación individual, no validación estadística del modelo.')
    st.caption(f'Cobertura de máscara: {coverage:.2f} %. La longitud suma ramas y puede sobreestimar; el ancho depende de la resolución y del umbral. Sombras, juntas y manchas pueden aparecer en rojo.')
    with st.expander('Mapa de concentración y esqueleto',expanded=True):
        x,y=st.columns(2); x.image(heat,caption='Concentración local de máscara (no riesgo)'); y.image(sk.astype('uint8')*255,caption='Esqueleto digital'); st.write(f'Grupos de intersecciones candidatos: {branches}')
    st.subheader('Asistente técnico · reglas de inspección')
    advice={'Diagonal':'Verificar cargas, deformaciones y posibles mecanismos de corte, entre otros.','Vertical':'Revisar retracción, flexión o restricciones según el elemento.','Horizontal':'Revisar juntas, deformaciones y condiciones de apoyo.'}.get(orient,'Revisar visualmente el patrón y descartar manchas o juntas.')
    st.info(advice+' Confirmar con inspección profesional; la orientación no identifica la causa por sí sola.')
    lines=[f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',f'Elemento: {element} | Ubicación: {site}',f'Modelo: {MODEL}', 'IA: '+(', '.join(f'{l}: {v:.2%}' for l,v in rows) or 'No ejecutada'),f'Longitud candidata: {length*k:.2f} {unit}',f'Ancho mediano aparente: {width*k:.3f} {unit}' if width is not None else 'Ancho no estimable',f'Orientación: {orient}; cobertura: {coverage:.2f} %',f'Umbral: {threshold}; área mínima: {area}; escala (cm/px): {scale if scale else "sin calibrar"}', f'ID: {ident}; región F-{selected+1:03}; intersecciones candidatas: {branches}',advice,'Resultados experimentales. No equivalen a diagnóstico estructural. Etiquetas y configuración del modelo no verificadas. Confirmar mediante inspección profesional.']
    st.download_button('Descargar ficha PDF',pdf_report(lines,[('Original',rgb),('Máscara experimental',overlay),('Mapa de concentración',heat),('Región individual',highlight)]),'inspeccion.pdf','application/pdf')
    if st.button('Guardar en historial de sesión'): st.session_state.history.append({'ID':ident,'Region':f'F-{selected+1:03}','Fecha':datetime.now().isoformat(timespec='seconds'),'Ancho_cm':width*scale if scale and width is not None else None,'Longitud_cm':length*scale if scale else None,'Elemento':element,'Ubicación':site,'Longitud':f'{length*k:.2f} {unit}','Orientación':orient,'IA':lines[3]})
if st.session_state.history: st.subheader('Historial temporal'); st.dataframe(st.session_state.history); st.caption('Exporta el historial para conservarlo fuera de la sesión.'); st.download_button('Exportar historial de inspecciones',pd.DataFrame(st.session_state.history).to_csv(index=False).encode('utf-8-sig'),'historial.csv','text/csv')
st.markdown(f'[Fuente del modelo](https://huggingface.co/{MODEL})')
