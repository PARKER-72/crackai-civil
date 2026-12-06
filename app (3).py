import io, hashlib, math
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
st.set_page_config(page_title='FissurAI',page_icon='🔎',layout='wide')
@st.cache_resource
def load():
    p=ConvNextImageProcessor(size={'shortest_edge':224},image_mean=[.485,.456,.406],image_std=[.229,.224,.225])
    return p,AutoModelForImageClassification.from_pretrained(MODEL).eval()

def measure_region(mask):
    from heapq import heappush, heappop
    sk=skeletonize(mask.astype(bool))
    nodes=set(map(tuple,np.argwhere(sk)))
    path=[]; length=0.
    def sweep(start):
        distances={start:0.}; prev={}; queue=[(0.,start)]
        while queue:
            d,u=heappop(queue)
            if d!=distances[u]: continue
            y,x=u
            for dy,dx in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
                v=(y+dy,x+dx)
                if v not in nodes: continue
                if dy and dx and ((y+dy,x) in nodes or (y,x+dx) in nodes): continue
                nd=d+(2**.5 if dy and dx else 1.)
                if nd<distances.get(v,float('inf')):
                    distances[v]=nd; prev[v]=u; heappush(queue,(nd,v))
        end=max(distances,key=distances.get)
        return end,distances,prev
    remaining=nodes.copy()
    while remaining:
        start=min(remaining); end,seen,_=sweep(start); remaining.difference_update(seen)
        last,ds,prev=sweep(end)
        if not path or ds[last]>length:
            length=ds[last]; path=[last]
            while path[-1]!=end: path.append(prev[path[-1]])
    trace=np.zeros_like(sk)
    for y,x in path: trace[y,x]=True
    angle=None; pattern='No estimable'; widths=[]
    if len(path)>=3:
        pts=np.array(path,float); vals,vecs=np.linalg.eigh(np.cov(pts[:,::-1].T))
        angle=abs(np.degrees(np.arctan2(vecs[1,-1],vecs[0,-1])))%180; angle=min(angle,180-angle)
        pattern='Horizontal' if angle<22.5 else 'Vertical' if angle>67.5 else 'Diagonal'
        # Sample cross sections normal to the locally smoothed main path.
        for j in range(3,len(path)-3,max(1,len(path)//500)):
            tangent=pts[j+3]-pts[j-3]; norm=np.linalg.norm(tangent)
            if norm==0: continue
            normal=np.array([-tangent[1],tangent[0]])/norm; total=0.; valid=True
            for sign in (-1,1):
                for step in np.arange(.5, max(mask.shape)+1,.5):
                    yy,xx=np.rint(pts[j]+sign*step*normal).astype(int)
                    if not (0<=yy<mask.shape[0] and 0<=xx<mask.shape[1]): valid=False; break
                    if not mask[yy,xx]: total+=step-.25; break
            if valid: widths.append(total)
    neighbors=cv2.filter2D(sk.astype('uint8'),-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-sk.astype('uint8')
    branches=cv2.connectedComponents((sk&(neighbors>=3)).astype('uint8'))[0]-1
    return length,np.array(widths),pattern,angle,branches,trace


def geometry(rgb, threshold, min_area):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    mask=(response>=threshold).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=np.zeros_like(mask)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=min_area: keep[labels==i]=1
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(keep,8)
    if n2>1:
        chosen=1+int(np.argmax(stats2[1:,cv2.CC_STAT_AREA])); keep=(lab2==chosen).astype('uint8')
    sk=skeletonize(keep.astype(bool))
    length,widths,orientation,angle,branches,trace=measure_region(keep)
    overlay=rgb.copy(); overlay[trace]=(0.2*rgb[trace]+0.8*np.array([0,210,255])).astype('uint8')
    if branches and length>0: orientation += ' / ramificación candidata'
    density=cv2.GaussianBlur(keep.astype('float32'),(0,0),12)
    heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(density*255,0,255)),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return sk,heat,branches,overlay, length, widths, orientation, 100*keep.mean()

def pdf_report(lines, images):
    buf=io.BytesIO(); styles=getSampleStyleSheet(); story=[PDFImage(str(LOGO),width=55,height=75),Paragraph('Universidad Peruana Los Andes | Proyecto académico',styles['Heading3']),Paragraph('FissurAI | Ficha técnica de inspección experimental',styles['Title'])]
    for line in lines: story.extend([Paragraph(escape(str(line)),styles['BodyText']),Spacer(1,7)])
    for name,arr in images:
        b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); b.seek(0)
        h,w=arr.shape[:2]; factor=min(430/w,190/h)
        story.extend([Paragraph(name,styles['Heading3']),PDFImage(b,width=w*factor,height=h*factor)])
    story.extend([Spacer(1,20),Paragraph('Observaciones del responsable: ______________________________',styles['BodyText']),Spacer(1,20),Paragraph('Firma del responsable: ______________________________',styles['BodyText'])])
    SimpleDocTemplate(buf).build(story); return buf.getvalue()

st.markdown("""<style>[data-testid="stMetric"]{background:#172B43;border:1px solid #294966;border-radius:14px;padding:16px;color:#ffffff!important;} [data-testid="stMetric"] [data-testid="stMetricLabel"], [data-testid="stMetric"] [data-testid="stMetricLabel"] *{color:#c7def3!important;} [data-testid="stMetric"] [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] *{color:#ffffff!important;} .stButton button{border-radius:10px;} </style>""",unsafe_allow_html=True)
a0,b0=st.columns([1,5]); a0.image(str(LOGO),width=100)
b0.title('FissurAI'); b0.markdown('**Universidad Peruana Los Andes · Ingeniería Civil · Filial Chanchamayo**')
st.sidebar.image(str(LOGO),width=95)
page=st.sidebar.radio('Navegación',['Inspección','Monitoreo','Metodología','Manual de usuario'])
st.caption('Inspección inteligente de concreto | Chanchamayo 2026 | Prototipo académico')
st.warning('Uso experimental. No determina seguridad estructural. Etiquetas, licencia y preprocesamiento del modelo pendientes de verificación. La máscara es procesamiento clásico, no segmentación neuronal.')
element=st.sidebar.selectbox('Elemento',['Columna','Viga','Losa','Muro','Pavimento','Otro']); site=st.sidebar.text_input('Ubicación (sin datos personales)')
if 'history' not in st.session_state: st.session_state.history=[]
if page=='Manual de usuario':
    st.header('Manual de usuario')
    st.markdown("""1. Selecciona el elemento y registra un identificador.
2. Carga una fotografía frontal, nítida, con una regla en el plano del concreto. Recorta la zona de interés antes de cargarla.
3. Ejecuta la IA y ajusta el umbral hasta que el trazo celeste coincida visualmente con la fisura.
4. Introduce las coordenadas de dos marcas usando la cuadrícula y su separación real en centímetros. La distancia digital se calcula automáticamente.
5. Confirma la escala y revisa los resultados experimentales.
6. Descarga la ficha PDF y exporta el historial CSV antes de cerrar la sesión.

No utilices el resultado como diagnóstico ni como certificación de seguridad. Si el trazo no coincide, no uses la medición.""")
    st.stop()
if page=='Metodología':
    st.header('Fundamento técnico'); st.write('Clasificación neuronal independiente de la máscara por contraste (black-hat). Esqueletización y trayectoria principal aproximada por dos recorridos geodésicos; abertura mediana aparente mediante secciones normales al trazo. Escala = distancia real / distancia en píxeles. No se ha validado la exactitud ni la correspondencia de etiquetas.'); st.markdown(f'[Modelo utilizado](https://huggingface.co/{MODEL})'); st.stop()
if page=='Monitoreo':
    st.header('Seguimiento de inspecciones'); st.caption('Historial temporal o CSV importado. Compare únicamente el mismo elemento y fisura, con escala y condiciones equivalentes.')
    old=st.file_uploader('Importar historial CSV',type=['csv']); df=pd.DataFrame(st.session_state.history)
    if old:
        try: df=pd.concat([pd.read_csv(old),df],ignore_index=True).drop_duplicates()
        except Exception as e: st.error(str(e))
    if not df.empty:
        st.dataframe(df); st.download_button('Exportar historial CSV',df.to_csv(index=False).encode('utf-8-sig'),'historial.csv','text/csv')
        if {'ID','Fecha','Ancho_mm','Longitud_mm'}.issubset(df.columns):
            df['Grupo']=df['ID'].astype(str)+' | '+df.get('Elemento',pd.Series('',index=df.index)).astype(str)+' | '+df.get('Ubicación',pd.Series('',index=df.index)).astype(str)
            ident=st.selectbox('Fisura y ubicación',df.Grupo.unique()); sub=df[df.Grupo==ident].copy(); sub['Fecha']=pd.to_datetime(sub.Fecha,errors='coerce'); sub=sub.dropna(subset=['Fecha']).sort_values('Fecha')
            for col,title in [('Longitud_mm','Longitud (cm)'),('Ancho_mm','Abertura (cm)')]:
                values=pd.to_numeric(sub[col],errors='coerce').div(10); chart=pd.DataFrame({'Fecha':sub.Fecha,title:values}).dropna()
                st.subheader(title)
                if chart.empty: st.info('Sin mediciones calibradas.'); continue
                st.metric('Última medición',f'{chart[title].iloc[-1]:.3f} cm')
                st.line_chart(chart,x='Fecha',y=title,point=True)
                if len(chart)>1 and chart[title].iloc[0]>0: st.write(f'Variación respecto al primer registro: {(chart[title].iloc[-1]/chart[title].iloc[0]-1)*100:.2f} %')
                else: st.caption('Registro inicial; se requiere otra inspección comparable para estimar cambios.')
    else: st.info('Guarda una inspección para comenzar.')
    st.stop()
ident=st.sidebar.text_input('Identificador de fisura', 'F-001')
mode=st.radio('Origen',['Archivo','Cámara'],horizontal=True); f=st.file_uploader('Fotografía de concreto',type=['jpg','jpeg','png']) if mode=='Archivo' else st.camera_input('Fotografía')
if 'history' not in st.session_state: st.session_state.history=[]
if f:
    raw=f.getvalue(); key=hashlib.sha256(raw).hexdigest(); im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB'); im.thumbnail((1200,1200)); rgb=np.array(im)
    st.caption(f'Imagen de trabajo: {im.width} × {im.height} px. Recorta la imagen alrededor de una sola fisura y conserva la referencia métrica. Se analiza la región conectada de mayor área; verifica el trazo.')
    a,b=st.columns(2); a.image(rgb,caption='Original',use_container_width=True)
    if st.button('Analizar con IA',type='primary'):
        try:
            with st.spinner('Ejecutando red neuronal...'):
                p,m=load()
                with torch.inference_mode(): probs=m(**p(images=im,return_tensors='pt')).logits.softmax(-1)[0]
                st.session_state.pred=(key,[(str(m.config.id2label.get(i,i)),float(v)) for i,v in enumerate(probs)])
        except Exception as e: st.error(str(e))
    pred=st.session_state.get('pred'); rows=pred[1] if pred and pred[0]==key else []
    for label,v in sorted(rows,key=lambda x:-x[1]):
        st.write(f'Categoría {label.replace("LABEL_","")} · Confianza del modelo: {v:.2%}'); st.progress(v)
    st.subheader('Caracterización experimental por contraste')
    threshold=st.slider('Umbral de contraste',5,80,20); area=st.slider('Área mínima de región (px²)',5,300,30)
    sk,heat,branches,overlay,length,widths,orient,coverage=geometry(rgb,threshold,area); b.image(overlay,caption='Trayectoria principal candidata en celeste (no confirmada)',use_container_width=True)
    width=float(np.median(widths)) if len(widths) else None
    calibrated=st.selectbox('Modo de medición',['Sin escala (px)','Regla o referencia métrica','Dimensión conocida del elemento'])!='Sin escala (px)'
    scale=None
    if calibrated:
        cm=st.number_input('Distancia real entre dos marcas (cm)',min_value=.01,value=None,key='cm_'+key)
        st.caption('Usa las coordenadas de dos marcas visibles en la imagen de trabajo. El origen (0,0) está arriba a la izquierda.')
        # Display a coordinate grid to facilitate selecting reference points without additional dependencies.
        grid=rgb.copy(); step=max(10,round(max(im.size)/10))
        for x in range(0,im.width,step):
            cv2.line(grid,(x,0),(x,im.height-1),(0,180,255),1); cv2.putText(grid,str(x),(x,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,80,0),1)
        for y in range(step,im.height,step):
            cv2.line(grid,(0,y),(im.width-1,y),(0,180,255),1); cv2.putText(grid,str(y),(2,y),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,80,0),1)
        st.image(grid,caption='Cuadrícula de referencia (coordenadas en px)',use_container_width=True)
        cols=st.columns(4)
        x1=cols[0].number_input('X1',0,im.width-1,value=None,key='x1_'+key)
        y1=cols[1].number_input('Y1',0,im.height-1,value=None,key='y1_'+key)
        x2=cols[2].number_input('X2',0,im.width-1,value=None,key='x2_'+key)
        y2=cols[3].number_input('Y2',0,im.height-1,value=None,key='y2_'+key)
        px=math.hypot(x2-x1,y2-y1) if all(v is not None for v in (x1,y1,x2,y2)) else 0
        if px: st.caption(f'Distancia calculada: {px:.2f} px')
        confirmed=st.checkbox('Confirmo la referencia y la coincidencia del trazo celeste',key='confirm_'+key)
        scale=cm/px if confirmed and cm and px else None
    unit='cm' if scale else 'px'; k=scale or 1
    c,d,e=st.columns(3); c.metric('Longitud principal candidata',f'{length*k:.2f} {unit}' if length>0 else 'No estimable'); d.metric('Abertura mediana aparente',f'{width*k:.3f} {unit}' if width is not None else 'No estimable'); e.markdown('**Patrón geométrico candidato**'); e.write(orient)
    if len(widths):
        c1,c2,c3=st.columns(3)
        for col,label,value in zip((c1,c2,c3),('Abertura mínima','Abertura promedio','Abertura máxima'),(widths.min(),widths.mean(),widths.max())): col.metric(label,f'{value*k:.3f} {unit}')
    if not scale: st.info('Medición digital en píxeles. Para obtener centímetros, confirma una referencia física conocida.')
    st.caption(f'Cobertura de máscara: {coverage:.2f} %. La trayectoria es aproximada y puede seguir sombras o juntas; la abertura depende de la resolución y del umbral. Sin escala confirmada no se obtienen centímetros.')
    with st.expander('Mapa de concentración y esqueleto',expanded=True):
        x,y=st.columns(2); x.image(heat,caption='Concentración local de máscara (no riesgo)'); y.image(sk.astype('uint8')*255,caption='Esqueleto digital'); st.write(f'Grupos de intersecciones candidatos: {branches}')
    st.subheader('Asistente técnico · reglas de inspección')
    advice={'Diagonal':'Verificar cargas, deformaciones y posibles mecanismos de corte, entre otros.','Vertical':'Revisar retracción, flexión o restricciones según el elemento.','Horizontal':'Revisar juntas, deformaciones y condiciones de apoyo.'}.get(orient.split(' /')[0],'Revisar visualmente el patrón y descartar manchas o juntas.')
    st.info(advice+' Confirmar con inspección profesional; la orientación no identifica la causa por sí sola.')
    lines=[f'Fecha: {datetime.now():%Y-%m-%d %H:%M}',f'Elemento: {element} | Ubicación: {site}',f'Modelo: {MODEL}', 'IA: '+(', '.join(f'{l}: {v:.2%}' for l,v in rows) or 'No ejecutada'),f'Longitud candidata: {length*k:.1f} {unit}',f'Ancho mediano aparente: {width*k:.3f} {unit}' if width is not None else 'Ancho no estimable',f'Orientación: {orient}; cobertura: {coverage:.2f} %',f'Umbral: {threshold}; área mínima: {area}; escala: {scale if scale else "sin calibrar"}', f'ID: {ident}; intersecciones candidatas: {branches}',advice,'Resultados experimentales. No equivalen a diagnóstico estructural. Etiquetas y configuración del modelo no verificadas. Confirmar mediante inspección profesional.']
    st.download_button('Descargar ficha PDF',pdf_report(lines,[('Original',rgb),('Máscara experimental',overlay),('Mapa de concentración',heat)]),'inspeccion.pdf','application/pdf')
    if st.button('Guardar en historial de sesión', disabled=not bool(length>0 and ident.strip() and site.strip())):
        st.session_state.history.append({'ID':ident,'Fecha':datetime.now().isoformat(timespec='seconds'),'Ancho_mm':width*scale*10 if scale and width is not None else None,'Longitud_mm':length*scale*10 if scale else None,'Elemento':element,'Ubicación':site,'Longitud':f'{length*k:.1f} {unit}','Orientación':orient,'Longitud_px':length,'Abertura_px':width,'IA':lines[3]})
        st.success('Inspección guardada correctamente. Abre Monitoreo sin recargar la página.')
    if not site.strip(): st.info('Introduce la ubicación para guardar.')
    if not scale: st.caption('Puedes guardar el registro digital; no se incluirá en gráficos métricos hasta disponer de una inspección calibrada.')
if st.session_state.history: st.subheader('Historial temporal'); st.dataframe(st.session_state.history); st.caption('Se pierde al finalizar la sesión.')
st.markdown(f'[Fuente del modelo](https://huggingface.co/{MODEL})')
