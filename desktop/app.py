import sys, os, sqlite3, io
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from PIL import Image, ImageOps
from PySide6.QtWidgets import QApplication,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QFileDialog,QComboBox,QSlider,QMessageBox,QTableWidget,QTableWidgetItem
from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtGui import QImage,QPixmap
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image as PDFImage
from reportlab.lib.styles import getSampleStyleSheet
from skimage.morphology import skeletonize
from xml.sax.saxutils import escape
DATA=Path(os.getenv('LOCALAPPDATA',str(Path.home())))/'FissurAI'; DATA.mkdir(parents=True,exist_ok=True)
MODEL='onebeans/segformer_crack_detection'; REV='07c359b7df0b909c58b080f21609d3a77135815e'
class Worker(QThread):
    result=Signal(object); error=Signal(str)
    def __init__(self,rgb,mode,t): super().__init__(); self.rgb=rgb; self.mode=mode; self.t=t
    def run(self):
        try:
            rgb=self.rgb; h,w=rgb.shape[:2]
            if self.mode==0:
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))); n,labels,stats,_=cv2.connectedComponentsWithStats((response>=max(5,int(self.t*50))).astype('uint8')); ids=[]
                for i in range(1,n):
                    x,y,a,b,area=stats[i]
                    if area<15 or max(a,b)<10: continue
                    length=int(skeletonize(labels[y:y+b,x:x+a]==i).sum())
                    if length>=10 and length*length/max(area,1)>=2.5: ids.append(i)
                mask=np.isin(labels,ids)
            else:
                import torch
                from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
                processor=SegformerImageProcessor.from_pretrained(MODEL,revision=REV); model=SegformerForSemanticSegmentation.from_pretrained(MODEL,revision=REV).eval()
                def predict(tile):
                    with torch.inference_mode():
                        z=model(**processor(images=Image.fromarray(tile),return_tensors='pt')).logits
                        return torch.nn.functional.interpolate(z,size=tile.shape[:2],mode='bilinear',align_corners=False).softmax(1)[0,1].cpu().numpy()
                full=predict(rgb); th,tw=max(1,int(h*.65)),max(1,int(w*.65)); acc=np.zeros((h,w),np.float32); weights=acc.copy(); win=np.maximum(np.outer(np.hanning(th) if th>2 else np.ones(th),np.hanning(tw) if tw>2 else np.ones(tw)),.15)
                for y in sorted({0,h-th}):
                    for x in sorted({0,w-tw}): acc[y:y+th,x:x+tw]+=predict(rgb[y:y+th,x:x+tw])*win; weights[y:y+th,x:x+tw]+=win
                mask=np.maximum(full,acc/np.maximum(weights,1e-6))>=self.t
            out=rgb.copy(); out[mask]=(rgb[mask]*.35+np.array([255,0,0])*.65).astype('uint8'); self.result.emit((out,bool(mask.any())))
        except Exception as e: self.error.emit(str(e))
class App(QWidget):
    def __init__(self):
        super().__init__(); self.setWindowTitle('FissurAI'); self.resize(1100,760); self.rgb=None; self.out=None; self.worker=None
        self.db=sqlite3.connect(DATA/'history.sqlite'); self.db.execute('create table if not exists inspections(date text, element text, mode text, result text)'); self.db.commit()
        layout=QVBoxLayout(self); title=QLabel('FissurAI'); title.setStyleSheet('font-size:36px;font-weight:bold;color:#1679a8'); layout.addWidget(title); layout.addWidget(QLabel('Ingeniería Civil · UPLA | Inspección visual experimental de concreto'))
        bar=QHBoxLayout(); layout.addLayout(bar); self.element=QComboBox(); self.element.addItems(['Losa','Viga','Columna','Muro','Probeta cilíndrica','Otro']); bar.addWidget(self.element); self.mode=QComboBox(); self.mode.addItems(['Detección estándar','Detección mediante IA (experimental)']); bar.addWidget(self.mode)
        self.slider=QSlider(Qt.Horizontal); self.slider.setRange(10,95); self.slider.setValue(30); bar.addWidget(self.slider); self.val=QLabel('Sensibilidad: 0.30'); bar.addWidget(self.val); self.slider.valueChanged.connect(lambda v:self.val.setText(f'Sensibilidad: {v/100:.2f}'))
        for name,fn in [('Cargar foto',self.open),('Detectar',self.detect),('Guardar inspección',self.save),('Exportar PDF',self.pdf)]:
            b=QPushButton(name); b.clicked.connect(fn); bar.addWidget(b)
        views=QHBoxLayout(); layout.addLayout(views,1); self.left=QLabel('Fotografía original'); self.right=QLabel('Resultado');
        for v in (self.left,self.right): v.setAlignment(Qt.AlignCenter); v.setMinimumSize(320,320); views.addWidget(v,1)
        self.status=QLabel('Cargue una fotografía. No certifica seguridad estructural.'); layout.addWidget(self.status); self.table=QTableWidget(0,4); self.table.setHorizontalHeaderLabels(['Fecha','Elemento','Modo','Resultado']); layout.addWidget(self.table); self.refresh()
    def showimg(self,label,arr):
        arr=np.ascontiguousarray(arr); h,w=arr.shape[:2]; q=QImage(arr.data,w,h,arr.strides[0],QImage.Format_RGB888).copy(); label.setPixmap(QPixmap.fromImage(q).scaled(480,400,Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def open(self):
        if self.worker and self.worker.isRunning(): return
        p,_=QFileDialog.getOpenFileName(self,'Fotografía','','Imágenes (*.png *.jpg *.jpeg *.webp)')
        if p:
            try:
                im=ImageOps.exif_transpose(Image.open(p)).convert('RGB'); im.thumbnail((1800,1800)); self.rgb=np.array(im); self.out=None; self.right.clear(); self.showimg(self.left,self.rgb); self.status.setText('Imagen cargada')
            except Exception as e: QMessageBox.warning(self,'Error',str(e))
    def detect(self):
        if self.rgb is None or (self.worker and self.worker.isRunning()): return
        self.out=None; self.right.clear(); self.status.setText('Procesando… La primera ejecución de IA requiere internet.'); self.usedmode=self.mode.currentText(); self.usedelement=self.element.currentText(); self.worker=Worker(self.rgb,self.mode.currentIndex(),self.slider.value()/100); self.worker.result.connect(self.finish); self.worker.error.connect(lambda e:self.status.setText('Error: '+e)); self.worker.start()
    def finish(self,r): self.out,found=r; self.result='Candidatos detectados' if found else 'Sin candidatos detectados'; self.showimg(self.right,self.out); self.status.setText(self.result+' — requiere revisión visual.')
    def refresh(self):
        rows=self.db.execute('select * from inspections order by date desc').fetchall(); self.table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,v in enumerate(row): self.table.setItem(i,j,QTableWidgetItem(v))
    def save(self):
        if self.out is None: return
        self.db.execute('insert into inspections values(?,?,?,?)',(datetime.now().isoformat(timespec='seconds'),self.usedelement,self.usedmode,self.result)); self.db.commit(); self.refresh()
    def pdf(self):
        if self.out is None: return
        p,_=QFileDialog.getSaveFileName(self,'Exportar PDF','FissurAI.pdf','PDF (*.pdf)')
        if not p: return
        styles=getSampleStyleSheet(); story=[Paragraph('FissurAI — Inspección experimental',styles['Title']),Paragraph(escape(f'{self.usedelement} | {self.usedmode} | {self.result}'),styles['BodyText']),Paragraph('Requiere revisión visual. No certifica seguridad estructural.',styles['BodyText'])]
        for name,arr in [('Original',self.rgb),('Resultado',self.out)]:
            b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); b.seek(0); h,w=arr.shape[:2]; k=min(420/w,240/h); story.extend([Spacer(1,12),Paragraph(name,styles['Heading2']),PDFImage(b,width=w*k,height=h*k)])
        SimpleDocTemplate(p).build(story)
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning(): event.ignore(); self.status.setText('Espere a que termine el procesamiento.')
        else: self.db.close(); event.accept()
if __name__=='__main__':
    app=QApplication(sys.argv); window=App(); window.show(); sys.exit(app.exec())
