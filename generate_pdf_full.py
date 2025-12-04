from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
import os, textwrap

OUT = "Informe_Final_Proyecto_RUL_Completo.pdf"
styles = getSampleStyleSheet()
title_style = styles['Title']
h1 = styles['Heading1']
h2 = styles['Heading2']
norm = styles['BodyText']
mono = ParagraphStyle('mono', fontName='Courier', fontSize=8)

story = []


story.append(Paragraph("Diseño de Algoritmos de Aprendizaje Profundo: Predicción de RUL y Detección de Anomalías", title_style))
story.append(Spacer(1,12))
story.append(Paragraph("<b>Autor:</b> Oscar Julian Poveda Atara", norm))
story.append(Paragraph("<b>Curso:</b> Ingeniería de Software", norm))
story.append(Paragraph("<b>Profesor:</b> JOSE FABIAN DIAZ SILVA", norm))
story.append(Paragraph("<b>Fecha:</b> 2025", norm))
story.append(PageBreak())

story.append(Paragraph("Resumen", h1))
story.append(Paragraph(
    "Este informe documenta un proyecto de aprendizaje profundo para mantenimiento predictivo: "
    "predicción del Remaining Useful Life (RUL) y detección de anomalías usando el dataset C-MAPSS. "
    "Se incluyen revisión bibliográfica, diseño del algoritmo, implementación en Python (TensorFlow), "
    "resultados y consideraciones éticas.", norm))
story.append(Spacer(1,12))

story.append(Paragraph("1. Identificación del problema", h2))
story.append(Paragraph(
    "El problema abordado es la predicción temprana de fallos en motores turbofan mediante señales de sensores. "
    "La aplicación industrial permite reducir tiempos de parada y costos. Se justifica por la alta demanda de "
    "mantenimiento predictivo en la industria aeroespacial e industrial.", norm))
story.append(Spacer(1,12))


story.append(Paragraph("2. Revisión bibliográfica", h2))
bibs = [
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation.",
    "Vaswani, A., et al. (2017). Attention is all you need. NIPS.",
    "Saxena, S., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA.",
    "Ismail Fawaz et al. (2019). Deep learning for time series classification: a review."
]
for b in bibs:
    story.append(Paragraph(b, norm))
story.append(Spacer(1,12))
story.append(Paragraph(
    "Resumen crítico: las LSTM son robustas para series con dependencia temporal; Transformers y TCN/Conv1D "
    "mejoran captura de dependencias largas y patrones locales. El preprocesamiento y validación temporal "
    "son fundamentales para evitar fugas de información y sobreajuste.", norm))
story.append(PageBreak())

story.append(Paragraph("3. Diseño del algoritmo", h2))
design = """
Arquitectura principal: LSTM (2 capas: 64, 32 unidades) + capa densa para regresión RUL.
Alternativa avanzada: CNN1D + Transformer encoder con doble salida (RUL, anom_prob).
Entradas: ventanas de secuencia (seq_len configurable, ej. 30-200), features: sensores y condiciones de operación.
Activaciones: tanh/GELU/ReLU internas, linear en salida de regresión y sigmoid para probabilidad de anomalía.
Optimización: AdamW/Adam, lr tunable (ej. 1e-4), early stopping, weight decay, scheduler ReduceLROnPlateau.
Justificación: LSTM captura dependencias temporales; CNN extrae patrones locales; Transformer modela dependencias globales y atención explicable.
"""
for p in textwrap.wrap(design, 300):
    story.append(Paragraph(p, norm))
story.append(Spacer(1,12))

story.append(Paragraph("4. Implementación", h2))
impl = (
    "El código está dividido en módulos: preprocess.py (lectura y normalización), anomalies.py (IsolationForest), "
    "model.py (creación de secuencias y definición del LSTM), train.py (entrenamiento y guardado), evaluate.py (evaluación). "
    "El proyecto fue probado con Python 3.8.10 y TensorFlow 2.10 (o la versión que se instale)."
)
story.append(Paragraph(impl, norm))
story.append(Spacer(1,12))


imgs = []
if os.path.exists("outputs/loss_curve.png"):
    imgs.append(("outputs/loss_curve.png","Curva de pérdida"))
if os.path.exists("outputs/anomalies.png"):
    imgs.append(("outputs/anomalies.png","Detección de anomalías"))

for img_path, caption in imgs:
    story.append(Paragraph(caption, norm))
    try:
        story.append(Image(img_path, width=16*cm, height=9*cm))
    except Exception as e:
        story.append(Paragraph(f"(No se pudo insertar la imagen: {e})", norm))
    story.append(Spacer(1,12))


story.append(Paragraph("5. Pruebas y métricas", h2))
metrics_txt = "Revisa outputs/metrics.txt para valores concretos. Métricas recomendadas: MAE, RMSE (RUL); Precision, Recall, F1, AUC (anomalías)."
story.append(Paragraph(metrics_txt, norm))
story.append(Spacer(1,12))

story.append(Paragraph("6. Evaluación ética y equidad", h2))
eth = ("Se recomienda ajustar umbrales en conjunto con equipo de planta; priorizar minimizar falsos negativos en escenarios críticos; "
       "documentar las condiciones de operación y asegurar representatividad en los datos.")
story.append(Paragraph(eth, norm))
story.append(PageBreak())


story.append(Paragraph("7. Limitaciones y trabajo futuro", h2))
future = ("Limitaciones: requerimiento de datos etiquetados; posible falta de generalización entre máquinas; coste computacional. "
          "Mejoras: pretraining auto-supervisado, modelos probabilísticos, compresión para edge.")
story.append(Paragraph(future, norm))
story.append(Spacer(1,12))


story.append(Paragraph("Anexos", h2))
story.append(Paragraph("Fragmento: create_sequences (model.py)", norm))
code1 = """
def create_sequences(df, seq_len=30):
    sensors = [c for c in df.columns if 'sensor' in c]
    X, y = [], []
    for unit in df['unit'].unique():
        data = df[df['unit']==unit]
        seq = data[sensors].values
        rul = data['RUL'].values
        for i in range(len(seq)-seq_len):
            X.append(seq[i:i+seq_len])
            y.append(rul[i+seq_len])
    return np.array(X), np.array(y)
"""
story.append(Paragraph(code1, mono))
story.append(Spacer(1,12))


story.append(Paragraph("Instrucciones para el profesor (resumen)", h2))
instr = [
    "1) Crear y activar entorno: python -m venv venv && venv\\Scripts\\Activate.ps1",
    "2) pip install -r requirements.txt",
    "3) Colocar archivos C-MAPSS en carpeta data/",
    "4) Ejecutar: python train.py",
    "5) Ejecutar: python evaluate.py",
]
for s in instr:
    story.append(Paragraph(s, norm))


story.append(Spacer(1,12))
tbl = Table([["Ruta","Descripción"],["models/","Modelos guardados"],["outputs/","Gráficas y métricas"],["proyecto_RUL.pdf","Informe generado"]], colWidths=[9*cm,7*cm])
tbl.setStyle(TableStyle([('GRID',(0,0),(-1,-1),0.5,colors.grey),('BACKGROUND',(0,0),(-1,0),colors.lightgrey)]))
story.append(tbl)

doc = SimpleDocTemplate(OUT, pagesize=A4, rightMargin=2*cm,leftMargin=2*cm,topMargin=2*cm,bottomMargin=2*cm)
doc.build(story)
print("PDF generado:", OUT)
