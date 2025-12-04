INSTRUCCIONES PARA EJECUTAR EL PROYECTO 

1) Requisitos:
   - Python 3.8.10
   - pip

2) Crear entorno virtual:
   - Abrir PowerShell o CMD y ubicarse en la carpeta del proyecto:
     cd C:\Users\oscar\Downloads\proyecto_rul

   - Crear y activar el entorno (PowerShell):
     python -m venv venv
     venv\Scripts\Activate.ps1

     (o en CMD:)
     venv\Scripts\activate.bat

3) Instalar dependencias:
   pip install -r requirements.txt

   Nota: si falta alguna librería (ej. tensorflow, reportlab), ejecutar:
   python -m pip install tensorflow==2.10
   python -m pip install reportlab==3.6.12

4) Preparar los datos:
   - Colocar los archivos del dataset C-MAPSS (train_FD001.txt, test_FD001.txt, RUL_FD001.txt)
     en la carpeta: C:\Users\oscar\Downloads\proyecto_rul\data\

5) Ejecutar el entrenamiento:
   python train.py

   Esto hará:
   - Preprocesamiento de datos
   - Detección de anomalías (anomalies.py)
   - Creación de secuencias y entrenamiento del modelo LSTM
   - Guardado del modelo en models/ y gráficas en outputs/

6) Evaluar el modelo:
   python evaluate.py

   Resultados esperados:
   - models/lstm_rul.h5          -> modelo guardado
   - outputs/loss_curve.png      -> curva de pérdida
   - outputs/anomalies.png       -> detección de anomalías (si se generó)
   - outputs/metrics.txt         -> métricas (MAE, RMSE, etc.)

7) Ejecutar todo el flujo (opcional):
   python run_all.py

8) Solución de problemas (quick-fix):
   - Si aparece error de módulo no encontrado:
     pip install -r requirements.txt
   - Si reportlab da error con Python 3.8:
     pip install reportlab==3.6.12
   - Si TensorFlow da errores de CUDA en máquina sin GPU, ignorar la advertencia (el script correrá en CPU).
   - Si faltan datos: confirmar que los archivos .txt estén en la carpeta data/ y que no tengan encabezado.

9) Contacto:
   - Autor: Oscar Poveda
   - Email: (juliansena0809@gmail.com)
