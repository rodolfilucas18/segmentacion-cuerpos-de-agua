# 🛰️ Segmentación de cuerpos de agua con U-Net

Modelo de *deep learning* que **reconoce y delimita cuerpos de agua** (lagos, embalses, ríos) en imágenes satelitales, más una **app web** donde subís una imagen y te marca el agua en azul y te dice qué porcentaje de la imagen es agua.

### 👉 [**Probá la app online acá**](https://huggingface.co/spaces/rodolfilucas18/detector-cuerpos-de-agua) (no hace falta instalar nada)

Proyecto final del curso Geodojo. Construido con **TensorFlow/Keras** (red U-Net), **scikit-learn** (Random Forest como comparación) y **Gradio** (interfaz web).

<p align="center">
  <img src="capturas/embalse.png" alt="Embalse detectado correctamente por la app" width="85%">
</p>

---

## ✨ Qué hace

- Entrena y compara varias versiones de una **U-Net** para segmentación binaria (agua / no agua), píxel por píxel.
- Compara la U-Net contra un **Random Forest** clásico que clasifica cada píxel solo por su color (RGB + HSV).
- Busca el **umbral de decisión óptimo** en validación (en vez de usar 0.5 por defecto).
- Incluye una **app web local** (`app.py`) para probar el modelo con tus propias imágenes:
  - **Modo imagen completa**: achica la imagen a 128×128 y predice de una.
  - **Modo por mosaicos**: corta imágenes grandes en partes, predice cada una y las vuelve a unir (no se pierden ríos finos).
  - **Modo automático**: elige solo según el tamaño de la imagen.
  - Tamaño de mosaico y **umbral** ajustables con un deslizador.
  - Muestra la máscara, el mapa de probabilidad y el **% de agua** de la imagen.

## 🗂️ Dataset

[Satellite Images of Water Bodies](https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies) (Kaggle): **2841 imágenes** RGB de **Sentinel-2** con su máscara de agua.

- División: 70% entrenamiento (1988), 20% validación (568), 10% test (285).
- Todas las imágenes se redimensionan a **128×128** píxeles.
- Hay desbalance de clases: **≈33% de los píxeles son agua** y ≈67% tierra.

El notebook descarga el dataset automáticamente la primera vez (no está incluido en el repositorio).

## 🧠 Metodología

| Paso | Qué se hizo |
|---|---|
| Modelo base | U-Net (encoder–decoder con *skip connections*) entrenada con *binary crossentropy* (BCE). |
| Pérdida combinada | BCE + **Dice Loss**, que le da más peso a la clase minoritaria (agua). |
| Umbral óptimo | Se prueban umbrales de 0.05 a 0.95 y se elige el de mayor **IoU en validación** (nunca en test, para no hacer trampa). |
| Data augmentation | Rotaciones y espejados aplicados igual a la imagen y a su máscara, duplicando el set de entrenamiento. |
| Análisis de errores | IoU por imagen, mejores y peores casos y mapas de error (verdaderos/falsos positivos y negativos). |
| Baseline clásico | Random Forest píxel a píxel con features RGB + HSV. |

Entrenamiento con hasta 30 épocas y **EarlyStopping** (se queda con la mejor época según la pérdida de validación). Se entrenó en CPU (Windows).

## 📊 Resultados

Métrica principal: **IoU** (*Intersection over Union*) promedio en el conjunto de **test**. Vale 1 si la mancha de agua predicha coincide perfecto con la real y 0 si no se tocan.

| Modelo | Función de pérdida | Augmentation | Mejor época | Umbral | IoU (test) |
|---|---|---|---|---|---|
| U-Net baseline | BCE | No | 9 | 0.50 | 0.6550 |
| **U-Net + Dice Loss** ⭐ | BCE + Dice | No | **11** | **0.35** | **0.6785** |
| U-Net + Augmentation | BCE + Dice | Sí | 4 | 0.10 | 0.6088 |
| Random Forest | — | — | — | — | 0.5092 |

⭐ **Modelo final** (el que usa la app): **U-Net + Dice Loss**, elegido por tener el mejor IoU en **validación**.

**Qué se aprende de la tabla:**

- Todas las U-Net superan claramente al **Random Forest** (0.51): mirar la forma y el contexto de cada zona, y no solo el color de cada píxel, hace una gran diferencia.
- Sumar **Dice Loss** mejora al modelo base (0.655 → 0.679), porque le da más peso a la clase agua, que es la minoritaria.
- La **augmentation geométrica no ayudó** en este caso: el EarlyStopping cortó en la época 4 con una pérdida de validación inestable, y su umbral óptimo quedó muy bajo (0.10). Rotar y espejar no aporta variedad de **color**, que es justamente donde el modelo falla (ver Limitaciones).

El detalle completo (curvas de entrenamiento, búsqueda de umbral, peores casos, mapas de error y comparación visual con el Random Forest) está en el notebook [`Geodojo_tp_final_completo.ipynb`](Geodojo_tp_final_completo.ipynb).

## 🚀 Cómo instalarlo y correrlo

> Probado en **Windows + VS Code** con **Python 3.12**. Para el paso a paso detallado (con capturas de errores comunes) mirá [`GUIA_INSTALACION.md`](GUIA_INSTALACION.md).

```bash
# 1. Clonar el repositorio
git clone https://github.com/rodolfilucas18/segmentacion-cuerpos-de-agua.git
cd segmentacion-cuerpos-de-agua

# 2. Crear y activar un entorno virtual
py -3.12 -m venv .venv
.venv\Scripts\activate          # en Linux/Mac: source .venv/bin/activate

# 3. Instalar las librerías
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Conseguir el modelo entrenado

El modelo pesa unos **120 MB** y GitHub no permite subir archivos de más de 100 MB, así que no está dentro del repositorio. Hay dos opciones:

**Opción A: descargarlo (rápido)**
1. Entrá a la sección [**Releases**](https://github.com/rodolfilucas18/segmentacion-cuerpos-de-agua/releases) de este repositorio.
2. Descargá `modelo_final.keras`.
3. Ponelo dentro de la carpeta `modelos/` (al lado de `modelo_final_config.json`, que ya viene en el repo).

**Opción B: entrenarlo vos (lento)**
1. Abrí `Geodojo_tp_final_completo.ipynb` y elegí el kernel `.venv`.
2. En la celda de configuración dejá `EPOCHS = 30` y `REENTRENAR = True`.
3. Ejecutá todo (`Run All`). Descarga el dataset, entrena los modelos y al final guarda `modelos/modelo_final.keras`.
   En CPU tarda varias horas (ideal para dejarlo corriendo de noche).

## 🖥️ Cómo usar la app

> También podés probarla sin instalar nada en [Hugging Face Spaces](https://huggingface.co/spaces/rodolfilucas18/detector-cuerpos-de-agua).

```bash
python app.py
```

Se abre el navegador en `http://127.0.0.1:7860`. Después:

1. Subí una imagen satelital en color (JPG o PNG), por ejemplo una captura de Google Earth o Sentinel-2 en color natural.
2. Elegí el **modo** (si no sabés, dejá *Automático*).
3. Tocá **Detectar agua**.
4. Si se le escapa agua, **bajá el umbral**; si marca agua donde no hay, **subilo**.

Para cerrar la app, en la terminal apretá `Ctrl + C`.

## ⚠️ Limitaciones y cosas a mejorar

Probando la app con imágenes reales encontré estas limitaciones:

<p align="center">
  <img src="capturas/rio_marron.png" alt="Río marrón con sedimentos que el modelo no detecta" width="85%">
</p>

- **Ríos marrones con sedimento** (por ejemplo, el Paraná) **no se detectan**. El modelo aprendió con el agua oscura/azulada típica de Sentinel-2 y no reconoce el agua barrosa como agua.
- **Campos de cultivo verde oscuro dan falsos positivos**: tienen un color parecido al del agua oscura. En el test también predominan los falsos positivos sobre los falsos negativos.
- **En el modo por mosaicos se ve una cuadrícula**: los mosaicos se predicen por separado y no se superponen, así que en los bordes de cada uno la predicción cambia de golpe.
- El modelo solo usa **color RGB** a 128×128. No aprovecha las bandas infrarrojas de Sentinel-2, que separan mucho mejor el agua (índices como NDWI).

**Mejoras posibles:**

- **Mosaicos solapados** con mezcla suave en los bordes (promediar las zonas superpuestas) para eliminar la cuadrícula.
- **Augmentación de color** (cambios de tono, saturación y brillo, incluyendo tonos marrones) y **reentrenar**, para que el modelo vea agua de distintos colores.
- Sumar imágenes de ríos con sedimento al entrenamiento.
- Usar bandas multiespectrales (NIR/SWIR) cuando se trabaje con imágenes satelitales crudas.

## 🔭 Trabajo futuro

Integrar la U-Net con **QGIS** para generar **mapas automáticos de superficies inundadas**:

- Trabajar con imágenes **GeoTIFF georreferenciadas** en lugar de capturas.
- Exportar las máscaras como capas raster o vectoriales.
- Calcular **hectáreas afectadas** y **estadísticas por localidad o parcela**.

La idea es llevarlo a una herramienta profesional de análisis geoespacial para monitoreo de inundaciones.

## 📁 Estructura del repositorio

```
├── Geodojo_tp_final_completo.ipynb   # Notebook principal: datos, entrenamiento, evaluación
├── Geodojo_tp_final.ipynb            # Consigna original del trabajo práctico
├── app.py                            # App web (Gradio) para probar el modelo
├── requirements.txt                  # Librerías necesarias
├── GUIA_INSTALACION.md               # Instalación paso a paso en Windows
├── capturas/                         # Imágenes usadas en este README
└── modelos/
    ├── modelo_final_config.json      # Umbral y tamaño de entrada del modelo final
    ├── *_history.json                # Historial de entrenamiento de cada modelo
    └── modelo_final.keras            # (no incluido: descargar de Releases)
```

## 🛠️ Tecnologías

Python 3.12 · TensorFlow 2.22 · Keras 3 · NumPy · OpenCV · scikit-learn · Matplotlib · Gradio

## 👤 Autor

**Lucas** · [GitHub @rodolfilucas18](https://github.com/rodolfilucas18)

Dataset: [Francisco Escobar en Kaggle](https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies).
