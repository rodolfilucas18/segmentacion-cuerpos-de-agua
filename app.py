"""
App para detectar cuerpos de agua en imágenes satelitales.

Cómo usarla:
    1. Activá el entorno virtual:   .venv\\Scripts\\activate
    2. Ejecutá:                       python app.py
    3. Abrí en el navegador la dirección que aparece (http://127.0.0.1:7860)

Necesita que antes hayas corrido el notebook completo, que guarda:
    modelos/modelo_final.keras         (la red U-Net entrenada)
    modelos/modelo_final_config.json   (umbral óptimo y tamaño de entrada)
"""

import json
import os

import cv2 as cv
import gradio as gr
import keras
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. Cargar el modelo y su configuración (se hace una sola vez, al arrancar)
# ─────────────────────────────────────────────────────────────────────────────
CARPETA = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CARPETA, "modelos", "modelo_final.keras")
CONFIG_PATH = os.path.join(CARPETA, "modelos", "modelo_final_config.json")

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"No encontré el modelo en {MODEL_PATH}.\n"
        "Corré primero el notebook completo (la última celda guarda el modelo)."
    )

# compile=False: solo vamos a predecir, no a entrenar, así que no hace falta la función de pérdida
model = keras.models.load_model(MODEL_PATH, compile=False)
with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)

SIZE = config["size"]            # la red trabaja con imágenes de SIZE × SIZE (128)
UMBRAL_DEFAULT = config["umbral"]
print(f"Modelo cargado: {config['modelo']} | umbral {UMBRAL_DEFAULT} | entrada {SIZE}x{SIZE}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Funciones de predicción
# ─────────────────────────────────────────────────────────────────────────────
def preparar_imagen(img):
    """Convierte cualquier imagen subida a RGB con valores entre 0 y 1."""
    img = np.asarray(img)
    if img.ndim == 2:                       # blanco y negro → 3 canales
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:                  # PNG con transparencia → quitamos el canal alfa
        img = img[..., :3]
    return img.astype(np.float32) / 255.0


def predecir_completa(img):
    """Achica la imagen entera a SIZE×SIZE, predice y vuelve a agrandar la probabilidad."""
    h, w = img.shape[:2]
    chica = cv.resize(img, (SIZE, SIZE), interpolation=cv.INTER_AREA)
    prob = model.predict(chica[None], verbose=0)[0, :, :, 0]
    return cv.resize(prob, (w, h), interpolation=cv.INTER_LINEAR)


def predecir_por_mosaicos(img, tam_mosaico):
    """
    Para imágenes grandes: la corta en cuadrados (mosaicos) de tam_mosaico píxeles,
    predice cada uno por separado y vuelve a armar el rompecabezas.
    Así no se pierden detalles como ríos finos al achicar toda la imagen de golpe.
    """
    h, w = img.shape[:2]
    # Rellenamos los bordes (espejando) para que el ancho y alto sean múltiplos del mosaico
    pad_h = (-h) % tam_mosaico
    pad_w = (-w) % tam_mosaico
    img_pad = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    H, W = img_pad.shape[:2]

    # Recortamos todos los mosaicos y los achicamos a SIZE×SIZE
    posiciones, lote = [], []
    for y in range(0, H, tam_mosaico):
        for x in range(0, W, tam_mosaico):
            tile = img_pad[y:y + tam_mosaico, x:x + tam_mosaico]
            lote.append(cv.resize(tile, (SIZE, SIZE), interpolation=cv.INTER_AREA))
            posiciones.append((y, x))

    # Predecimos todos juntos (más rápido que de a uno)
    probs = model.predict(np.array(lote), batch_size=16, verbose=0)[..., 0]

    # Armamos el rompecabezas
    prob_total = np.zeros((H, W), dtype=np.float32)
    for (y, x), p in zip(posiciones, probs):
        prob_total[y:y + tam_mosaico, x:x + tam_mosaico] = cv.resize(
            p, (tam_mosaico, tam_mosaico), interpolation=cv.INTER_LINEAR)
    return prob_total[:h, :w]            # sacamos el relleno


def superponer(img, mascara, color=(0.1, 0.45, 1.0), alpha=0.5):
    """Pinta de azul semitransparente los píxeles detectados como agua."""
    over = img.copy()
    over[mascara] = (1 - alpha) * over[mascara] + alpha * np.array(color)
    return over


def analizar(imagen, modo, tam_mosaico, umbral):
    if imagen is None:
        raise gr.Error("Primero subí una imagen.")

    img = preparar_imagen(imagen)
    h, w = img.shape[:2]

    if modo == "Automático":
        modo = "Por mosaicos" if max(h, w) > 2 * tam_mosaico else "Imagen completa"

    if modo == "Imagen completa":
        prob = predecir_completa(img)
    else:
        prob = predecir_por_mosaicos(img, int(tam_mosaico))

    mascara = prob > umbral
    pct_agua = mascara.mean() * 100

    overlay = (superponer(img, mascara) * 255).astype(np.uint8)
    mascara_img = (mascara * 255).astype(np.uint8)
    prob_img = (cv.applyColorMap((prob * 255).astype(np.uint8), cv.COLORMAP_VIRIDIS)[..., ::-1])

    resumen = (
        f"### 💧 Agua detectada: **{pct_agua:.1f}%** de la imagen\n"
        f"- Tamaño: {w} × {h} píxeles\n"
        f"- Modo usado: {modo}\n"
        f"- Umbral: {umbral:.2f}"
    )
    return overlay, mascara_img, prob_img, resumen


# ─────────────────────────────────────────────────────────────────────────────
# 3. Interfaz web
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Detector de cuerpos de agua") as demo:
    gr.Markdown(
        "# 🛰️ Detector de cuerpos de agua\n"
        "Subí una imagen satelital (JPG o PNG, en color) y una red neuronal **U-Net** "
        "marca en azul dónde hay agua."
    )
    with gr.Row():
        with gr.Column():
            entrada = gr.Image(label="Imagen satelital", type="numpy")
            modo = gr.Radio(
                ["Automático", "Imagen completa", "Por mosaicos"], value="Automático",
                label="Modo",
                info="Para imágenes grandes conviene 'Por mosaicos': analiza la imagen por partes.",
            )
            tam_mosaico = gr.Slider(128, 1024, value=256, step=64, label="Tamaño del mosaico (px)",
                                    info="Más chico = más detalle, pero más lento.")
            umbral = gr.Slider(0.05, 0.95, value=UMBRAL_DEFAULT, step=0.05, label="Umbral",
                               info="Más bajo = marca más agua. El valor inicial es el óptimo del entrenamiento.")
            boton = gr.Button("Detectar agua", variant="primary")
        with gr.Column():
            resumen = gr.Markdown()
            salida_overlay = gr.Image(label="Agua detectada (azul)")
            with gr.Row():
                salida_mascara = gr.Image(label="Máscara (blanco = agua)")
                salida_prob = gr.Image(label="Probabilidad (amarillo = más seguro)")

    boton.click(analizar, inputs=[entrada, modo, tam_mosaico, umbral],
                outputs=[salida_overlay, salida_mascara, salida_prob, resumen])

if __name__ == "__main__":
    demo.launch(inbrowser=True)   # abre el navegador automáticamente
