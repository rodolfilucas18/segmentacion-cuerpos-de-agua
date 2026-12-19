# Guía de instalación (Windows + VS Code)

Hacés esto **una sola vez**. Después, para trabajar, solo abrís la carpeta en VS Code y corrés el notebook.

## 1. Instalar Python 3.12

1. Entrá a https://www.python.org/downloads/ y bajá **Python 3.12** (TensorFlow todavía no siempre soporta la última versión de Python, la 3.12 es la opción segura).
2. Al instalar, **tildá la casilla "Add python.exe to PATH"** (abajo de todo en la primera pantalla). Esto es importante.
3. Para comprobar: abrí "Símbolo del sistema" (tecla Windows, escribí `cmd`) y escribí:
   ```
   py -3.12 --version
   ```
   Tiene que responder algo como `Python 3.12.x`.

## 2. Instalar las extensiones de VS Code

En VS Code, abrí el panel de extensiones (`Ctrl + Shift + X`) e instalá:
- **Python** (de Microsoft)
- **Jupyter** (de Microsoft)

## 3. Abrir la carpeta del proyecto

`File → Open Folder…` y elegí la carpeta **Proyecto final**.

## 4. Crear un entorno virtual

Un *entorno virtual* es una "cajita" con las librerías de este proyecto, separada del resto de tu computadora. Así, si algo se rompe, se rompe solo acá.

Abrí la terminal de VS Code (`Ctrl + ñ`, o `Terminal → New Terminal`) y escribí:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Si sale un error rojo que dice que la ejecución de scripts está deshabilitada, corré esto una vez y repetí la segunda línea:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Vas a saber que funcionó porque la línea de la terminal empieza con `(.venv)`.

## 5. Instalar las librerías

Con el `(.venv)` activo:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Tarda unos minutos (TensorFlow pesa bastante).

## 6. Abrir el notebook

1. Abrí `Geodojo_tp_final_completo.ipynb`.
2. Arriba a la derecha, hacé clic en **Select Kernel → Python Environments → .venv**.
3. Corré las celdas en orden con `Shift + Enter`.

## Sobre la GPU (velocidad de entrenamiento)

- En Windows, TensorFlow **no usa la GPU** directamente: entrena con el procesador (CPU). Funciona, pero cada entrenamiento puede llevar de 30 minutos a varias horas según tu computadora.
- Consejo: la primera vez poné `EPOCHS = 2` en la celda de configuración para comprobar que todo anda. Después volvé a `30` y dejalo corriendo (por ejemplo, de noche).
- Los modelos se guardan en `modelos/`. Si cerrás VS Code, al volver a correr el notebook se **cargan** en lugar de reentrenarse.
- Si tenés una placa NVIDIA y querés usarla, se puede con WSL2 (Linux dentro de Windows). Es un paso más avanzado y no está cubierto en esta guía.
- Necesitás unos **8 GB de RAM** libres. Si se cierra solo con un error de memoria, cerrá otros programas (el navegador consume mucho).

## Problemas comunes

| Error | Solución |
|---|---|
| `ModuleNotFoundError: No module named ...` | El kernel no es `.venv`. Elegilo arriba a la derecha (paso 6). |
| `py` no se reconoce | Reinstalá Python tildando "Add python.exe to PATH". |
| La descarga del dataset falla | Bajá el zip de [Kaggle](https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies), renombralo `archive.zip` y ponelo en esta carpeta. |
| `NameError: name 'X' is not defined` | Te salteaste una celda. Corré todo desde el principio (`Run All`). |

## 7. Usar la app para subir tus imágenes

Solo funciona **después de correr el notebook completo**, porque la última celda guarda el modelo en `modelos/modelo_final.keras`.

1. Si agregaste librerías nuevas al `requirements.txt` (por ejemplo `gradio`), instalalas con el `(.venv)` activo:
   ```
   pip install -r requirements.txt
   ```
2. Arrancá la app:
   ```
   python app.py
   ```
3. Se abre el navegador solo, en `http://127.0.0.1:7860`. Si no se abre, copiá esa dirección en el navegador.
4. Subí una imagen (JPG o PNG en color) y tocá **Detectar agua**.
5. Para cerrar la app, volvé a la terminal y apretá `Ctrl + C`.

**Opciones de la app:**
- **Modo "Por mosaicos":** corta las imágenes grandes en partes, analiza cada una y las vuelve a unir. Así no se pierden detalles como los ríos finos. En "Automático" lo usa solo cuando la imagen es grande.
- **Umbral:** si ves que se le escapa agua, bajalo. Si marca agua donde no hay, subilo.

**Ojo:** el modelo aprendió con fotos en color (RGB) parecidas a Google Earth o Sentinel-2 en color natural. Con capturas de ese estilo anda bien. Con archivos satelitales crudos (TIFF multibanda, falso color) no va a funcionar bien.
