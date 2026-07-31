# Manual de instalación (macOS)

Este documento explica cómo instalar y ejecutar la aplicación "Mouse con la mano" (`mouse_mano.py`) en macOS y cómo subir el proyecto a un repositorio remoto (GitHub).

Requisitos
- macOS (Ventura, Monterey o similar)
- Python 3.10–3.12 recomendado
- Conexión a Internet (para instalar dependencias y, si falta, descargar `hand_landmarker.task`)
- Cámara funcional

Resumen rápido
1. Crear y activar un entorno virtual
2. Instalar dependencias
3. Conceder permisos de cámara y accesibilidad a Terminal/Python
4. Ejecutar el programa
5. (Opcional) Subir el proyecto a GitHub

1) Crear y activar el entorno virtual

Abre Terminal y sitúate en la carpeta del proyecto (por ejemplo, `cursor_manual`):

```bash
cd /ruta/al/proyecto/cursor_manual
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

2) Instalar dependencias

Crea (opcional) un archivo `requirements.txt` con estas líneas si quieres (ya incluido abajo para copiar/pegar):

```text
mediapipe
opencv-python-headless
pyautogui
numpy
```

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Notas importantes sobre dependencias en mac:
- `mediapipe`: en mac con Apple Silicon puede requerir ruedas específicas. Si `pip install mediapipe` falla, prueba con:
  - instalar desde una versión precompilada compatible con tu Python, o usar conda/miniforge para crear un entorno `conda` con paquetes ya compatibles.
- `opencv-python-headless` se usa para evitar dependencias GUI adicionales; si prefieres ver ventanas con OpenCV, puedes instalar `opencv-python`.

3) Conceder permisos en macOS

Para que la aplicación funcione correctamente debes dar permisos a Terminal (o al ejecutable de Python) en:

- Cámara: Preferencias del Sistema -> Privacidad y seguridad -> Cámara -> añade Terminal
- Accesibilidad / Control del equipo: Privacidad y seguridad -> Accesibilidad -> añade Terminal (necesario para que pyautogui mueva el cursor)
- Monitorización de entrada / Control completo del ordenador (Input Monitoring) si macOS lo solicita

Reinicia Terminal (o desbloquea y reinicia la app Terminal) tras otorgar permisos.

4) Ejecutar la aplicación

Con el entorno virtual activo, ejecuta:

```bash
python mouse_mano.py
```

Comportamiento esperado
- Se abrirá una ventana con la cámara. En pantalla verás la paleta de colores y los indicadores del gesto.
- Si falta `hand_landmarker.task`, el script intentará descargarlo automáticamente la primera vez (ver `ensure_model()` en `mouse_mano.py`).

Atajos para detener
- Presiona `q` o `ESC` dentro de la ventana de OpenCV para cerrar el programa.
- PyAutoGUI tiene una protección (mover el cursor a una esquina de la pantalla) que también detiene el programa.

Depuración
- Si la cámara no se abre, verifica el índice de la cámara (`CAMERA_INDEX`) o prueba con otra app para confirmar que macOS permite el acceso.
- Si la app no mueve el cursor, revisa los permisos de Accesibilidad y Input Monitoring.

5) Subir el proyecto a GitHub (pasos mínimos)

Si aún no tienes inicializado git dentro de la carpeta del proyecto, ejecuta:

```bash
cd /ruta/al/proyecto/cursor_manual
# Inicializar repo local
git init
# Ignorar entorno virtual
echo ".venv/" >> .gitignore
# Añadir archivos y commitear
git add .
git commit -m "Initial commit: mouse_mano"
```

Crear un repositorio en GitHub y enlazarlo (2 opciones):

A) Usando la CLI `gh` (recomendada):

```bash
# Instala GitHub CLI si no la tienes: https://cli.github.com/
gh repo create nombre-del-repo --public --source=. --remote=origin --push
```

B) Manual (desde la web):
- Crea un nuevo repo en https://github.com/new
- Copia la URL del repo (por ejemplo `https://github.com/tu-usuario/nombre-del-repo.git`)

```bash
git remote add origin https://github.com/tu-usuario/nombre-del-repo.git
git branch -M main
git push -u origin main
```

Consejos y buenas prácticas
- Añade `.venv/` a `.gitignore` para no subir el entorno virtual.
- Evita subir archivos binarios grandes (aunque `hand_landmarker.task` es pequeño, evalúa si quieres incluirlo en el repo). Si lo quieres ignorar, añade `hand_landmarker.task` a `.gitignore` y ejecuta `ensure_model()` en tiempo de ejecución para descargarlo.
- Añade un `README.md` con una breve descripción y los pasos de instalación (puedes reutilizar partes de este manual).

Ejemplo rápido de `requirements.txt` (copiar en el proyecto):

```text
mediapipe
opencv-python-headless
pyautogui
numpy
```

Preguntas frecuentes
- Q: ¿Por qué me pide permisos de Accesibilidad?
  A: Para que `pyautogui` pueda controlar el cursor y enviar clics.

- Q: ¿Qué versión de Python debo usar?
  A: 3.10–3.12 suele funcionar; si tienes problemas con `mediapipe`, intenta con Python 3.10 o usa conda/miniforge.

- Q: El script dice que descargó `hand_landmarker.task` pero sigue sin funcionar.
  A: Comprueba que el archivo `hand_landmarker.task` esté en el mismo directorio que `mouse_mano.py` y que el proceso tenga permisos para leerlo.

¿Quieres que también:
- Cree el `requirements.txt` automáticamente en el repo?
- Añada un `README.md` breve con los pasos de uso?
- Genere un `.gitignore` y haga el primer commit por ti (necesitaré permiso para ejecutar comandos git en tu entorno; actualmente solo puedo generar los archivos aquí)?

---
Manual generado automáticamente. Si quieres que ajuste los comandos a tu shell (zsh/fish) o que lo personalice para Apple Silicon, dime qué mac tienes (Intel vs Apple Silicon).