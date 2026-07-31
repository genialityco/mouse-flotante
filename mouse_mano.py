from __future__ import annotations

import math
import os
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MARGIN_X = 90
MARGIN_Y = 70
SMOOTHING = 7.5
GESTURE_HOLD = 0.12
CLICK_COOLDOWN = 0.45
CURSOR_RING_RADIUS = 18
CURSOR_INNER_RADIUS = 6
CURSOR_CROSSHAIR = 14
HAND_FILTER_ALPHA = 0.28
HAND_MAX_JUMP_PX = 120.0
HAND_LOST_RESET_SEC = 0.30
# Pinza = yemas de pulgar e índice juntas con el índice estirado hacia el
# pulgar. Se distingue de un puño (donde TODOS los dedos, índice incluido,
# están enroscados) por dos cosas: (1) las yemas pulgar-índice se tocan
# (distancia pequeña) y (2) el índice está claramente más estirado que el
# dedo medio. En un puño índice y medio están igual de cerrados.
# Histéresis: ENGANCHA al bajar de CLOSE y se mantiene hasta subir de OPEN,
# para que el trazo no se corte por micro-aperturas mientras dibujas.
PINCH_CLOSE_RATIO = 0.30
PINCH_OPEN_RATIO = 0.50
# Cuánto más estirado (grados) debe estar el índice respecto al medio para
# aceptar la pinza. Evita que un puño cerrado se tome como pinza.
PINCH_INDEX_MARGIN = 20.0

# Segundos que la pinza puede "abrirse" sin soltar el trazo. Absorbe
# parpadeos de la detección para que la línea no se corte a cada rato.
DRAG_RELEASE_GRACE = 0.18
# Cuánto tiempo (seg) se recuerda la última posición de puntería del índice
# para acertar una casilla al cerrar el puño justo después de apuntarla.
POINTER_MEMORY_SEC = 0.6
TRAIL_FADE_SEC = 0.85
TRAIL_DOT_RADIUS = 8
TRAIL_MAX_POINTS = 120
DRAW_INTERPOLATION_STEPS = 5

# Scroll: cuánto se desplaza por cada píxel que sube/baja la mano.
SCROLL_SPEED = 1.6
SCROLL_DEADZONE_PX = 5.0

# Paleta de colores (BGR, porque OpenCV usa BGR). Se dibujan como
# recuadros en el lateral izquierdo del video.
PALETTE = (
    ("Verde", (60, 200, 80)),
    ("Rojo", (70, 70, 235)),
    ("Azul", (235, 150, 40)),
)
SWATCH_SIZE = 46
SWATCH_GAP = 16
SWATCH_MARGIN_X = 18
SWATCH_TOP = 90

# Un dedo se considera ESTIRADO si su ángulo supera STRAIGHT_ANGLE
# y DOBLADO si baja de BENT_ANGLE. La franja intermedia es zona muerta
# (histéresis) para que un dedo a medio doblar no cambie de gesto.
STRAIGHT_ANGLE = 150.0
BENT_ANGLE = 110.0

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return

    print("Descargando el modelo oficial de MediaPipe...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "No se pudo descargar hand_landmarker.task. "
            "Comprueba tu conexión a Internet."
        ) from exc


def angle_degrees(a, b, c) -> float:
    """Calcula el ángulo ABC en grados usando las 3 coordenadas.

    Incluir la profundidad (z) hace que el ángulo sea casi invariante a la
    inclinación de la mano hacia/desde la cámara: un dedo estirado se sigue
    midiendo como estirado aunque en la imagen 2D parezca "acortado".
    """
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z], dtype=np.float64)
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z], dtype=np.float64)

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-9:
        return 0.0

    cosine = float(np.dot(ba, bc) / denominator)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def get_finger_angles(hand) -> dict[str, float]:
    return {
        "index": angle_degrees(hand[5], hand[6], hand[8]),
        "middle": angle_degrees(hand[9], hand[10], hand[12]),
        "ring": angle_degrees(hand[13], hand[14], hand[16]),
        "pinky": angle_degrees(hand[17], hand[18], hand[20]),
    }


def get_palm_center(hand):
    indices = (0, 5, 9, 13, 17)
    x = sum(hand[i].x for i in indices) / len(indices)
    y = sum(hand[i].y for i in indices) / len(indices)
    return x, y


def get_pinch_ratio(hand) -> float:
    """Distancia pulgar-índice normalizada por el tamaño de la palma.

    Se mide en 2D (solo x,y), es decir lo que se ve en la imagen. La
    profundidad z de MediaPipe es muy ruidosa y, aunque las yemas se
    toquen en pantalla, una z distinta entre pulgar e índice inflaría la
    distancia e impediría que la pinza "enganche". Dividir por el tamaño
    de la palma hace el valor casi independiente de la distancia a la cámara.
    """
    thumb_tip = hand[4]
    index_tip = hand[8]
    palm_anchor = hand[9]

    pinch_distance = math.dist(
        (thumb_tip.x, thumb_tip.y),
        (index_tip.x, index_tip.y),
    )
    palm_size = math.dist(
        (hand[0].x, hand[0].y),
        (palm_anchor.x, palm_anchor.y),
    )

    if palm_size < 1e-9:
        return 1.0

    return pinch_distance / palm_size


def get_pinch_center(hand):
    thumb_tip = hand[4]
    index_tip = hand[8]
    return (
        (thumb_tip.x + index_tip.x) / 2,
        (thumb_tip.y + index_tip.y) / 2,
    )


def filter_tracking_point(previous_point, current_point):
    if previous_point is None:
        return current_point

    prev_x, prev_y = previous_point
    cur_x, cur_y = current_point

    delta_x = cur_x - prev_x
    delta_y = cur_y - prev_y
    distance = math.hypot(delta_x, delta_y)

    if distance > HAND_MAX_JUMP_PX:
        scale = HAND_MAX_JUMP_PX / distance
        cur_x = prev_x + delta_x * scale
        cur_y = prev_y + delta_y * scale

    return (
        prev_x + (cur_x - prev_x) * HAND_FILTER_ALPHA,
        prev_y + (cur_y - prev_y) * HAND_FILTER_ALPHA,
    )


def classify_gesture(angles: dict[str, float], pinch_engaged: bool = False) -> str:
    open_flags = {name: value >= STRAIGHT_ANGLE for name, value in angles.items()}
    bent_flags = {name: value <= BENT_ANGLE for name, value in angles.items()}

    # Pinza (yemas pulgar-índice juntas + índice estirado hacia el pulgar):
    # dibujar / clic izquierdo sostenido. Se comprueba ANTES que el puño.
    # Exigir que el índice esté más estirado que el medio es lo que separa
    # la pinza de un puño cerrado (donde ambos están igual de enroscados).
    if pinch_engaged and angles["index"] - angles["middle"] >= PINCH_INDEX_MARGIN:
        return "DRAG"

    # Índice + medio estirados (anular y meñique doblados): scroll.
    if (
        open_flags["index"]
        and open_flags["middle"]
        and bent_flags["ring"]
        and bent_flags["pinky"]
    ):
        return "SCROLL"

    # Puño (palma cerrada): clic izquierdo.
    if all(bent_flags.values()):
        return "LEFT"

    # Palma extendida (los cuatro dedos estirados): clic derecho.
    if all(open_flags.values()):
        return "RIGHT"

    # Solo el índice estirado y el resto doblado: mover cursor.
    if (
        open_flags["index"]
        and bent_flags["middle"]
        and bent_flags["ring"]
        and bent_flags["pinky"]
    ):
        return "MOVE"

    return "NONE"


def draw_hand(frame: np.ndarray, hand) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(point.x * width), int(point.y * height))
        for point in hand
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (220, 220, 220), 2)

    for index, point in enumerate(points):
        radius = 7 if index == 8 else 4
        cv2.circle(frame, point, radius, (255, 255, 255), -1)


def get_swatches():
    """Devuelve la lista de recuadros de color como (nombre, color, rect)."""
    swatches = []
    x1 = SWATCH_MARGIN_X
    x2 = x1 + SWATCH_SIZE
    for i, (name, color) in enumerate(PALETTE):
        y1 = SWATCH_TOP + i * (SWATCH_SIZE + SWATCH_GAP)
        y2 = y1 + SWATCH_SIZE
        swatches.append((name, color, (x1, y1, x2, y2)))
    return swatches


def swatch_at(point, swatches):
    """Devuelve (nombre, color) del recuadro bajo el punto, o None."""
    if point is None:
        return None
    x, y = point
    for name, color, (x1, y1, x2, y2) in swatches:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name, color
    return None


def draw_swatches(frame: np.ndarray, swatches, active_color) -> None:
    for _name, color, (x1, y1, x2, y2) in swatches:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        is_active = tuple(color) == tuple(active_color)
        border = (255, 255, 255) if is_active else (60, 60, 60)
        thickness = 3 if is_active else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), border, thickness)


def draw_cursor_indicator(frame: np.ndarray, point, color, active: bool = False) -> None:
    x, y = point
    center = (int(x), int(y))

    outer_color = tuple(int(value) for value in color)
    inner_color = (255, 255, 255) if active else (235, 235, 235)

    cv2.circle(frame, center, CURSOR_RING_RADIUS, outer_color, 3)
    cv2.circle(frame, center, CURSOR_INNER_RADIUS, inner_color, -1)

    cv2.line(
        frame,
        (center[0] - CURSOR_CROSSHAIR, center[1]),
        (center[0] - 4, center[1]),
        outer_color,
        2,
    )
    cv2.line(
        frame,
        (center[0] + 4, center[1]),
        (center[0] + CURSOR_CROSSHAIR, center[1]),
        outer_color,
        2,
    )
    cv2.line(
        frame,
        (center[0], center[1] - CURSOR_CROSSHAIR),
        (center[0], center[1] - 4),
        outer_color,
        2,
    )
    cv2.line(
        frame,
        (center[0], center[1] + 4),
        (center[0], center[1] + CURSOR_CROSSHAIR),
        outer_color,
        2,
    )

    if active:
        cv2.circle(frame, center, CURSOR_RING_RADIUS + 6, outer_color, 1)


def open_camera() -> cv2.VideoCapture:
    if os.name == "nt":
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera
        camera.release()

    return cv2.VideoCapture(CAMERA_INDEX)


def main() -> None:
    ensure_model()

    # No desactives esta protección: llevar el mouse a una esquina detiene el script.
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    screen_width, screen_height = pyautogui.size()

    camera = open_camera()
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not camera.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )

    cursor_x, cursor_y = pyautogui.position()
    candidate = "NONE"
    candidate_since = time.monotonic()
    last_click = 0.0
    click_armed = True
    filtered_hand_point = None
    last_hand_seen_at = 0.0
    trail_points = deque(maxlen=TRAIL_MAX_POINTS)
    last_timestamp_ms = 0

    # Última posición de la mano en coordenadas de cámara (px). Usada para
    # permitir acciones como seleccionar un color también desde gestos que
    # no usan control_point (p. ej. puño = LEFT).
    last_hand_camera_point = None

    # Dónde apuntaba el cursor (índice) hace un instante. Al cerrar el puño
    # el punto de la mano salta a los nudillos; recordar la última posición
    # de puntería permite acertar la casilla aunque el puño se desplace.
    last_pointer_point = None
    last_pointer_at = 0.0

    # Estado nuevo: arrastre, color activo y referencia de scroll.
    dragging = False
    color_pick_done = False
    active_color = PALETTE[0][1]
    scroll_ref_y = None
    pinch_engaged = False
    drag_lost_since = None

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                swatches = get_swatches()

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int(time.monotonic() * 1000),
                )
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                gesture = "NONE"
                control_point = None
                control_color = (160, 160, 160)
                control_active = False
                hand_trusted = False

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    draw_hand(frame, hand)

                    angles = get_finger_angles(hand)
                    pinch_ratio = get_pinch_ratio(hand)
                    # Histéresis de la pinza: engancha al cerrarse por debajo
                    # de CLOSE y se mantiene hasta abrirse por encima de OPEN.
                    if pinch_engaged:
                        pinch_engaged = pinch_ratio <= PINCH_OPEN_RATIO
                    else:
                        pinch_engaged = pinch_ratio <= PINCH_CLOSE_RATIO
                    gesture = classify_gesture(angles, pinch_engaged)
                    hand_trusted = True

                    # Punto de referencia de la mano para acciones que no
                    # dependen del punto de control, como elegir color en la
                    # paleta. Usamos el centro de los NUDILLOS (5,9,13,17), no
                    # de la palma: al cerrar el puño los nudillos quedan al
                    # frente, justo donde el usuario ve la mano sobre la casilla
                    # (el centro de palma incluye la muñeca y cae más atrás).
                    knuckles = (5, 9, 13, 17)
                    knuckle_cx = sum(hand[i].x for i in knuckles) / len(knuckles)
                    knuckle_cy = sum(hand[i].y for i in knuckles) / len(knuckles)
                    last_hand_camera_point = (knuckle_cx * width, knuckle_cy * height)

                    # Durante el puño mostramos el indicador sobre ese punto y
                    # resaltamos la casilla debajo, para poder apuntar bien.
                    if gesture == "LEFT":
                        control_point = last_hand_camera_point
                        hovered = swatch_at(last_hand_camera_point, swatches)
                        control_color = hovered[1] if hovered else (200, 200, 200)
                        control_active = hovered is not None

                    if gesture in ("MOVE", "DRAG"):
                        # MOVE sigue la punta del índice; DRAG sigue el centro
                        # de la pinza (entre pulgar e índice).
                        if gesture == "MOVE":
                            source = hand[8]
                            camera_x = source.x * width
                            camera_y = source.y * height
                        else:
                            pinch_x, pinch_y = get_pinch_center(hand)
                            camera_x = pinch_x * width
                            camera_y = pinch_y * height

                        raw_control_point = (camera_x, camera_y)
                        now = time.monotonic()
                        if now - last_hand_seen_at > HAND_LOST_RESET_SEC:
                            filtered_hand_point = raw_control_point
                        else:
                            filtered_hand_point = filter_tracking_point(
                                filtered_hand_point,
                                raw_control_point,
                            )
                        last_hand_seen_at = now
                        control_point = filtered_hand_point

                        filtered_x, filtered_y = filtered_hand_point
                        target_x = np.interp(
                            filtered_x,
                            (MARGIN_X, width - MARGIN_X),
                            (2, screen_width - 3),
                        )
                        target_y = np.interp(
                            filtered_y,
                            (MARGIN_Y, height - MARGIN_Y),
                            (2, screen_height - 3),
                        )
                        target_x = float(np.clip(target_x, 2, screen_width - 3))
                        target_y = float(np.clip(target_y, 2, screen_height - 3))

                        prev_cursor_x, prev_cursor_y = cursor_x, cursor_y
                        cursor_x += (target_x - cursor_x) / SMOOTHING
                        cursor_y += (target_y - cursor_y) / SMOOTHING

                        # Al dibujar, mover en varios pasos intermedios para
                        # que Paint trace una curva suave en lugar de una recta
                        # entre las posiciones de dos fotogramas.
                        steps = DRAW_INTERPOLATION_STEPS if gesture == "DRAG" else 1
                        for i in range(1, steps + 1):
                            step_x = prev_cursor_x + (cursor_x - prev_cursor_x) * i / steps
                            step_y = prev_cursor_y + (cursor_y - prev_cursor_y) * i / steps
                            pyautogui.moveTo(int(step_x), int(step_y))

                        control_active = gesture == "MOVE"
                        control_color = (
                            (255, 255, 255) if gesture == "MOVE" else active_color
                        )

                        # Al mover, recordar la posición de puntería y, si el
                        # cursor está sobre una casilla, teñir el indicador de
                        # ese color como aviso de "listo para seleccionar".
                        if gesture == "MOVE":
                            last_pointer_point = control_point
                            last_pointer_at = now
                            pointer_swatch = swatch_at(control_point, swatches)
                            if pointer_swatch is not None:
                                control_color = pointer_swatch[1]
                                control_active = True

                    elif gesture == "SCROLL":
                        source = hand[8]
                        camera_x = source.x * width
                        camera_y = source.y * height
                        control_point = (camera_x, camera_y)
                        control_color = (60, 200, 255)
                        control_active = True

                now = time.monotonic()

                if not result.hand_landmarks:
                    pinch_engaged = False
                    if now - last_hand_seen_at > HAND_LOST_RESET_SEC:
                        filtered_hand_point = None
                    last_hand_camera_point = None

                if gesture != candidate:
                    candidate = gesture
                    candidate_since = now

                stable = now - candidate_since >= GESTURE_HOLD
                cooldown_ok = now - last_click >= CLICK_COOLDOWN

                if gesture in ("MOVE", "DRAG", "SCROLL", "NONE"):
                    click_armed = True

                # --- Clic derecho (palma) y clic izquierdo (puño) ---
                if gesture == "RIGHT" and stable and cooldown_ok and click_armed:
                    pyautogui.click(button="right")
                    last_click = now
                    click_armed = False

                # Para LEFT (puño) permitimos elegir un color si la mano está
                # sobre un recuadro de la paleta. Si no hay recuadro, realizamos
                # el clic izquierdo normal.
                if gesture == "LEFT" and stable and cooldown_ok and click_armed:
                    # Intentar acertar la casilla con los nudillos y, si fallan,
                    # con la última posición de puntería reciente (antes de
                    # cerrar el puño), que suele ser más precisa.
                    over_swatch = swatch_at(last_hand_camera_point, swatches)
                    if (
                        over_swatch is None
                        and last_pointer_point is not None
                        and now - last_pointer_at <= POINTER_MEMORY_SEC
                    ):
                        over_swatch = swatch_at(last_pointer_point, swatches)
                    if over_swatch is not None:
                        active_color = over_swatch[1]
                        color_pick_done = True
                        # Evitar re-disparos inmediatos.
                        last_click = now
                        click_armed = False
                    else:
                        pyautogui.click(button="left")
                        last_click = now
                        click_armed = False

                # --- Clic izquierdo sostenido / arrastrar + selección de color ---
                if gesture == "DRAG":
                    drag_lost_since = None
                    over_swatch = swatch_at(control_point, swatches)
                    if not dragging and not color_pick_done:
                        if over_swatch is not None:
                            # Pinza sobre un recuadro: elegir color (con una
                            # breve confirmación), no arrastrar.
                            if stable:
                                active_color = over_swatch[1]
                                color_pick_done = True
                        else:
                            # Fuera de la paleta: empezar a pintar de inmediato.
                            pyautogui.mouseDown()
                            dragging = True
                    if dragging and control_point is not None:
                        trail_points.append(
                            (cursor_x, cursor_y, now, active_color)
                        )
                else:
                    color_pick_done = False
                    # No soltamos al primer fotograma sin pinza: damos una
                    # pequeña tolerancia para absorber parpadeos de detección.
                    if dragging:
                        if drag_lost_since is None:
                            drag_lost_since = now
                        elif now - drag_lost_since >= DRAG_RELEASE_GRACE:
                            pyautogui.mouseUp()
                            dragging = False
                            drag_lost_since = None

                # Seguridad: si perdemos la mano mientras arrastramos, soltamos.
                if dragging and not result.hand_landmarks:
                    pyautogui.mouseUp()
                    dragging = False

                # --- Scroll (índice + medio) ---
                if gesture == "SCROLL" and control_point is not None:
                    cam_y = control_point[1]
                    if scroll_ref_y is None:
                        scroll_ref_y = cam_y
                    delta = cam_y - scroll_ref_y
                    if abs(delta) > SCROLL_DEADZONE_PX:
                        # Subir la mano (delta negativo) => scroll hacia arriba.
                        pyautogui.scroll(int(-delta * SCROLL_SPEED))
                    scroll_ref_y = cam_y
                else:
                    scroll_ref_y = None

                cv2.rectangle(
                    frame,
                    (MARGIN_X, MARGIN_Y),
                    (width - MARGIN_X, height - MARGIN_Y),
                    (180, 180, 180),
                    2,
                )

                draw_swatches(frame, swatches, active_color)

                gesture_color = {
                    "LEFT": (80, 220, 80),
                    "RIGHT": (80, 160, 255),
                    "MOVE": (255, 255, 255),
                    "DRAG": tuple(int(c) for c in active_color),
                    "SCROLL": (60, 200, 255),
                }.get(gesture, (160, 160, 160))

                cv2.putText(
                    frame,
                    f"Gesto: {gesture}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    gesture_color,
                    2,
                )

                cv2.putText(
                    frame,
                    "Puno=izq  Palma=der  Pinza=sostener  Ind+medio=scroll",
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    "Q o ESC: salir",
                    (15, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                if control_point is not None and hand_trusted:
                    draw_cursor_indicator(frame, control_point, control_color, control_active)

                if trail_points:
                    trail_layer = np.zeros_like(frame)
                    for x, y, ts, col in list(trail_points):
                        age = now - ts
                        if age > TRAIL_FADE_SEC:
                            continue

                        fade = 1.0 - (age / TRAIL_FADE_SEC)
                        radius = max(2, int(TRAIL_DOT_RADIUS * fade))
                        color = tuple(int(channel * fade) for channel in col)
                        cv2.circle(trail_layer, (int(x), int(y)), radius, color, -1)

                    frame = cv2.addWeighted(frame, 1.0, trail_layer, 0.55, 0)

                    while trail_points and (now - trail_points[0][2]) > TRAIL_FADE_SEC:
                        trail_points.popleft()

                cv2.imshow("Mouse con la mano", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    except pyautogui.FailSafeException:
        print("Programa detenido con la protección de PyAutoGUI.")
    finally:
        if dragging:
            pyautogui.mouseUp()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
