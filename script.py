import os
import cv2
import numpy as np
import mediapipe as mp
import time
import math
import random
import urllib.request
import pygame
from mediapipe.tasks.python import BaseOptions, vision

# --- CONFIGURACIÓN ---
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task")

# Carpeta con las imágenes de frutas (PNG con fondo transparente).
ASSETS_DIR = "assets"

# Carpeta con los archivos de audio (música y efectos de sonido).
SONIDO_DIR = "sonido"
RUTA_MUSICA = os.path.join(SONIDO_DIR, "musica.mp3")
RUTA_CORTE = os.path.join(SONIDO_DIR, "corte de espada.mp3")

# Tamaño base (en píxeles) al que se escalan todas las frutas antes de
# aplicar el factor de escala propio de cada nivel.
TAMANO_BASE = 90

# --- NIVELES DE DIFICULTAD ---
# Radio de los círculos amarillos que marcan manos/codos/rodillas/pies
# (se usa también como margen de colisión con las frutas/bombas).
RADIO_PUNTOS_INTERACCION = 5  

# vy_min / vy_max: rango de velocidad de caída (px/frame)
# spawn_prob: probabilidad por frame de que aparezca una fruta nueva
# escala: multiplicador de tamaño de la fruta (niveles difíciles = frutas más chicas)
# meta: puntos mínimos necesarios para "superar" el nivel y poder avanzar al siguiente
# bomba_prob: probabilidad de que, al generarse un objeto, sea una bomba en vez de una fruta
NIVELES = {
    1: {"nombre": "Facil",     "vy_min": 6,  "vy_max": 10, "spawn_prob": 0.04, "escala": 1.00, "meta": 15,  "bomba_prob": 0.05},
    2: {"nombre": "Medio",     "vy_min": 8,  "vy_max": 13, "spawn_prob": 0.06, "escala": 0.90, "meta": 30,  "bomba_prob": 0.10},
    3: {"nombre": "Dificil",   "vy_min": 11, "vy_max": 16, "spawn_prob": 0.08, "escala": 0.80, "meta": 50,  "bomba_prob": 0.15},
    4: {"nombre": "Experto",   "vy_min": 14, "vy_max": 20, "spawn_prob": 0.12, "escala": 0.70, "meta": 75,  "bomba_prob": 0.20},
    5: {"nombre": "Imposible", "vy_min": 18, "vy_max": 26, "spawn_prob": 0.15, "escala": 0.60, "meta": 100, "bomba_prob": 0.25},
}
NIVEL_MAXIMO = max(NIVELES.keys())

result_list = []


# --- CALLBACK PARA MEDIAPIPE ---
def res_callback(result, output_image, timestamp_ms):
    result_list.append(result)


# --- DESCARGA DEL MODELO ---
def ensure_model():
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("Descargando modelo de MediaPipe Tasks...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# --- CARGA DE IMÁGENES DE FRUTAS ---
def cargar_frutas_assets(carpeta, tamano_base=TAMANO_BASE):
    """
    Carga todas las imágenes PNG/JPG de la carpeta 'assets' (con canal alfa
    si lo tienen) y las devuelve como una lista de arrays BGRA ya
    redimensionados a tamano_base x tamano_base (manteniendo proporción).
    Usa imdecode en vez de cv2.imread para soportar nombres con espacios
    y acentos sin problemas de codificación.
    """
    frutas_img = []

    if not os.path.isdir(carpeta):
        print(f"[AVISO] No se encontró la carpeta de assets: {carpeta}")
        print("        El juego usará círculos de colores como respaldo.")
        return frutas_img

    extensiones_validas = (".png", ".jpg", ".jpeg", ".webp")

    for nombre_archivo in sorted(os.listdir(carpeta)):
        if not nombre_archivo.lower().endswith(extensiones_validas):
            continue
        if nombre_archivo.lower() == "bomba.png":
            continue  # la bomba se carga aparte, no es una fruta más

        ruta = os.path.join(carpeta, nombre_archivo)
        try:
            datos = np.fromfile(ruta, dtype=np.uint8)
            img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
        except Exception as e:
            print(f"[AVISO] No se pudo leer '{nombre_archivo}': {e}")
            continue

        if img is None:
            print(f"[AVISO] No se pudo decodificar '{nombre_archivo}', se omite.")
            continue

        # Si la imagen no tiene canal alfa (no es transparente), se le agrega
        # uno completamente opaco para que el resto del código sea uniforme.
        if img.shape[2] == 3:
            alfa = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
            img = np.concatenate([img, alfa], axis=2)

        # Redimensionar manteniendo proporción, encajando en tamano_base x tamano_base
        h, w = img.shape[:2]
        escala = tamano_base / max(h, w)
        nuevo_w, nuevo_h = max(1, int(w * escala)), max(1, int(h * escala))
        img = cv2.resize(img, (nuevo_w, nuevo_h), interpolation=cv2.INTER_AREA)

        frutas_img.append(img)

    if frutas_img:
        print(f"[OK] {len(frutas_img)} frutas cargadas desde '{carpeta}'.")
    else:
        print(f"[AVISO] La carpeta '{carpeta}' no tiene imágenes válidas. Se usarán círculos.")

    return frutas_img


def _log_ruta_assets(carpeta):
    print(f"[INFO] Buscando frutas en: {os.path.abspath(carpeta)}")
    if os.path.isdir(carpeta):
        print(f"[INFO] Archivos encontrados: {os.listdir(carpeta)}")
    else:
        print("[INFO] Esa carpeta no existe. Revisa el nombre/ubicación.")


def cargar_imagen_bomba(carpeta, tamano_base=TAMANO_BASE):
    """Carga 'bomba.png' desde la carpeta de assets. Devuelve None si no existe."""
    ruta = os.path.join(carpeta, "bomba.png")
    if not os.path.exists(ruta):
        print(f"[AVISO] No se encontró 'bomba.png' en {carpeta}. No habrá bombas en el juego.")
        return None

    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    except Exception as e:
        print(f"[AVISO] No se pudo leer 'bomba.png': {e}")
        return None

    if img is None:
        print("[AVISO] No se pudo decodificar 'bomba.png'.")
        return None

    if img.shape[2] == 3:
        alfa = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alfa], axis=2)

    h, w = img.shape[:2]
    escala = tamano_base / max(h, w)
    nuevo_w, nuevo_h = max(1, int(w * escala)), max(1, int(h * escala))
    img = cv2.resize(img, (nuevo_w, nuevo_h), interpolation=cv2.INTER_AREA)

    print("[OK] Imagen de bomba cargada.")
    return img


def overlay_png(fondo, overlay_bgra, cx, cy, escala=1.0):
    """
    Dibuja overlay_bgra (imagen con canal alfa) centrada en (cx, cy) sobre
    'fondo', respetando la transparencia. Devuelve el radio efectivo usado
    (para detección de colisiones).
    """
    if escala != 1.0:
        h0, w0 = overlay_bgra.shape[:2]
        nw, nh = max(1, int(w0 * escala)), max(1, int(h0 * escala))
        overlay_bgra = cv2.resize(overlay_bgra, (nw, nh), interpolation=cv2.INTER_AREA)

    h, w = overlay_bgra.shape[:2]
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = x1 + w, y1 + h

    bg_h, bg_w = fondo.shape[:2]

    # Recorte contra los bordes del frame
    ox1, oy1 = max(0, -x1), max(0, -y1)
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(bg_w, x2), min(bg_h, y2)

    if x1c >= x2c or y1c >= y2c:
        return max(w, h) / 2  # fuera de pantalla, no se dibuja

    ow, oh = x2c - x1c, y2c - y1c
    recorte = overlay_bgra[oy1:oy1 + oh, ox1:ox1 + ow]

    alfa = recorte[:, :, 3:4].astype(np.float32) / 255.0
    color = recorte[:, :, :3].astype(np.float32)

    region = fondo[y1c:y2c, x1c:x2c].astype(np.float32)
    fondo[y1c:y2c, x1c:x2c] = (color * alfa + region * (1 - alfa)).astype(np.uint8)

    return max(w, h) / 2


# --- LÓGICA DEL JUEGO (FRUTAS CAYENDO) ---
def generar_fruta(w, h, frutas_img, bomba_img, config_nivel):
    x = random.randint(50, w - 50)
    y = -50  # Comienzan por ARRIBA
    velocidad_y = random.randint(config_nivel["vy_min"], config_nivel["vy_max"])
    escala = config_nivel["escala"]

    # ¿Toca generar una bomba en vez de una fruta?
    es_bomba = bomba_img is not None and random.random() < config_nivel.get("bomba_prob", 0.0)

    if es_bomba:
        radio_aprox = int(max(bomba_img.shape[0], bomba_img.shape[1]) * escala / 2)
        return {
            'x': x, 'y': y, 'vy': velocidad_y, 'img': bomba_img, 'escala': escala,
            'radio': radio_aprox, 'color': None, 'activa': True, 'es_bomba': True,
        }

    if frutas_img:
        img = random.choice(frutas_img)
        radio_aprox = int(max(img.shape[0], img.shape[1]) * escala / 2)
        return {
            'x': x, 'y': y, 'vy': velocidad_y, 'img': img, 'escala': escala,
            'radio': radio_aprox, 'color': None, 'activa': True, 'es_bomba': False,
        }
    else:
        # Respaldo: círculo de color si no hay imágenes cargadas
        radio = int(30 * escala)
        color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        return {
            'x': x, 'y': y, 'vy': velocidad_y, 'img': None, 'escala': escala,
            'radio': radio, 'color': color, 'activa': True, 'es_bomba': False,
        }


# --- PROCESAMIENTO DEL CUERPO ---
def obtener_puntos_interaccion(landmarks, ancho, alto):
    puntos = []
    if not landmarks:
        return puntos

    # --- Mano Izquierda (Centro de la Palma) ---
    if landmarks[15].visibility > 0.5:
        if landmarks[19].visibility > 0.5:
            cx = int(((landmarks[15].x + landmarks[19].x) / 2) * ancho)
            cy = int(((landmarks[15].y + landmarks[19].y) / 2) * alto)
        else:
            cx, cy = int(landmarks[15].x * ancho), int(landmarks[15].y * alto)
        puntos.append((cx, cy))

    # --- Mano Derecha (Centro de la Palma) ---
    if landmarks[16].visibility > 0.5:
        if landmarks[20].visibility > 0.5:
            cx = int(((landmarks[16].x + landmarks[20].x) / 2) * ancho)
            cy = int(((landmarks[16].y + landmarks[20].y) / 2) * alto)
        else:
            cx, cy = int(landmarks[16].x * ancho), int(landmarks[16].y * alto)
        puntos.append((cx, cy))

    # --- Codos (13, 14), Rodillas (25, 26) y Pies (31, 32) ---
    puntos_extra = [13, 14, 25, 26, 31, 32]
    for idx in puntos_extra:
        lm = landmarks[idx]
        if lm.visibility > 0.5:
            puntos.append((int(lm.x * ancho), int(lm.y * alto)))

    return puntos


# --- AUDIO (MÚSICA DE FONDO Y SONIDO DE CORTE) ---
def inicializar_audio():
    """
    Inicia pygame.mixer, pone la música de fondo en bucle infinito y
    precarga el sonido de corte. Si algo falla (falta pygame, no hay
    archivos, etc.) el juego sigue funcionando en silencio.
    Devuelve (audio_disponible, sonido_corte).
    """
    try:
        pygame.mixer.init()
    except Exception as e:
        print(f"[AVISO] No se pudo inicializar el audio: {e}")
        return False, None

    if os.path.exists(RUTA_MUSICA):
        try:
            pygame.mixer.music.load(RUTA_MUSICA)
            pygame.mixer.music.play(-1)  # -1 = bucle infinito
            print(f"[OK] Reproduciendo música en bucle: {RUTA_MUSICA}")
        except Exception as e:
            print(f"[AVISO] No se pudo reproducir la música: {e}")
    else:
        print(f"[AVISO] No se encontró el archivo de música: {RUTA_MUSICA}")

    sonido_corte = None
    if os.path.exists(RUTA_CORTE):
        try:
            sonido_corte = pygame.mixer.Sound(RUTA_CORTE)
        except Exception as e:
            print(f"[AVISO] No se pudo cargar el sonido de corte: {e}")
    else:
        print(f"[AVISO] No se encontró el sonido de corte: {RUTA_CORTE}")

    return True, sonido_corte


# --- PANTALLA DE SELECCIÓN DE NIVEL ---
def dibujar_menu(frame, nivel_seleccionado, nivel_desbloqueado, w, h):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    cv2.putText(frame, "SELECCIONA UN NIVEL", (w // 2 - 260, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)

    y0 = 140
    for nivel_id in sorted(NIVELES.keys()):
        cfg = NIVELES[nivel_id]
        desbloqueado = nivel_id <= nivel_desbloqueado
        y = y0 + (nivel_id - 1) * 55

        if not desbloqueado:
            texto = f"  {nivel_id}. {cfg['nombre']}  (bloqueado)"
            color = (120, 120, 120)
        elif nivel_id == nivel_seleccionado:
            texto = f"> {nivel_id}. {cfg['nombre']} <"
            color = (0, 255, 255)
        else:
            texto = f"  {nivel_id}. {cfg['nombre']}"
            color = (200, 200, 200)

        cv2.putText(frame, texto, (w // 2 - 200, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.putText(frame, "Flechas ARRIBA/ABAJO para elegir  |  'O' para jugar  |  ESC para salir",
                (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


# --- FUNCIÓN PRINCIPAL ---
def main():
    model_path = ensure_model()
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=res_callback
    )

    landmarker = vision.PoseLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)

    _log_ruta_assets(ASSETS_DIR)
    frutas_img = cargar_frutas_assets(ASSETS_DIR)
    bomba_img = cargar_imagen_bomba(ASSETS_DIR)

    audio_disponible, sonido_corte = inicializar_audio()

    # --- VARIABLES DE ESTADO Y CONTROL ---
    # estado: "menu" -> "jugando" -> "terminado" -> (menu o siguiente nivel)
    estado = "menu"

    nivel_seleccionado = 1          # nivel resaltado en el menú
    nivel_actual = 1                # nivel que se está jugando
    nivel_desbloqueado = NIVEL_MAXIMO  # todos los niveles disponibles desde el inicio

    tiempo_inicio = 0
    duracion_maxima = 60
    tiempo_restante = duracion_maxima

    # Variables del juego
    score = 0
    frutas = []
    puntos_interaccion = []
    nivel_superado = False
    perdido_por_bomba = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # --- LÓGICA DEL TEMPORIZADOR ---
        if estado == "jugando":
            tiempo_actual = time.time()
            tiempo_transcurrido = tiempo_actual - tiempo_inicio
            tiempo_restante = max(0, duracion_maxima - int(tiempo_transcurrido))

            if tiempo_restante == 0:
                estado = "terminado"
                frutas = []
                perdido_por_bomba = False
                nivel_superado = score >= NIVELES[nivel_actual]["meta"]
                # Solo se desbloquea el siguiente nivel si de verdad se superó este
                if nivel_superado and nivel_actual < NIVEL_MAXIMO:
                    nivel_desbloqueado = max(nivel_desbloqueado, nivel_actual + 1)

        # --- PROCESAMIENTO ASÍNCRONO ---
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        landmarker.detect_async(mp_image, time.time_ns() // 1_000_000)

        if result_list:
            result = result_list.pop(0)
            puntos_interaccion = []
            if result.pose_landmarks:
                for landmarks in result.pose_landmarks:
                    puntos_interaccion = obtener_puntos_interaccion(landmarks, w, h)

                    for punto in puntos_interaccion:
                        cv2.circle(frame, punto, RADIO_PUNTOS_INTERACCION, (0, 255, 255), cv2.FILLED)

        # --- LÓGICA DE CAÍDA, DIBUJO Y COLISIONES ---
        if estado == "jugando":
            config_nivel = NIVELES[nivel_actual]
            bomba_detonada = False

            for fruta in frutas:
                if fruta['activa']:
                    fruta['y'] += fruta['vy']

                    if fruta['img'] is not None:
                        radio_real = overlay_png(frame, fruta['img'], fruta['x'], fruta['y'], fruta['escala'])
                        fruta['radio'] = radio_real
                    else:
                        cv2.circle(frame, (fruta['x'], fruta['y']), fruta['radio'], fruta['color'], cv2.FILLED)

                    for punto in puntos_interaccion:
                        distancia = math.hypot(punto[0] - fruta['x'], punto[1] - fruta['y'])
                        if distancia < (fruta['radio'] + RADIO_PUNTOS_INTERACCION):
                            fruta['activa'] = False
                            if fruta.get('es_bomba'):
                                bomba_detonada = True
                            else:
                                score += nivel_actual  # niveles más altos dan más puntos
                                if audio_disponible and sonido_corte is not None:
                                    sonido_corte.play()
                            break

                    if fruta['y'] > h + 50:
                        fruta['activa'] = False

            frutas = [f for f in frutas if f['activa']]

            if bomba_detonada:
                # Cortar una bomba termina la partida al instante
                estado = "terminado"
                nivel_superado = False
                perdido_por_bomba = True
                frutas = []
            else:
                if random.random() < config_nivel["spawn_prob"]:
                    frutas.append(generar_fruta(w, h, frutas_img, bomba_img, config_nivel))

        # --- INTERFAZ VISUAL ---
        if estado == "menu":
            dibujar_menu(frame, nivel_seleccionado, nivel_desbloqueado, w, h)

        elif estado == "terminado":
            meta = NIVELES[nivel_actual]["meta"]
            cv2.rectangle(frame, (0, h // 2 - 80), (w, h // 2 + 110), (0, 0, 0), -1)

            if perdido_por_bomba:
                cv2.putText(frame, "BOOM! PERDISTE", (50, h // 2 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.putText(frame, f"Cortaste una bomba en el nivel {NIVELES[nivel_actual]['nombre']}  -  Puntos: {score}",
                            (50, h // 2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, "'P' Reintentar  |  'M' Menu",
                            (50, h // 2 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            elif nivel_superado:
                cv2.putText(frame, "NIVEL SUPERADO", (50, h // 2 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, f"Nivel: {NIVELES[nivel_actual]['nombre']}  -  Puntuacion: {score} / Meta: {meta}",
                            (50, h // 2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                if nivel_actual < NIVEL_MAXIMO:
                    cv2.putText(frame, "'N' Siguiente nivel  |  'P' Repetir  |  'M' Menu",
                                (50, h // 2 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                else:
                    cv2.putText(frame, "Nivel maximo superado!  'P' Repetir  |  'M' Menu",
                                (50, h // 2 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            else:
                cv2.putText(frame, "NIVEL NO SUPERADO", (50, h // 2 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
                cv2.putText(frame, f"Nivel: {NIVELES[nivel_actual]['nombre']}  -  Puntuacion: {score} / Meta: {meta}",
                            (50, h // 2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(frame, "Te falto puntaje.  'P' Reintentar  |  'M' Menu",
                            (50, h // 2 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        else:  # jugando
            cv2.putText(frame, f"Tiempo: {tiempo_restante}s", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.putText(frame, f"Puntos: {score} / Meta: {NIVELES[nivel_actual]['meta']}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            cv2.putText(frame, f"Nivel {nivel_actual}: {NIVELES[nivel_actual]['nombre']}",
                        (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, "Presiona 'P' para volver al menu",
                        (w - 420, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Full Body Action", frame)

        # --- TECLADO ---
        tecla = cv2.waitKey(1) & 0xFF

        if tecla == 27:  # ESC
            break

        if estado == "menu":
            if tecla == 82 or tecla == ord('w'):  # flecha arriba
                nivel_seleccionado = max(1, nivel_seleccionado - 1)
            elif tecla == 84 or tecla == ord('s'):  # flecha abajo
                nivel_seleccionado = min(NIVEL_MAXIMO, nivel_seleccionado + 1)
            elif ord('1') <= tecla <= ord('9'):
                candidato = tecla - ord('0')
                if candidato in NIVELES:
                    nivel_seleccionado = candidato
            elif tecla == ord('o') or tecla == ord('O'):
                if nivel_seleccionado <= nivel_desbloqueado:
                    nivel_actual = nivel_seleccionado
                    estado = "jugando"
                    tiempo_inicio = time.time()
                    score = 0
                    frutas = []

        elif estado == "terminado":
            if tecla == ord('n') or tecla == ord('N'):
                if nivel_superado and nivel_actual < NIVEL_MAXIMO:
                    nivel_actual += 1
                    nivel_seleccionado = nivel_actual
                    estado = "jugando"
                    tiempo_inicio = time.time()
                    score = 0
                    frutas = []
                    perdido_por_bomba = False
            elif tecla == ord('p') or tecla == ord('P'):
                estado = "jugando"
                tiempo_inicio = time.time()
                score = 0
                frutas = []
                perdido_por_bomba = False
            elif tecla == ord('m') or tecla == ord('M'):
                estado = "menu"
                nivel_seleccionado = nivel_actual

        elif estado == "jugando":
            if tecla == ord('p') or tecla == ord('P'):
                estado = "menu"
                nivel_seleccionado = nivel_actual
                score = 0
                frutas = []
                tiempo_restante = duracion_maxima

    cap.release()
    cv2.destroyAllWindows()
    if audio_disponible:
        pygame.mixer.music.stop()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()