import os
import io
import json
import base64
import binascii
import logging
import secrets
import threading
import time
import uuid
import wave
from collections import deque

import requests
from flask import Flask, request, jsonify, Response
from openai import OpenAI

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024
app.logger.setLevel(logging.INFO)

API_KEY = os.environ.get("OPENAI_API_KEY")
SECRETO_ESP32 = os.environ.get("ESP32_TOKEN")
if not API_KEY or not SECRETO_ESP32:
    raise RuntimeError("Faltan las variables de entorno OPENAI_API_KEY o ESP32_TOKEN")

client = OpenAI(api_key=API_KEY, timeout=30.0, max_retries=1)

# Modelos
MODELO_CHAT = "gpt-4o-mini"
MODELO_STT = "gpt-4o-mini-transcribe"
MODELO_TTS = "gpt-4o-mini-tts"
DETALLE_IMAGEN = "auto"

# Voz del TTS
VOZ_TTS = "coral"

INSTRUCCIONES_VOZ = (
    "Habla en español de México, con acento mexicano neutro. Usa un tono serio, "
    "sereno y respetuoso, a ritmo pausado y con dicción clara. No cantes, no "
    "alargues las vocales ni suenes a locutor o a publicidad."
)

# Audio de entrada (ESP32 -> servidor): PCM 16 kHz, 16 bits, mono, sin cabecera.
# Si llega un WAV completo (empieza con "RIFF"), se usa tal cual.
RATE_ENTRADA = 16000
# Audio de salida (TTS): PCM 24 kHz, 16 bits, mono (fijo en OpenAI).
RATE_SALIDA = 24000

# Límites
MAX_TEXTO_USUARIO = 2000
MAX_TEXTO_RESPUESTA = 300
MAX_IMAGEN_B64 = 1_400_000
MAX_AUDIO_B64 = 1_000_000  # ~23 s de PCM 16 kHz

# Memoria reciente (en RAM) y memoria a largo plazo
TURNOS_RECIENTES = 4              # intercambios que se envían completos al modelo
MENSAJES_PARA_RESUMEN = 10        # cada 10 mensajes nuevos se actualiza el resumen
MAX_RESUMEN = 800                 # caracteres del resumen
MAX_HECHOS = 25                   # cantidad máxima de hechos guardados
MEMORIA_ARCHIVO = os.environ.get("MEMORIA_ARCHIVO", "memoria_robot.json")

# Memoria en Google Drive mediante Apps Script. Si faltan, se usa el archivo local.
SCRIPT_URL = os.environ.get("GOOGLE_SCRIPT_URL")      # URL de la app web (termina en /exec)
SCRIPT_TOKEN = os.environ.get("GOOGLE_SCRIPT_TOKEN")  # la misma clave que pusiste en el script

# Cache de audios TTS en memoria (plan gratuito de Render)
AUDIO_TTL = 120
AUDIO_MAX_ENTRADAS = 3

SERVOS_NEUTRALES = [90] * 16
# (mínimo, máximo) de cada servo. Valores prudentes: ajústalos a tu robot.
# Deben coincidir con LIMITES_FW en el .ino.
LIMITES_SERVOS = [
    (45, 135), (70, 110),                                    # 0-1: cuello y torso
    (30, 150), (60, 150), (45, 135), (45, 135), (60, 120),   # 2-6: brazo derecho
    (30, 150), (30, 120), (45, 135), (45, 135), (60, 120),   # 7-11: brazo izquierdo
    (90, 90), (90, 90), (90, 90), (90, 90),                  # 12-15: piernas (fijas)
]
TEXTO_FALLBACK = "Hubo un problema. ¿Puedes repetirlo?"

SYSTEM_PROMPT_BASE = """
Eres un robot humanoide. No tienes nombre: no inventes uno y, si te lo
preguntan, responde que no tienes. Hablas en español mexicano, con un tono
serio, respetuoso y claro. Tutea a las personas. No hagas bromas, no uses
jerga ni groserías y evita las exclamaciones y los diminutivos.

Compórtate como una persona presente en la habitación: no hables todo el
tiempo. En cada turno decide si debes hablar o guardar silencio.

Habla (hablar = true) cuando:
- Se dirijan a ti o te hagan una pregunta.
- Llegue alguien o ocurra algo que sea importante mencionar.
- Lo que ves en la imagen haya cambiado de forma notable.

Guarda silencio (hablar = false) cuando:
- No se haya dicho nada, solo haya ruido o recibas "(el audio no se entendió)".
- Las personas conversen entre sí y no se dirijan a ti.
- Ya hayas comentado algo y no haya novedades.
- Hayas hablado hace poco y no tengas nada que agregar.

Si hay una imagen, describe únicamente lo que se ve. No inventes detalles.

Modo sueño (modo_sueno = true) solo cuando:
- Te pidan explícitamente que descanses, que te duermas o que apagues.
- Pasen varios minutos sin actividad ni voces y ya hayas hablado antes.
Sal del modo sueño (modo_sueno = false) cuando alguien te hable o llegue una persona.
En modo sueño, hablar debe ser false salvo que te llamen.

Tu cuerpo: eres un humanoide de pie con cabeza, torso, dos brazos y dos piernas,
movido por 16 servos. "Derecha" e "izquierda" son las tuyas. La lista "servos"
va en este orden (90 = posición de descanso):
0: cuello, girar la cabeza (menor = a tu derecha, mayor = a tu izquierda)
1: torso, inclinación lateral
2: hombro derecho, adelante/atrás (mayor = adelante)
3: hombro derecho, abrir el brazo (mayor = sube hacia el costado)
4: codo derecho (mayor = flexiona)
5: muñeca derecha, girar
6: muñeca derecha, subir/bajar
7: hombro izquierdo, adelante/atrás (menor = adelante)
8: hombro izquierdo, abrir el brazo (menor = sube hacia el costado)
9: codo izquierdo (menor = flexiona)
10: muñeca izquierda, girar
11: muñeca izquierda, subir/bajar
12: cadera derecha
13: rodilla derecha
14: cadera izquierda
15: rodilla izquierda

Cómo moverte:
- Acompaña lo que dices con gestos discretos y pausados.
- Las piernas (12 a 15) van siempre en 90 para no perder el equilibrio.
- Si modo_sueno es true, deja todos los servos en 90.

Devuelve EXCLUSIVAMENTE un objeto JSON con esta forma exacta:
{
    "modo_sueno": false,
    "hablar": true,
    "servos": [90, 90, 90, 90, 90, 90, 90, 90,
               90, 90, 90, 90, 90, 90, 90, 90],
    "texto_respuesta": "Buen día. ¿En qué puedo ayudarte?"
}

Reglas:
- modo_sueno es booleano.
- hablar es booleano.
- Si hablar es false, texto_respuesta debe ser una cadena vacía "".
- Si hablar es true, texto_respuesta es una frase corta de máximo 300 caracteres.
- servos es una lista de exactamente 16 enteros entre 0 y 180.
- Si no tienes información suficiente para mover un servo, usa 90.
"""

# Estado de memoria
_turnos = deque(maxlen=TURNOS_RECIENTES * 2)  # mensajes recientes, en RAM
_pendientes = []                               # mensajes aún no resumidos
_resumen = ""                                  # memoria a largo plazo
_hechos = []                                   # datos concretos recordados
_memoria_lock = threading.Lock()               # protege el estado en RAM
_archivo_lock = threading.Lock()               # protege la lectura y escritura de la memoria
_resumen_lock = threading.Lock()               # evita que dos resúmenes se pisen

_audios = {}  # id -> (momento de creación, bytes PCM)
_audios_lock = threading.Lock()


# ---------- Autorización y audio ----------

def autorizado(cabecera):
    # compare_digest con str falla con caracteres no ASCII; se compara en bytes.
    esperado = f"Bearer {SECRETO_ESP32}".encode("utf-8")
    recibido = (cabecera or "").encode("utf-8", errors="replace")
    return secrets.compare_digest(recibido, esperado)


def pcm_a_wav(pcm, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def transcribir(audio_b64):
    crudo = base64.b64decode(audio_b64, validate=True)
    wav = crudo if crudo[:4] == b"RIFF" else pcm_a_wav(crudo, RATE_ENTRADA)
    respuesta = client.audio.transcriptions.create(
        model=MODELO_STT,
        file=("audio.wav", wav, "audio/wav"),
        language="es",
    )
    return (respuesta.text or "").strip()


def sintetizar(texto):
    respuesta = client.audio.speech.create(
        model=MODELO_TTS,
        voice=VOZ_TTS,
        input=texto,
        instructions=INSTRUCCIONES_VOZ,
        response_format="pcm",
    )
    return respuesta.content


def guardar_audio(pcm):
    ahora = time.monotonic()
    with _audios_lock:
        vencidos = [k for k, (t, _) in _audios.items() if ahora - t > AUDIO_TTL]
        for k in vencidos:
            del _audios[k]
        while len(_audios) >= AUDIO_MAX_ENTRADAS:
            del _audios[next(iter(_audios))]  # el más antiguo
        aid = uuid.uuid4().hex
        _audios[aid] = (ahora, pcm)
        return aid


def obtener_audio(aid):
    with _audios_lock:
        entrada = _audios.get(aid)
        return entrada[1] if entrada else None


# ---------- Memoria a largo plazo (Google Drive o archivo local) ----------

_memoria_cargada = False  # evita pisar la memoria guardada si la lectura falló


def usa_drive():
    return bool(SCRIPT_URL and SCRIPT_TOKEN)


def llamar_script(accion, contenido=None):
    r = requests.post(
        SCRIPT_URL,
        json={"token": SCRIPT_TOKEN, "accion": accion, "contenido": contenido},
        timeout=20,
    )
    r.raise_for_status()
    respuesta = r.json()
    if not respuesta.get("ok"):
        raise RuntimeError(f"Apps Script rechazó la petición: {respuesta.get('error')}")
    return respuesta


def leer_datos():
    if usa_drive():
        texto = (llamar_script("leer").get("contenido") or "").strip()
    else:
        if not os.path.exists(MEMORIA_ARCHIVO):
            return {}
        with open(MEMORIA_ARCHIVO, "r", encoding="utf-8") as f:
            texto = f.read().strip()
    datos = json.loads(texto) if texto else {}
    if not isinstance(datos, dict):
        raise ValueError("La memoria no es un objeto JSON")
    return datos


def cargar_memoria():
    global _resumen, _hechos, _memoria_cargada
    try:
        with _archivo_lock:
            datos = leer_datos()
    except Exception:
        app.logger.exception("No se pudo leer la memoria")
        return False

    resumen = datos.get("resumen")
    hechos = datos.get("hechos")
    with _memoria_lock:
        if isinstance(resumen, str):
            _resumen = resumen[:MAX_RESUMEN]
        if isinstance(hechos, list):
            _hechos = [h[:200] for h in hechos if isinstance(h, str)][:MAX_HECHOS]
        _memoria_cargada = True
    app.logger.info("Memoria cargada: %d hechos", len(_hechos))
    return True


def guardar_memoria(resumen, hechos):
    datos = {
        "resumen": resumen,
        "hechos": hechos,
        "actualizado": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    contenido = json.dumps(datos, ensure_ascii=False, indent=2)
    with _archivo_lock:
        if usa_drive():
            llamar_script("guardar", contenido)
        else:
            tmp = MEMORIA_ARCHIVO + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(contenido)
            os.replace(tmp, MEMORIA_ARCHIVO)  # reemplazo atómico


def actualizar_resumen(pendientes):
    """Corre en un hilo aparte para no retrasar la respuesta al ESP32."""
    global _resumen, _hechos

    with _resumen_lock:
        if not _memoria_cargada and not cargar_memoria():
            # No se sobrescribe una memoria que no se pudo leer.
            # Los mensajes vuelven a la cola para intentarlo en el siguiente resumen.
            with _memoria_lock:
                _pendientes[:0] = pendientes
            return

        with _memoria_lock:
            resumen_actual = _resumen
            hechos_actuales = list(_hechos)

        conversacion = "\n".join(f"{m['role']}: {m['content']}" for m in pendientes)

        instrucciones = (
            "Eres el módulo de memoria de un robot humanoide. Actualiza el resumen y la lista de "
            "hechos con la conversación nueva. Devuelve EXCLUSIVAMENTE un objeto JSON "
            'con la forma {"resumen": "...", "hechos": ["...", "..."]}. '
            f"Reglas: el resumen tiene máximo {MAX_RESUMEN} caracteres; hay máximo "
            f"{MAX_HECHOS} hechos, cada uno breve y concreto (nombres, gustos, rutinas, "
            "temas pendientes, fechas importantes). Quita los hechos que ya no sean "
            "ciertos. No guardes transcripciones textuales, ruido ni detalles "
            "innecesarios de personas o de lo que se ve en la imagen. Si no hay nada "
            "útil nuevo, conserva el resumen anterior."
        )
        entrada = (
            f"Resumen actual: {resumen_actual or '(vacío)'}\n"
            f"Hechos actuales: {json.dumps(hechos_actuales, ensure_ascii=False)}\n"
            f"Conversación nueva:\n{conversacion}"
        )

        try:
            respuesta = client.chat.completions.create(
                model=MODELO_CHAT,
                messages=[
                    {"role": "system", "content": instrucciones},
                    {"role": "user", "content": entrada},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=500,
                temperature=0.2,
            )
            datos = json.loads(respuesta.choices[0].message.content or "{}")
        except Exception:
            app.logger.exception("Falló la actualización del resumen")
            return

        resumen = datos.get("resumen")
        hechos = datos.get("hechos")
        if not isinstance(resumen, str):
            resumen = resumen_actual
        if not isinstance(hechos, list):
            hechos = hechos_actuales
        resumen = resumen.strip()[:MAX_RESUMEN]
        hechos = [h.strip()[:200] for h in hechos if isinstance(h, str) and h.strip()][:MAX_HECHOS]

        with _memoria_lock:
            _resumen = resumen
            _hechos = hechos

        try:
            guardar_memoria(resumen, hechos)
        except Exception:
            app.logger.exception("No se pudo guardar la memoria")


def borrar_memoria():
    global _resumen, _hechos, _memoria_cargada
    with _resumen_lock:
        with _memoria_lock:
            _resumen = ""
            _hechos = []
            _turnos.clear()
            _pendientes.clear()
            _memoria_cargada = True
        guardar_memoria("", [])


# ---------- Normalización de la respuesta del modelo ----------

def normalizar_servos(valor):
    """Devuelve 16 enteros dentro de LIMITES_SERVOS, o None si la lista no es utilizable."""
    if not isinstance(valor, list) or len(valor) != 16:
        return None
    salida = []
    for v in valor:
        if isinstance(v, bool):
            return None
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if not isinstance(v, int):
            return None
        minimo, maximo = LIMITES_SERVOS[len(salida)]
        salida.append(max(minimo, min(maximo, v)))
    return salida


def resultado_neutral():
    return {
        "modo_sueno": False,
        "hablar": False,
        "servos": list(SERVOS_NEUTRALES),
        "texto_respuesta": "",
    }


def normalizar_resultado(crudo):
    """Devuelve (resultado, degradado). Nunca lanza excepciones."""
    if not isinstance(crudo, dict):
        return resultado_neutral(), True

    degradado = False

    modo = crudo.get("modo_sueno")
    if type(modo) is not bool:
        modo = False
        degradado = True

    hablar = crudo.get("hablar")
    if type(hablar) is not bool:
        hablar = False  # ante la duda, mejor callada
        degradado = True

    servos = normalizar_servos(crudo.get("servos"))
    if servos is None:
        servos = list(SERVOS_NEUTRALES)
        degradado = True

    if modo:
        servos = list(SERVOS_NEUTRALES)

    texto = crudo.get("texto_respuesta")
    if not isinstance(texto, str):
        texto = ""
        degradado = True
    texto = texto.strip()[:MAX_TEXTO_RESPUESTA]

    if not texto:
        hablar = False  # sin texto no hay nada que decir

    return {
        "modo_sueno": modo,
        "hablar": hablar,
        "servos": servos,
        "texto_respuesta": texto,
    }, degradado


def construir_system_prompt():
    with _memoria_lock:
        resumen = _resumen
        hechos = list(_hechos)

    if not resumen and not hechos:
        return SYSTEM_PROMPT_BASE

    partes = [SYSTEM_PROMPT_BASE, "\nLo que recuerdas de conversaciones anteriores:"]
    if resumen:
        partes.append(resumen)
    if hechos:
        partes.append("Hechos que recuerdas:")
        partes.extend(f"- {h}" for h in hechos)
    partes.append("Usa esta memoria con naturalidad, sin mencionar que es un archivo.")
    return "\n".join(partes)


def construir_mensajes(texto_usuario, imagen_b64):
    contenido = [{"type": "text", "text": texto_usuario}]
    if imagen_b64:
        contenido.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{imagen_b64}",
                "detail": DETALLE_IMAGEN,
            },
        })

    with _memoria_lock:
        recientes = list(_turnos)

    return [
        {"role": "system", "content": construir_system_prompt()},
        *recientes,
        {"role": "user", "content": contenido},
    ]


# ---------- Rutas ----------

@app.errorhandler(413)
def demasiado_grande(_):
    return jsonify({"error": "Petición demasiado grande"}), 413


@app.route("/", methods=["GET"])
def home():
    return "Acceso denegado", 403


@app.route("/interactuar", methods=["POST"])
def interactuar():
    if not autorizado(request.headers.get("Authorization", "")):
        return jsonify({"error": "No autorizado"}), 401

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON inválido"}), 400

    texto = data.get("texto") or ""
    imagen_b64 = data.get("imagen") or ""
    audio_b64 = data.get("audio") or ""
    quiere_voz = data.get("voz", True)

    if not isinstance(texto, str) or len(texto) > MAX_TEXTO_USUARIO:
        return jsonify({"error": "Texto inválido o demasiado largo"}), 400
    if not isinstance(imagen_b64, str):
        return jsonify({"error": "Imagen inválida"}), 400
    if not isinstance(audio_b64, str):
        return jsonify({"error": "Audio inválido"}), 400
    if not isinstance(quiere_voz, bool):
        return jsonify({"error": "Campo voz inválido"}), 400

    if imagen_b64:
        if len(imagen_b64) > MAX_IMAGEN_B64:
            return jsonify({"error": "Imagen demasiado grande"}), 413
        try:
            base64.b64decode(imagen_b64, validate=True)
        except (ValueError, binascii.Error):
            return jsonify({"error": "Base64 inválido en imagen"}), 400

    if audio_b64:
        if len(audio_b64) > MAX_AUDIO_B64:
            return jsonify({"error": "Audio demasiado largo"}), 413
        try:
            base64.b64decode(audio_b64, validate=True)
        except (ValueError, binascii.Error):
            return jsonify({"error": "Base64 inválido en audio"}), 400

    # STT: si llega audio, la transcripción reemplaza al texto
    transcripcion = None
    if audio_b64:
        try:
            transcripcion = transcribir(audio_b64)
        except Exception:
            app.logger.exception("Falló la transcripción")
            transcripcion = ""
        texto = transcripcion or "(el audio no se entendió)"

    texto_usuario = texto.strip() or "Hola"

    # Chat con visión
    crudo = None
    try:
        respuesta = client.chat.completions.create(
            model=MODELO_CHAT,
            messages=construir_mensajes(texto_usuario, imagen_b64),
            response_format={"type": "json_object"},
            max_completion_tokens=300,
            temperature=0.8,
        )
        contenido = respuesta.choices[0].message.content
        crudo = json.loads(contenido) if contenido else None
    except Exception:
        app.logger.exception("Falló la llamada al modelo; se usa respuesta neutral")

    resultado, degradado = normalizar_resultado(crudo)

    # Memoria: se guarda lo que escuchó aunque se haya quedado callada.
    # Las imágenes y el audio no se guardan, solo el texto.
    if not degradado:
        mensaje_usuario = {
            "role": "user",
            "content": texto_usuario + (" [mostró una imagen]" if imagen_b64 else ""),
        }
        nuevos = [mensaje_usuario]
        if resultado["hablar"]:
            nuevos.append({"role": "assistant", "content": resultado["texto_respuesta"]})

        disparar_resumen = None
        with _memoria_lock:
            _turnos.extend(nuevos)
            _pendientes.extend(nuevos)
            if len(_pendientes) >= MENSAJES_PARA_RESUMEN:
                disparar_resumen = list(_pendientes)
                _pendientes.clear()

        if disparar_resumen:
            threading.Thread(
                target=actualizar_resumen,
                args=(disparar_resumen,),
                daemon=True,
            ).start()

    # TTS: solo si el modelo decidió hablar
    audio_info = None
    if quiere_voz and resultado["hablar"]:
        try:
            pcm = sintetizar(resultado["texto_respuesta"])
            aid = guardar_audio(pcm)
            audio_info = {
                "url": f"/audio/{aid}",
                "formato": "pcm_s16le",
                "rate": RATE_SALIDA,
                "canales": 1,
            }
        except Exception:
            app.logger.exception("Falló el TTS; se responde sin audio")

    return jsonify({
        "status": "ok",
        "degradado": degradado,
        "transcripcion": transcripcion,
        "resultado": resultado,
        "audio": audio_info,
    }), 200


@app.route("/audio/<aid>", methods=["GET"])
def audio(aid):
    if not autorizado(request.headers.get("Authorization", "")):
        return jsonify({"error": "No autorizado"}), 401

    pcm = obtener_audio(aid)
    if pcm is None:
        return jsonify({"error": "Audio no encontrado o expirado"}), 404

    return Response(
        pcm,
        mimetype="application/octet-stream",
        headers={"Content-Length": str(len(pcm))},
    )


@app.route("/memoria", methods=["GET"])
def ver_memoria():
    if not autorizado(request.headers.get("Authorization", "")):
        return jsonify({"error": "No autorizado"}), 401
    with _memoria_lock:
        return jsonify({"resumen": _resumen, "hechos": list(_hechos)}), 200


@app.route("/memoria/borrar", methods=["POST"])
def olvidar():
    if not autorizado(request.headers.get("Authorization", "")):
        return jsonify({"error": "No autorizado"}), 401
    try:
        borrar_memoria()
    except Exception:
        app.logger.exception("No se pudo borrar la memoria guardada")
        return jsonify({"error": "No se pudo borrar la memoria guardada"}), 502
    return jsonify({"status": "ok", "mensaje": "Memoria borrada"}), 200


# Se carga una sola vez al arrancar el servidor (usar un solo worker en gunicorn)
cargar_memoria()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
