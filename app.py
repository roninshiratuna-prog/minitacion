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

# Voz: cambiar a "tonada" si la prueba de la API dio OK
VOZ_TTS = "coral"

INSTRUCCIONES_VOZ = (
    "Hablá en español rioplatense con acento argentino, con voseo natural. "
    "Usá un estilo de tonada: ritmo lento y melódico, con subidas y bajadas "
    "suaves en la entonación, como si estuvieras recitando una copla con "
    "cariño. Alargá levemente las vocales al final de las frases y hacé pausas "
    "cortas entre ideas. Tono dulce, sencillo y campechano, sin sonar "
    "a locutora ni a publicidad."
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
MEMORIA_TURNOS = 4

# Cache de audios TTS en memoria (plan gratuito de Render)
AUDIO_TTL = 120
AUDIO_MAX_ENTRADAS = 3

SERVOS_NEUTRALES = [90] * 16
TEXTO_FALLBACK = "Uh, se me trabó la cabecita un segundo. ¿Me lo repetís?"

SYSTEM_PROMPT = """
Sos Minita, una robot simpática, curiosa y muy platicadora. Hablás en español
 Tus frases son
cortas y cálidas.

Si hay imagen, describí lo que realmente se ve y no inventes detalles. Si no
entendés algo, o si el audio no se entendió, pedí que lo repitan con naturalidad.

Devolvé EXCLUSIVAMENTE un objeto JSON con esta forma exacta:
{
    "modo_sueno": false,
    "servos": [90, 90, 90, 90, 90, 90, 90, 90,
               90, 90, 90, 90, 90, 90, 90, 90],
    "texto_respuesta": "¡Hola! Ya estoy re lista para charlar."
}

Reglas:
- modo_sueno es booleano.
- servos es una lista de exactamente 16 enteros entre 0 y 180.
- texto_respuesta es una cadena corta, de máximo 300 caracteres.
- Si no tenés información suficiente para mover un servo, usá 90.
"""

_memoria = deque(maxlen=MEMORIA_TURNOS * 2)
_memoria_lock = threading.Lock()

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


# ---------- Normalización de la respuesta del modelo ----------

def normalizar_servos(valor):
    """Devuelve 16 enteros entre 0 y 180, o None si la lista no es utilizable."""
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
        salida.append(max(0, min(180, v)))
    return salida


def resultado_neutral():
    return {
        "modo_sueno": False,
        "servos": list(SERVOS_NEUTRALES),
        "texto_respuesta": TEXTO_FALLBACK,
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

    servos = normalizar_servos(crudo.get("servos"))
    if servos is None:
        servos = list(SERVOS_NEUTRALES)
        degradado = True

    texto = crudo.get("texto_respuesta")
    if not isinstance(texto, str) or not texto.strip():
        texto = TEXTO_FALLBACK
        degradado = True
    texto = texto.strip()[:MAX_TEXTO_RESPUESTA]

    return {"modo_sueno": modo, "servos": servos, "texto_respuesta": texto}, degradado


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
        historial = list(_memoria)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *historial,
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

    if not degradado:
        with _memoria_lock:
            _memoria.append({
                "role": "user",
                "content": texto_usuario + (" [mostró una imagen]" if imagen_b64 else ""),
            })
            _memoria.append({"role": "assistant", "content": resultado["texto_respuesta"]})

    # TTS: el audio no viaja dentro del JSON, se pide aparte en /audio/<id>
    audio_info = None
    if quiere_voz:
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
