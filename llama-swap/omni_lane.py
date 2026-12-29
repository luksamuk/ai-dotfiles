#!/usr/bin/env python3
"""omni_lane.py — ponte OpenAI-compativel pro llama-omni-server (MiniCPM-o 5.5).

O llama-omni-server (llama.cpp-omni) NAO tem /v1/chat/completions: ele fala um
protocolo de stream proprio (/v1/stream/omni_init -> /v1/stream/prefill ->
/v1/stream/decode SSE) + WebSocket /backend duplex. Esta ponte expoe o minimo
OpenAI que o llama-swap (e o painel Playground) usam:

  GET  /health              -> 200 {"status":"ok"} (so quando o engine respondeu health)
  GET  /v1/models           -> lista minima (id do modelo)
  POST /v1/chat/completions -> stream (SSE) ou nao; texto + imagem (image_url data URL/base64)
  GET  /metrics             -> Prometheus (contadores)

Fluxo por request (sessao unica, LOCK):
  omni_init(media_type 1|2) -> prefill cnt=0 (system prompt / ref audio)
  -> prefill cnt=1 (texto do usuario; historico injetado com <|im_start|>/<|im_end|>,
     eval_string tokeniza com parse_special=true) -> decode SSE -> resposta.

Spawna o llama-omni-server como filho (porta interna livre) e mata no exit.
Sem dependencias fora da stdlib (http.server + urllib).

Uso (lane llama-swap):
  python3 omni_lane.py --port ${PORT} \
      --engine ~/git/llama.cpp-omni/build/bin/llama-omni-server \
      --model ~/.llama-models/minicpm-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf \
      --ctx 16384 --n-cpu-moe 40 --ngl 99 --threads 8
"""
import argparse
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
LOCK = threading.Lock()
STATE = {
    "engine": None,        # subprocess.Popen
    "engine_port": None,
    "engine_ready": False,
    "log": None,
    "last_err": None,
    "started": time.time(),
    "requests": 0,
    "errors": 0,
    "last_dur": 0.0,
    "last_media_type": None,
}
IMG_DIR = tempfile.mkdtemp(prefix="omni-lane-img-")


def log(*a):
    print("[omni-lane]", *a, flush=True)


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _engine_url(path):
    return "http://127.0.0.1:%d%s" % (STATE["engine_port"], path)


def _post(path, body, timeout=1200):
    req = urllib.request.Request(
        _engine_url(path), data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(path, timeout=10):
    with urllib.request.urlopen(_engine_url(path), timeout=timeout) as r:
        return r.status, r.read().decode()


def engine_start():
    """Spawn llama-omni-server (uma vez) e espera o /v1/health."""
    if STATE["engine"] is not None and STATE["engine"].poll() is None:
        return
    port = _free_port()
    STATE["engine_port"] = port
    cmd = [ARGS.engine, "-m", ARGS.model,
           "-ngl", str(ARGS.ngl), "--n-cpu-moe", str(ARGS.n_cpu_moe),
           "-c", str(ARGS.ctx), "-b", "2048", "-ub", "512",
           "-t", str(ARGS.threads),
           "--temp", str(ARGS.temp), "--top-p", str(ARGS.top_p), "--top-k", str(ARGS.top_k),
           "--host", "127.0.0.1", "--port", str(port)]
    logf = open(ARGS.engine_log, "ab") if ARGS.engine_log else subprocess.DEVNULL
    log("spawn engine:", " ".join(cmd))
    env = os.environ.copy()
    # (OMNI_VISION_CPU=1 e OMNI_APM_CPU=1 quebram no fork: GGML_ASSERT cur_backend_id / backend sched)
    STATE["engine"] = subprocess.Popen(
        cmd, cwd=ARGS.engine_cwd, stdout=logf, stderr=logf,
        stdin=subprocess.DEVNULL, env=env)
    # espera o health do engine
    t0 = time.time()
    while time.time() - t0 < 300:
        if STATE["engine"].poll() is not None:
            STATE["last_err"] = "engine morreu no boot (rc=%s)" % STATE["engine"].returncode
            log(STATE["last_err"])
            return
        try:
            st, _ = _get("/v1/health", timeout=3)
            if st == 200:
                STATE["engine_ready"] = True
                log("engine pronto (porta %d, %.1fs)" % (port, time.time() - t0))
                if ARGS.demo:
                    demo_start()
                return
        except Exception:
            pass
        time.sleep(1.0)
    STATE["last_err"] = "engine nao respondeu health em 300s"


def engine_ensure():
    if STATE["engine"] is None or STATE["engine"].poll() is not None:
        STATE["engine_ready"] = False
        engine_start()
    if not STATE["engine_ready"]:
        raise RuntimeError(STATE["last_err"] or "engine nao pronto")


# --------------------------------------------------------------------------
# demo: painel MiniCPM-o-Demo (gateway + worker + frontend) pendurado na lane

def _spawn_child(name, cmd, cwd=None):
    """Spawna um filho do demo em sessao propria (killpg no cleanup)."""
    logdir = os.path.dirname(ARGS.engine_log) if ARGS.engine_log else tempfile.gettempdir()
    path = os.path.join(logdir, "omni-demo-%s.log" % name)
    f = open(path, "ab")
    p = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=f,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    STATE.setdefault("demo_pids", []).append(p)
    log("demo: %s pid=%d" % (name, p.pid))
    return p


def demo_start():
    """omni_init duplex (tts/t2w na CPU p/ caber em 6GB) + gateway + worker + app."""
    try:
        d = ARGS.demo_dir
        body = {"media_type": 2, "duplex_mode": True, "use_tts": True,
                "fc_mode": False, "vision_backend": "metal",
                "output_dir": os.path.join(tempfile.gettempdir(), "omni-demo-out")}
        if ARGS.demo_tts_cpu:
            body["tts_gpu_layers"] = 0
            body["token2wav_device"] = "cpu"
        _post("/v1/stream/omni_init", body)
        STATE["demo_ready"] = True
        log("demo: omni_init duplex ok")
        py = ARGS.demo_python
        _spawn_child("gateway", [py, os.path.join(d, "cpp/gateway.py"),
                                 "--host", "127.0.0.1", "--port", str(ARGS.demo_gateway_port),
                                 "--internal-host", "127.0.0.1",
                                 "--internal-port", str(ARGS.demo_gateway_internal_port)])
        gw = "http://127.0.0.1:%d/v1/models" % ARGS.demo_gateway_port
        t0 = time.time()
        while time.time() - t0 < 60:
            try:
                urllib.request.urlopen(gw, timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        _spawn_child("worker", [py, os.path.join(d, "cpp/worker.py"),
                                "--host", "127.0.0.1", "--port", str(ARGS.demo_worker_port),
                                "--backend-server-url", "http://127.0.0.1:%d" % STATE["engine_port"],
                                "--gateway-url", "http://127.0.0.1:%d" % ARGS.demo_gateway_internal_port])
        _spawn_child("app", ["bash", os.path.join(d, "app/start.sh"), "local",
                             str(ARGS.demo_web_port),
                             "ws://127.0.0.1:%d/v1/realtime" % ARGS.demo_gateway_port,
                             "--disable-fc"], cwd=os.path.join(d, "app"))
        log("demo: painel em http://127.0.0.1:%d" % ARGS.demo_web_port)
    except Exception as e:
        log("demo_start erro:", repr(e))
        STATE["last_err"] = "demo: %s" % e


def demo_stop():
    for p in STATE.get("demo_pids", []):
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(0.5)
    for p in STATE.get("demo_pids", []):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    STATE["demo_pids"] = []
    STATE["demo_ready"] = False


def _sigterm(signum, frame):
    log("sinal %d: encerrando demo + engine" % signum)
    try:
        demo_stop()
    except Exception:
        pass
    try:
        if STATE.get("engine") is not None and STATE["engine"].poll() is None:
            STATE["engine"].terminate()
    except Exception:
        pass
    os._exit(0)


# --------------------------------------------------------------------------
# mensagens OpenAI -> texto com tokens de papel + imagens

def _content_parts(c):
    if c is None:
        return [], [], []
    if isinstance(c, str):
        return [c], [], []
    texts, imgs, audios = [], [], []
    if isinstance(c, list):
        for p in c:
            if not isinstance(p, dict):
                continue
            t = p.get("type")
            if t == "text":
                texts.append(p.get("text", ""))
            elif t in ("image_url", "image"):
                iu = p.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else (iu or p.get("url"))
                if url:
                    imgs.append(url)
            elif t in ("input_audio", "audio"):
                ia = p.get("input_audio") or p.get("audio") or {}
                if isinstance(ia, dict) and ia.get("data"):
                    audios.append((ia.get("data"), ia.get("format") or "wav"))
    return texts, imgs, audios


def _save_audio(b64_data, fmt, idx=0):
    raw = base64.b64decode(b64_data)
    ext = (fmt or "wav").lower().replace("x-wav", "wav")
    path = os.path.join(IMG_DIR, "aud_%d_%s.%s" % (int(time.time()), idx, ext))
    with open(path, "wb") as f:
        f.write(raw)
    return path


def _save_image(url, idx):
    """Devolve caminho de arquivo local de uma image_url (data URL ou http)."""
    import io
    if url.startswith("data:"):
        head, _, b64 = url.partition(",")
        raw = base64.b64decode(b64)
        ext = ".png" if "png" in head else ".jpg"
    elif url.startswith("http"):
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read()
        ext = ".png" if url.lower().endswith(".png") else ".jpg"
    else:
        # caminho local
        if os.path.exists(url):
            return url
        raise ValueError("image_url invalida")
    path = os.path.join(IMG_DIR, "img_%d_%s%s" % (int(time.time()), idx, ext))
    with open(path, "wb") as f:
        f.write(raw)
    return path


def build_turn_text(messages):
    """Flattena o historico: primeiro user cru (estado apos system prompt =
    '<|im_start|>user\\n'), depois '<|im_end|>\\n<|im_start|>{role}\\n' + conteudo.
    Devolve (text, images, audios)."""
    system_texts = []
    turns = []
    for m in messages:
        role = m.get("role", "user")
        texts, imgs, auds = _content_parts(m.get("content"))
        t = "".join(texts).strip()
        if role == "system":
            if t:
                system_texts.append(t)
            continue
        if role not in ("user", "assistant"):
            role = "user"
        turns.append((role, t, imgs, auds))
    if not turns:
        turns = [("user", "", [], [])]
    first = True
    text = ""
    images = []
    audios = []
    for role, t, imgs, auds in turns:
        if first:
            first = False
            pre = ""
            if system_texts:
                pre = "\n".join(system_texts) + "\n\n"
            text += pre + t
        else:
            text += "<|im_end|>\n<|im_start|>%s\n" % role + t
        images.extend(imgs)
        audios.extend(auds)
    if turns[-1][0] != "user":
        text += "<|im_end|>\n<|im_start|>user\n"
    return text, images, audios


def run_turn(text, images, audios=None):
    """omni_init + prefill 0 + prefill 1 (+imagem/audio) + decode. Devolve (content, meta)."""
    audios = audios or []
    media_type = 2 if images else 1
    r = _post("/v1/stream/omni_init", {
        "media_type": media_type, "use_tts": False,
        "duplex_mode": False, "fc_mode": False})
    r = _post("/v1/stream/prefill", {"audio_path_prefix": "", "cnt": 0})
    body = {"audio_path_prefix": "", "cnt": 1, "text": text}
    if images:
        body["img_path_prefix"] = _save_image(images[-1], 0)
    if audios:
        body["audio_path_prefix"] = _save_audio(audios[-1][0], audios[-1][1], 0)
    r = _post("/v1/stream/prefill", body)

    # decode SSE
    req = urllib.request.Request(
        _engine_url("/v1/stream/decode"),
        data=json.dumps({"stream": True}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    pieces = []
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=ARGS.decode_timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            c = ev.get("content") or ""
            if c and not ev.get("is_listen"):
                pieces.append(c)
            if ev.get("stop"):
                break
    content = "".join(pieces)
    meta = {"media_type": media_type, "dur": round(time.time() - t0, 2)}
    return content, meta


# --------------------------------------------------------------------------
# TTS (OpenAI /v1/audio/speech)

def run_tts(text):
    """omni_init(use_tts) -> prefill text -> decode -> junta os wav chunks (mono 24k)."""
    import glob
    import io
    import re
    import wave
    outdir = tempfile.mkdtemp(prefix="omni-tts-")
    _post("/v1/stream/omni_init", {
        "media_type": 1, "use_tts": True, "duplex_mode": False,
        "fc_mode": False, "output_dir": outdir})
    _post("/v1/stream/prefill", {"audio_path_prefix": "", "cnt": 0})
    _post("/v1/stream/prefill", {"audio_path_prefix": "", "cnt": 1, "text": text})
    _post("/v1/stream/decode", {"stream": False}, timeout=1200)
    wavdir = os.path.join(outdir, "round_000", "tts_wav")
    flag = os.path.join(wavdir, "generation_done.flag")
    t0 = time.time()
    while time.time() - t0 < 180 and not os.path.exists(flag):
        time.sleep(0.5)
    merged = os.path.join(wavdir, "tts_output_merged.wav")
    if os.path.exists(merged) and os.path.getsize(merged) > 0:
        with open(merged, "rb") as f:
            return f.read()
    chunks = sorted(glob.glob(os.path.join(wavdir, "wav_*.wav")),
                    key=lambda q: int(re.search(r"wav_(\d+)\.wav$", q).group(1)))
    if not chunks:
        raise RuntimeError("TTS nao gerou wav (dir %s)" % wavdir)
    buf = io.BytesIO()
    w = None
    for c in chunks:
        with wave.open(c, "rb") as r:
            if w is None:
                w = wave.open(buf, "wb")
                w.setnchannels(r.getnchannels())
                w.setsampwidth(r.getsampwidth())
                w.setframerate(r.getframerate())
            w.writeframes(r.readframes(r.getnframes()))
    w.close()
    return buf.getvalue()


# --------------------------------------------------------------------------
# HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        if ARGS.verbose:
            log("http:", fmt % a)

    # -- helpers
    def _send_json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode() or "{}")

    def _handle_speech(self):
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json(400, {"error": {"message": "json invalido: %s" % e}})
            return
        text = (body.get("input") or "").strip()
        if not text:
            self._send_json(400, {"error": {"message": "input e obrigatorio"}})
            return
        with LOCK:
            t0 = time.time()
            try:
                engine_ensure()
                audio = run_tts(text)
                STATE["requests"] += 1
                STATE["last_dur"] = round(time.time() - t0, 2)
            except Exception as e:
                STATE["errors"] += 1
                STATE["last_err"] = str(e)
                log("erro no TTS:", repr(e))
                self._send_json(500, {"error": {"message": str(e), "type": "omni_lane_error"}})
                return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(audio)))
        self.end_headers()
        self.wfile.write(audio)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            self._send_json(200, {"status": "ok", "model": ARGS.model_id,
                                  "demo": ("http://127.0.0.1:%d" % ARGS.demo_web_port) if ARGS.demo else None})
        elif p in ("/health", "/v1/health"):
            ok = STATE["engine_ready"] and STATE["engine"] is not None and STATE["engine"].poll() is None
            self._send_json(200 if ok else 503,
                            {"status": "ok" if ok else "loading",
                             "engine_ready": STATE["engine_ready"],
                             "err": STATE["last_err"]})
        elif p == "/v1/models":
            self._send_json(200, {"object": "list", "data": [
                {"id": ARGS.model_id, "object": "model",
                 "created": int(STATE["started"]), "owned_by": "llama-swap"}]})
        elif p == "/metrics":
            txt = ("# TYPE omni_lane_requests counter\nomni_lane_requests %d\n"
                   "omni_lane_errors %d\nomni_lane_last_duration_seconds %f\n" %
                   (STATE["requests"], STATE["errors"], STATE["last_dur"]))
            b = txt.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        p = self.path.split("?")[0]
        if p == "/v1/audio/speech":
            self._handle_speech()
            return
        if p != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        if ARGS.demo:
            self._send_json(503, {"error": {"message": "lane em modo demo: painel duplex em http://127.0.0.1:%d (chat OpenAI desligado)" % ARGS.demo_web_port, "type": "omni_demo_mode"}})
            return
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json(400, {"error": {"message": "json invalido: %s" % e}})
            return
        stream = bool(body.get("stream"))
        model = body.get("model") or ARGS.model_id
        messages = body.get("messages") or []
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        with LOCK:
            t0 = time.time()
            try:
                engine_ensure()
                text, images, audios = build_turn_text(messages)
                content, meta = run_turn(text, images, audios)
                STATE["requests"] += 1
                STATE["last_dur"] = round(time.time() - t0, 2)
                STATE["last_media_type"] = meta.get("media_type")
            except Exception as e:
                STATE["errors"] += 1
                STATE["last_err"] = str(e)
                log("erro no request:", repr(e))
                self._send_json(500, {"error": {"message": str(e), "type": "omni_lane_error"}})
                return

        if not stream:
            self._send_json(200, {
                "id": cid, "object": "chat.completion", "created": created,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
            })
            return

        # SSE OpenAI
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def chunk(delta, finish=None):
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        # emite em pedacos de ~64 chars pra dar streaming no painel
        step = 64
        for i in range(0, len(content), step):
            chunk({"content": content[i:i + step]})
        chunk({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-id", default="minicpm-o-5.5")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n-cpu-moe", type=int, default=40)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--engine-cwd", default=os.path.expanduser("~/git/llama.cpp-omni"))
    ap.add_argument("--engine-log", default=os.path.expanduser(
        "~/.local/state/ik-engine/llama-omni-server.log"))
    ap.add_argument("--decode-timeout", type=int, default=600)
    ap.add_argument("--verbose", action="store_true")
    # modo demo: em vez de so a API OpenAI, sobe tambem o painel MiniCPM-o-Demo
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-dir", default=os.path.expanduser("~/git/MiniCPM-o-Demo"))
    ap.add_argument("--demo-python", default="/usr/bin/python3")
    ap.add_argument("--demo-gateway-port", type=int, default=8066)
    ap.add_argument("--demo-gateway-internal-port", type=int, default=8067)
    ap.add_argument("--demo-worker-port", type=int, default=22465)
    ap.add_argument("--demo-web-port", type=int, default=9529)
    ap.add_argument("--demo-tts-cpu", action=argparse.BooleanOptionalAction, default=True,
                    help="TTS/token2wav na CPU (libera VRAM; default ON no 6GB)")
    ARGS = ap.parse_args()

    os.makedirs(os.path.dirname(ARGS.engine_log), exist_ok=True)
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)
    # boot do engine em background (health fica 503 ate pronto)
    threading.Thread(target=engine_start, daemon=True).start()

    log("bridge em http://%s:%d (model_id=%s, demo=%s)" % (
        ARGS.host, ARGS.port, ARGS.model_id, ARGS.demo))
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if STATE["engine"] is not None and STATE["engine"].poll() is None:
            STATE["engine"].terminate()


if __name__ == "__main__":
    main()
