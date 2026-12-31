#!/usr/bin/env python3
"""dreamlite2_lane.py — lane do DreamLite2 (ByteDance, 0.39B DiT mobile) pro llama-swap.

O DreamLite2 nao roda em llama.cpp nem em diffusers: o backend e o pacote proprio
`dreamlite2` (repo github.com/bytedance/DreamLite2; le safetensors direto). Este
wrapper carrega o DreamLite2MobilePipeline (bf16, 4 steps, sem CFG) uma vez e expoe
endpoints de imagem pro llama-swap subir/derrubar como qualquer lane — mesmo padrao
do julia2_lane.py.

Venv: usa o python do venv do `diffuse` (torch 2.14.1+cu130, diffusers 0.39.0,
accelerate 1.15.0) SEM criar venv novo. O transformers do venv (4.57.6) e velho
demais (o modelo exige Qwen3_5ForConditionalGeneration, >=5.16.1): o dir
~/.local/share/dreamlite2/tf5 tem transformers 5.27.1 + deps, injetado via
sys.path ANTES do import (isolado do resto do venv).

Endpoints:
  GET  /health                  -> 200 {"status":"ok", ...}
  GET  /v1/models               -> lista minima (id "dreamlite2")
  GET  /props                   -> {"model":"dreamlite2"}
  GET  /metrics                 -> Prometheus text
  POST /v1/images/generations   -> {"prompt","size"?,"n"?,"seed"?,"steps"?,"negative_prompt"?}
                                    (OpenAI images API; resposta b64_json)
  POST /v1/images/edits         -> multipart (image[]/image + prompt + size?/seed?/steps?)
                                    ou JSON {"prompt","image"/"images":[b64|data-url], ...}
                                    source = 1a imagem; demais = referencias (multi-ref)

Uso (lane):
  env -u PYTHONPATH ${dreamlite2_py} ${dreamlite2_lane} --port ${PORT} \
      --model-dir ${models_dir}/dreamlite2/DreamLite2-mobile
"""
import argparse
import base64
import io
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
STATS_LOCK = threading.Lock()
STATS = {"by": {}, "dur_sum": 0.0, "dur_count": 0, "errors": 0, "started": time.time()}
PIPE = None
TORCH = None
PIL_IMAGE = None
STATE = {}


def log(*a):
    sys.stderr.write("[dreamlite2-lane] " + " ".join(str(x) for x in a) + "\n")
    sys.stderr.flush()


def _record(path, code, dur):
    with STATS_LOCK:
        key = (path, str(code))
        STATS["by"][key] = STATS["by"].get(key, 0) + 1
        STATS["dur_sum"] += dur
        STATS["dur_count"] += 1
        if code >= 400:
            STATS["errors"] += 1


def _metrics_text():
    with STATS_LOCK:
        by = dict(STATS["by"])
        dur_sum, dur_count = STATS["dur_sum"], STATS["dur_count"]
        errors, started = STATS["errors"], STATS["started"]
    out = [
        "# HELP dreamlite2_requests_total HTTP requests handled by the dreamlite2 lane",
        "# TYPE dreamlite2_requests_total counter",
    ]
    for (path, code), v in sorted(by.items()):
        out.append('dreamlite2_requests_total{path="%s",code="%s"} %d' % (path.replace('"', ""), code, v))
    out += [
        "# HELP dreamlite2_request_duration_seconds_sum Sum of request handling seconds",
        "# TYPE dreamlite2_request_duration_seconds_sum counter",
        "dreamlite2_request_duration_seconds_sum %f" % dur_sum,
        "# HELP dreamlite2_request_duration_seconds_count Count of timed requests",
        "# TYPE dreamlite2_request_duration_seconds_count counter",
        "dreamlite2_request_duration_seconds_count %d" % dur_count,
        "# HELP dreamlite2_errors_total Requests answered with status >= 400",
        "# TYPE dreamlite2_errors_total counter",
        "dreamlite2_errors_total %d" % errors,
        "# HELP dreamlite2_uptime_seconds Seconds since the lane started",
        "# TYPE dreamlite2_uptime_seconds gauge",
        "dreamlite2_uptime_seconds %f" % (time.time() - started),
        "# HELP dreamlite2_loaded Lane model loaded (1)",
        "# TYPE dreamlite2_loaded gauge",
        'dreamlite2_loaded{device="%s",dtype="%s"} 1' % (STATE.get("device", "?"), STATE.get("dtype", "?")),
        "# HELP dreamlite2_images_total Images generated (count)",
        "# TYPE dreamlite2_images_total counter",
        "dreamlite2_images_total %d" % int(STATE.get("images", 0)),
    ]
    return "\n".join(out) + "\n"


def _seed_or_random(v):
    """int(v) se veio numero >= 0; senao (None, '', -1) sorteia (convencao A1111: seed -1)."""
    try:
        s = int(v)
    except (TypeError, ValueError):
        s = -1
    if s < 0:
        s = int(time.time() * 1000) % (2**31)
    return s


def _parse_size(s):
    """'1024x1024' / '1024×1024' / '1024 1024' -> (w, h). Vazio -> (1024, 1024)."""
    if not s:
        return 1024, 1024
    t = str(s).replace("×", "x").replace(" ", "x")
    m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", t)
    if not m:
        raise ValueError("size invalido: %r (use WxH, ex. 1024x1024)" % (s,))
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64 or w > 2048 or h > 2048:
        raise ValueError("size fora de 64..2048: %dx%d" % (w, h))
    # t2i: multiplos de 32 (o pipeline arredonda igual: (w+31)//32*32)
    return (w + 31) // 32 * 32, (h + 31) // 32 * 32


def _b64_to_image(data):
    """aceita base64 cru, data URL, bytes, ou dict no estilo OMP/OpenAI.

    Dicts aceitos: {"image_url": "data:..."} | {"image_url": {"url": ...}} |
    {"url": "..."} | {"data": "<b64>", "mime_type": "image/png"} |
    {"b64_json": "..."} (formato que o Oh My Pi manda no edit JSON).
    """
    if isinstance(data, dict):
        v = data.get("image_url", data.get("url"))
        if v is None:
            v = data.get("data", data.get("b64_json"))
        if isinstance(v, dict):
            v = v.get("url") or v.get("data")
        data = v
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
    elif isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        raw = base64.b64decode(data)
    else:
        raise ValueError("imagem deve ser base64, data URL ou {image_url}/{data}")
    img = PIL_IMAGE.open(io.BytesIO(raw))
    return img.convert("RGB")


def _image_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _gen(prompt, w, h, steps, seed, negative=""):
    g = TORCH.Generator().manual_seed(int(seed))
    out = PIPE(prompt=prompt, generator=g, height=h, width=w,
               num_inference_steps=steps, negative_prompt=negative or "")
    return out[0]


def _edit(prompt, images, steps, seed, w=None, h=None, negative=""):
    g = TORCH.Generator().manual_seed(int(seed))
    kw = dict(prompt=prompt, generator=g, num_inference_steps=steps,
              negative_prompt=negative or "", image=images[0],
              reference_images=images[1:])
    if w:
        kw["width"] = w
    if h:
        kw["height"] = h
    return PIPE(**kw)[0]


def _parse_multipart(ctype, body):
    """multipart/form-data -> (fields dict[str,str], [(name, bytes)] files)."""
    m = re.search(r"boundary=([^;]+)", ctype or "")
    if not m:
        raise ValueError("multipart sem boundary")
    boundary = m.group(1).strip().strip('"').encode()
    fields, files = {}, []
    for chunk in body.split(b"--" + boundary):
        if not chunk or chunk.startswith(b"--"):
            continue
        chunk = chunk.lstrip(b"\r\n")
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        head_s = head.decode("utf-8", "replace")
        nm = re.search(r'name="([^"]*)"', head_s)
        name = nm.group(1) if nm else ""
        if "filename=" in head_s:
            files.append((name, data))
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


class LaneServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        et = sys.exc_info()[0]
        if et in (BrokenPipeError, ConnectionResetError):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[dreamlite2-lane] %s\n" % (fmt % args))

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return False

    def _send_text(self, code, text):
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        t0 = time.time()
        if path in ("/health", "/api/health"):
            self._send(200, {"status": "ok", "model": STATE.get("model_id"),
                             "device": STATE.get("device"), "dtype": STATE.get("dtype"),
                             "steps_default": STATE.get("steps")})
            _record(path, 200, time.time() - t0)
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{
                "id": STATE.get("model_id"), "object": "model", "owned_by": "dreamlite2-lane"}]})
            _record(path, 200, time.time() - t0)
        elif path == "/props":
            self._send(200, {"model": STATE.get("model_id")})
            _record(path, 200, time.time() - t0)
        elif path == "/sdapi/v1/loras":
            # A1111: {"loras": [{name, path, ...}]} — DreamLite2 nao tem LoRA da casa
            self._send(200, {"loras": []})
            _record(path, 200, time.time() - t0)
        elif path == "/metrics":
            self._send_text(200, _metrics_text())
            _record(path, 200, time.time() - t0)
        else:
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            _record(path, 404, time.time() - t0)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        t0 = time.time()
        try:
            # Lê o body SEMPRE antes de responder: no HTTP/1.1 keep-alive, body nao lido
            # desincroniza a proxima request na MESMA conexao ("Bad request syntax" -> 400).
            body = self._read_body()
            ctype = self.headers.get("Content-Type") or ""

            if path == "/v1/images/generations":
                req = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
                prompt = (req.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError('"prompt" is required')
                w, h = _parse_size(req.get("size"))
                n = int(req.get("n") or 1)
                if n < 1 or n > 4:
                    raise ValueError("n fora de 1..4")
                steps = int(req.get("steps") or STATE.get("steps") or 4)
                seed = _seed_or_random(req.get("seed"))
                negative = req.get("negative_prompt") or ""
                with LOCK:
                    data = []
                    for i in range(n):
                        img = _gen(prompt, w, h, steps, seed + i, negative)
                        data.append({"b64_json": _image_to_b64(img)})
                        STATE["images"] = STATE.get("images", 0) + 1
                self._send(200, {"created": int(time.time()), "data": data})
                _record(path, 200, time.time() - t0)
                return

            if path == "/v1/images/edits":
                if ctype.startswith("multipart/form-data"):
                    fields, files = _parse_multipart(ctype, body)
                    prompt = (fields.get("prompt") or "").strip()
                    if not prompt:
                        raise ValueError('"prompt" is required')
                    w, h = _parse_size(fields.get("size")) if fields.get("size") else (None, None)
                    n = int(fields.get("n") or 1)
                    steps = int(fields.get("steps") or STATE.get("steps") or 4)
                    seed = _seed_or_random(fields.get("seed"))
                    negative = fields.get("negative_prompt") or ""
                    if not files:
                        raise ValueError("nenhuma imagem enviada (campo image/image[])")
                    images = [_b64_to_image(raw) for _, raw in files]
                else:
                    req = json.loads(body.decode("utf-8")) if body else {}
                    if not isinstance(req, dict):
                        raise ValueError("body must be a JSON object")
                    prompt = (req.get("prompt") or "").strip()
                    if not prompt:
                        raise ValueError('"prompt" is required')
                    w, h = _parse_size(req.get("size")) if req.get("size") else (None, None)
                    n = int(req.get("n") or 1)
                    steps = int(req.get("steps") or STATE.get("steps") or 4)
                    seed = _seed_or_random(req.get("seed"))
                    negative = req.get("negative_prompt") or ""
                    imgs_req = req.get("images") or ([req["image"]] if req.get("image") else [])
                    if not imgs_req:
                        raise ValueError('"image" or "images" is required')
                    images = [_b64_to_image(x) for x in imgs_req]
                if n < 1 or n > 4:
                    raise ValueError("n fora de 1..4")
                with LOCK:
                    data = []
                    for i in range(n):
                        img = _edit(prompt, images, steps, seed + i, w=w, h=h, negative=negative)
                        data.append({"b64_json": _image_to_b64(img)})
                        STATE["images"] = STATE.get("images", 0) + 1
                self._send(200, {"created": int(time.time()), "data": data})
                _record(path, 200, time.time() - t0)
                return

            if path in ("/sdapi/v1/txt2img", "/sdapi/v1/img2img"):
                # A1111/Forge SDAPI (usado pelo playground do llama-swap no modo SDAPI).
                # Mobile: steps configuravel (default 4); cfg_scale/sampler/scheduler/negative
                # sao ecoados mas IGNORADOS (CFG-free, FlowMatchEuler fixo).
                req = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
                prompt = (req.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError('"prompt" is required')
                n = int(req.get("batch_size") or 1)
                if n < 1 or n > 4:
                    raise ValueError("batch_size fora de 1..4")
                steps = int(req.get("steps") or STATE.get("steps") or 4)
                seed = _seed_or_random(req.get("seed"))
                negative = req.get("negative_prompt") or ""
                is_i2i = path == "/sdapi/v1/img2img"
                images = None
                if is_i2i:
                    init = req.get("init_images") or []
                    if not init:
                        raise ValueError('"init_images" is required')
                    images = [_b64_to_image(x) for x in init]
                    w, h = (None, None)
                    if req.get("width") and req.get("height"):
                        w, h = _parse_size("%dx%d" % (int(req["width"]), int(req["height"])))
                else:
                    w, h = _parse_size("%dx%d" % (int(req.get("width") or 1024),
                                                  int(req.get("height") or 1024)))
                with LOCK:
                    imgs_b64, seeds = [], []
                    for i in range(n):
                        if is_i2i:
                            img = _edit(prompt, images, steps, seed + i, w=w, h=h, negative=negative)
                        else:
                            img = _gen(prompt, w, h, steps, seed + i, negative)
                        imgs_b64.append(_image_to_b64(img))
                        seeds.append(seed + i)
                        STATE["images"] = STATE.get("images", 0) + 1
                info = {"seed": seeds[0], "all_seeds": seeds, "steps": steps,
                        "width": w, "height": h,
                        "cfg_scale": req.get("cfg_scale"),
                        "sampler_name": req.get("sampler_name"), "scheduler": req.get("scheduler"),
                        "note": "DreamLite2 mobile: CFG-free (cfg_scale ignorado), sampler fixo FlowMatchEuler"}
                self._send(200, {"images": imgs_b64, "parameters": req, "info": json.dumps(info)})
                _record(path, 200, time.time() - t0)
                return

            # rota desconhecida (body ja foi drenado — keep-alive segue sao)
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            _record(path, 404, time.time() - t0)
        except ValueError as e:
            self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            _record(path, 400, time.time() - t0)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._send(500, {"error": {"message": str(e), "type": "server_error"}})
            _record(path, 500, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--repo", default="/home/alchemist/git/DreamLite2")
    ap.add_argument("--tf5", default="/home/alchemist/.local/share/dreamlite2/tf5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16"])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--model-id", default="dreamlite2")
    args = ap.parse_args()

    sys.path.insert(0, args.tf5)
    sys.path.insert(0, args.repo)

    global PIPE, TORCH, PIL_IMAGE
    import torch  # noqa: E402
    from PIL import Image as _Image  # noqa: E402
    from dreamlite2 import DreamLite2MobilePipeline  # noqa: E402

    TORCH = torch
    PIL_IMAGE = _Image
    t0 = time.time()
    PIPE = DreamLite2MobilePipeline.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_backend="cuda").to(args.device)
    STATE.update({"model_id": args.model_id, "device": args.device, "dtype": args.dtype,
                  "steps": args.steps, "images": 0})
    log("loaded in %.1fs (device=%s dtype=%s steps=%d)" % (
        time.time() - t0, args.device, args.dtype, args.steps))

    srv = LaneServer((args.host, args.port), Handler)
    log("listening on http://%s:%d" % (args.host, args.port))
    srv.serve_forever()


if __name__ == "__main__":
    main()
