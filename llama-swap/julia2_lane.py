#!/usr/bin/env python3
"""julia2_lane.py — wrapper HTTP do Julia-2 (SupersonicLabs, decision model) pro llama-swap.

O Julia-2 nao roda em llama.cpp/ik/vLLM: o unico backend e o runtime PyTorch deles
(`julia2.Runtime`). Este script carrega o Runtime uma vez e expoe endpoints HTTP
(no espirito do /v1/systemone dos decision models da casa), para o llama-swap subir
e derrubar como qualquer lane — mesmo padrao do serve/server.py do Strata.

Endpoints:
  GET  /health          -> 200 {"status":"ok", ...}
  GET  /v1/models       -> lista minima (id "julia-2")
  GET  /props           -> {"model":"julia-2","n_ctx": max_len}
  POST /decide          -> {"state":..., "questions":{...}, "images":[...]?, "audio":[...]?}
  POST /v1/systemone    -> alias de /decide (mesmas chaves; clientes decision da casa)
  POST /predict_batch   -> {"requests":[{state,questions,images?,audio?}, ...]}

Uso (lane):
  env -u PYTHONPATH ${julia2_py} ${julia2_server} --port ${PORT} \
      --model-dir ${models_dir}/decision-models/Julia-2 --precision int8 --device cpu

Venv: usa o do Wan2GP (torch 2.7.1+cu128) — sem criar venv novo (dono 19/dez/2026).
CPU-only por padrao (doutrina decision da casa); --device cuda para testes.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
RT = None
STATE = {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[julia2-lane] " + (fmt % args) + "\n")

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/api/health"):
            self._send(200, {
                "status": "ok",
                "model": "julia-2",
                "precision": STATE.get("precision"),
                "device": STATE.get("device"),
                "modalities": STATE.get("modalities"),
                "max_len": STATE.get("max_len"),
            })
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{
                "id": "julia-2",
                "object": "model",
                "owned_by": "julia2-lane",
                "context_length": STATE.get("max_len"),
            }]})
        elif path == "/props":
            self._send(200, {"model": "julia-2", "n_ctx": STATE.get("max_len")})
        else:
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/decide", "/v1/systemone", "/predict_batch"):
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            req = json.loads(body.decode("utf-8")) if body else None
        except Exception as e:
            self._send(400, {"error": {"message": "invalid JSON: %s" % e, "type": "invalid_request_error"}})
            return
        if not isinstance(req, dict):
            self._send(400, {"error": {"message": "body must be a JSON object", "type": "invalid_request_error"}})
            return

        try:
            if path == "/predict_batch":
                reqs = req.get("requests")
                if not isinstance(reqs, list) or not reqs:
                    raise ValueError("\"requests\" must be a non-empty array")
                clean = [{
                    "state": r.get("state", ""),
                    "questions": r.get("questions"),
                    "images": r.get("images") or [],
                    "audio": r.get("audio") or [],
                } for r in reqs]
                for r in clean:
                    if not isinstance(r["questions"], dict) or not r["questions"]:
                        raise ValueError("\"questions\" must be a non-empty object")
                with LOCK:
                    out = RT.predict_batch(clean)
                self._send(200, {"results": out})
                return

            questions = req.get("questions")
            if not isinstance(questions, dict) or not questions:
                raise ValueError("\"questions\" must be a non-empty object")
            state = req.get("state", "")
            images = req.get("images") or []
            audio = req.get("audio") or []
            with LOCK:
                out = RT.predict_questions(state, questions, images=images, audio=audio)
            self._send(200, out)
        except ValueError as e:
            self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._send(500, {"error": {"message": str(e), "type": "server_error"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--precision", default="int8", choices=["bf16", "int8", "int4"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--modalities", default="text,image,audio")
    ap.add_argument("--max-len", type=int, default=32768)
    args = ap.parse_args()

    model_dir = args.model_dir.rstrip("/")
    sys.path.insert(0, model_dir + "/runtime")
    from julia2 import Runtime  # noqa: E402

    mods = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
    t0 = time.time()
    global RT
    RT = Runtime(model_dir, device=args.device, precision=args.precision,
                 modalities=mods, max_len=args.max_len)
    STATE.update({"precision": args.precision, "device": args.device,
                  "modalities": list(mods), "max_len": args.max_len})
    sys.stderr.write("[julia2-lane] loaded in %.1fs (precision=%s device=%s modalities=%s)\n"
                     % (time.time() - t0, args.precision, args.device, ",".join(mods)))
    sys.stderr.flush()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    sys.stderr.write("[julia2-lane] listening on http://%s:%d\n" % (args.host, args.port))
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
