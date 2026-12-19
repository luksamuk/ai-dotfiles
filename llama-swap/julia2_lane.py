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
  GET  /metrics         -> Prometheus text (contadores da lane; o llama-swap pede)
  POST /decide          -> {"state":..., "questions":{...}, "images":[...]?, "audio":[...]?}
  POST /v1/systemone    -> alias de /decide (mesmas chaves; clientes decision da casa)
  POST /predict_batch   -> {"requests":[{state,questions,images?,audio?}, ...]}

Uso (lane):
  env -u PYTHONPATH ${julia2_py} ${julia2_server} --port ${PORT} \
      --model-dir ${models_dir}/decision-models/Julia-2 --precision bf16 --device cpu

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
STATS_LOCK = threading.Lock()
STATS = {"by": {}, "dur_sum": 0.0, "dur_count": 0, "errors": 0, "started": time.time()}
RT = None
STATE = {}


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
    out = []
    out.append("# HELP julia2_requests_total HTTP requests handled by the julia-2 lane")
    out.append("# TYPE julia2_requests_total counter")
    for (path, code), v in sorted(by.items()):
        out.append('julia2_requests_total{path="%s",code="%s"} %d' % (path.replace('"', ""), code, v))
    out.append("# HELP julia2_request_duration_seconds_sum Sum of request handling seconds")
    out.append("# TYPE julia2_request_duration_seconds_sum counter")
    out.append("julia2_request_duration_seconds_sum %f" % dur_sum)
    out.append("# HELP julia2_request_duration_seconds_count Count of timed requests")
    out.append("# TYPE julia2_request_duration_seconds_count counter")
    out.append("julia2_request_duration_seconds_count %d" % dur_count)
    out.append("# HELP julia2_errors_total Requests answered with status >= 400")
    out.append("# TYPE julia2_errors_total counter")
    out.append("julia2_errors_total %d" % errors)
    out.append("# HELP julia2_uptime_seconds Seconds since the lane started")
    out.append("# TYPE julia2_uptime_seconds gauge")
    out.append("julia2_uptime_seconds %f" % (time.time() - started))
    out.append("# HELP julia2_loaded Lane model loaded (1) with its precision/device")
    out.append("# TYPE julia2_loaded gauge")
    out.append('julia2_loaded{precision="%s",device="%s"} 1' % (STATE.get("precision", "?"), STATE.get("device", "?")))
    out.append("# HELP julia2_context_length Configured max context length")
    out.append("# TYPE julia2_context_length gauge")
    out.append("julia2_context_length %d" % int(STATE.get("max_len") or 0))
    return "\n".join(out) + "\n"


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
        try:
            ua = self.headers.get("User-Agent", "-") if getattr(self, "headers", None) else "-"
        except Exception:
            ua = "-"
        sys.stderr.write("[julia2-lane] %s [port %s] ua=%s\n"
                         % (fmt % args, self.client_address[1], ua))

    def _send(self, code, obj):
        """Send JSON. Returns False (silently) if the client already went away."""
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

    def _send_text(self, code, text, ctype="text/plain; version=0.0.4; charset=utf-8"):
        data = text.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return False

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        t0 = time.time()
        if path in ("/health", "/api/health"):
            self._send(200, {
                "status": "ok",
                "model": "julia-2",
                "precision": STATE.get("precision"),
                "device": STATE.get("device"),
                "modalities": STATE.get("modalities"),
                "max_len": STATE.get("max_len"),
            })
            _record(path, 200, time.time() - t0)
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{
                "id": "julia-2",
                "object": "model",
                "owned_by": "julia2-lane",
                "context_length": STATE.get("max_len"),
            }]})
            _record(path, 200, time.time() - t0)
        elif path == "/props":
            self._send(200, {"model": "julia-2", "n_ctx": STATE.get("max_len")})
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
        if path not in ("/decide", "/v1/systemone", "/predict_batch"):
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            _record(path, 404, time.time() - t0)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            req = json.loads(body.decode("utf-8")) if body else None
        except Exception as e:
            self._send(400, {"error": {"message": "invalid JSON: %s" % e, "type": "invalid_request_error"}})
            _record(path, 400, time.time() - t0)
            return
        if not isinstance(req, dict):
            self._send(400, {"error": {"message": "body must be a JSON object", "type": "invalid_request_error"}})
            _record(path, 400, time.time() - t0)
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
                _record(path, 200, time.time() - t0)
                return

            questions = req.get("questions")
            if not isinstance(questions, dict) or not questions:
                raise ValueError("\"questions\" must be a non-empty object")
            state = req.get("state", "")
            images = req.get("images") or []
            audio = req.get("audio") or []
            with LOCK:
                out = RT.predict_questions(state, questions, images=images, audio=audio)
            if not self._send(200, out):
                # client went away mid-flight (llama-swap timeout/cancel) — not an error of the lane
                sys.stderr.write("[julia2-lane] client closed connection before the response (path=%s)\n" % path)
            _record(path, 200, time.time() - t0)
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
    ap.add_argument("--precision", default="bf16", choices=["bf16", "int8", "int4"])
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

    srv = LaneServer((args.host, args.port), Handler)
    sys.stderr.write("[julia2-lane] listening on http://%s:%d\n" % (args.host, args.port))
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
