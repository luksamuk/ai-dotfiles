#!/usr/bin/env python3
"""diffuse_lane.py — ponte HTTP: expõe os backends do diffuse (sem o CLI) via API de imagens.

O diffuse tem duas camadas: o CLI (argparse/main/print/debrief) e, embaixo, os runners
`diffuse.cli._run_<tipo>_image(...)` (que aplicam a receita por família: sample_steps, cfg_scale,
wangp_model_type, etc. vindos do registry) + os backends em diffuse/backends. Esta lane NÃO
reimplementa nada: importa o pacote do checkout ~/git/ai-dotfiles/diffuse, monta um `args`
sintético com os defaults do parser do próprio CLI e chama o runner certo para o modelo pedido.

Endpoints (OpenAI images API + SDAPI p/ playground do llama-swap):
  GET  /health
  GET  /v1/models            modelos do registry que têm runner exposto
  GET  /props
  POST /v1/images/generations  {"model","prompt","size"?,"n"?,"seed"?,"steps"?,"cfg_scale"?}
  POST /v1/images/edits        JSON {"model","prompt","images"|"image": [b64|dataURL|{image_url}] , ...}
                               ou multipart (campo image/image[] + prompt/model/seed/steps/size)
                               — só para modelos cujo runner aceita ref_image_paths (ex.: qwen-image-2.1-turbo)
  POST /sdapi/v1/txt2img       {"model","prompt","width"?,"height"?,"steps"?,"seed"?,"batch_size"?}

T2I sempre; edição quando o modelo suporta (ref_image_paths vira lista de arquivos temporários).
O EVICT quem faz é o llama-swap
(matrix): aqui `evict_llm`/`llama_swap_running_models` do cli são neutralizados — senão o
runner chamaria `llama-swap-cli unload` e derrubaria a própria lane.

A lane não segura modelo nenhum: cada geração dispara o mesmo caminho do diffuse (ex.: WanGP
`wgp.py --process` via subprocesso). Lane barata de subir; custo inteiro por request.
"""
import argparse
import base64
import contextlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOCK = threading.Lock()
STATE = {"started": time.time(), "images": 0}
CLI = None
MODELS = None
OUTPUTS_DIR = None

# backend_type do registry -> função runner em diffuse.cli (mesma tabela do dispatch do main()).
# Fica FORA: dreamlite2_swap (lane própria; chamaria o llama-swap de dentro do llama-swap) e
# agate (não tem runner `_run_*`, a receita mora inline no main()).
RUNNERS = {
    "bonsai": "_run_bonsai_image",
    "tessera": "_run_tessera_image",
    "fibo_sdcpp": "_run_fibo_sdcpp_image",
    "flux3_wan2gp": "_run_flux3_wan2gp_image",
    "krea2_wan2gp": "_run_krea2_wan2gp_image",
    "h3img_wan2gp": "_run_h3img_wan2gp_image",
    "ideogram46_wan2gp": "_run_ideogram46_wan2gp_image",
    "moss_wan2gp": "_run_moss_wan2gp_image",
    "qwen21_turbo_wan2gp": "_run_qwen21_turbo_wan2gp_image",
    "qwen21_wan2gp": "_run_qwen21_wan2gp_image",
}


def log(*a):
    sys.stderr.write("[diffuse-lane] " + " ".join(str(x) for x in a) + "\n")
    sys.stderr.flush()


def _supported_models():
    return sorted(m for m, info in MODELS.items() if info.get("backend_type") in RUNNERS)


def _fresh_args():
    """Namespace de args com os defaults do parser do próprio CLI (sem tocar no sys.argv real)."""
    saved = sys.argv
    sys.argv = ["diffuse"]
    try:
        return CLI.parse_args()
    finally:
        sys.argv = saved


def _parse_size(s, default):
    if not s:
        return default
    t = str(s).lower().replace("×", "x")
    try:
        w_s, h_s = t.split("x", 1)
        w, h = int(w_s), int(h_s)
    except ValueError:
        raise ValueError(f"size invalido {s!r} (use WxH)")
    if not (256 <= w <= 4096 and 256 <= h <= 4096):
        raise ValueError("size fora de 256..4096")
    return w, h


def _seed_or_random(v):
    try:
        s = int(v)
    except (TypeError, ValueError):
        s = -1
    if s < 0:
        s = int(time.time() * 1000) % (2**31)
    return s


def _parse_multipart(ctype, body):
    """multipart/form-data -> (fields dict[str,str], [(name, bytes)] files)."""
    import re as _re
    m = _re.search(r"boundary=([^;]+)", ctype or "")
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
        nm = _re.search(r'name="([^"]*)"', head_s)
        name = nm.group(1) if nm else ""
        if "filename=" in head_s:
            files.append((name, data))
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def _image_bytes(item):
    """aceita bytes, base64 cru, data URL ou dict {image_url|url|data|b64_json}."""
    if isinstance(item, dict):
        v = item.get("image_url", item.get("url"))
        if v is None:
            v = item.get("data", item.get("b64_json"))
        if isinstance(v, dict):
            v = v.get("url") or v.get("data")
        item = v
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, str):
        if item.startswith("data:"):
            item = item.split(",", 1)[-1]
        return base64.b64decode(item)
    raise ValueError("imagem deve ser base64, data URL ou {image_url}/{data}")


def _save_refs(items, tmpdir):
    """normaliza cada imagem (RGB) e grava PNG no tmpdir; devolve a lista de paths."""
    from PIL import Image
    paths = []
    for i, item in enumerate(items):
        raw = _image_bytes(item)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        p = Path(tmpdir) / f"ref_{i:02d}.png"
        img.save(p, format="PNG")
        paths.append(str(p))
    return paths


def _gen_one(model_name, prompt, seed, steps, cfg, w, h, ref_paths=None):
    model_info = MODELS[model_name]
    bt = model_info.get("backend_type", "")
    fn_name = RUNNERS.get(bt)
    if not fn_name:
        raise ValueError(f"modelo {model_name!r} (backend {bt!r}) nao exposto pela lane")
    fn = getattr(CLI, fn_name)

    # OMP media.image.gen monta o prompt com o builder dele e SEMPRE fecha com
    # "." (subject + ". " + ... + "."); num caption JSON do ideogram isso vira
    # "Extra data" no validador do WanGP. Se comecar com '{', corta o lixo
    # depois do ultimo '}'.
    if prompt.lstrip().startswith("{"):
        _s = prompt.strip()
        _end = _s.rfind("}")
        if _end != -1 and _end != len(_s) - 1:
            prompt = _s[:_end + 1]

    out_dir = Path(OUTPUTS_DIR) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lane_{time.strftime('%Y%m%d_%H%M%S')}_seed{seed}.png"

    a = _fresh_args()
    a.model = model_name
    a.prompt = prompt
    a.seed = seed
    a.steps = steps
    a.cfg = cfg
    a.output = out_path
    a.enhance = False
    a.enhance_with = None
    a.enhance_only = False
    a.nsfw = False

    sig = inspect.signature(fn)
    kw = {}
    if ref_paths and "ref_image_paths" not in sig.parameters:
        raise ValueError(f"modelo {model_name!r} nao suporta edicao (runner sem ref_image_paths)")
    if "ref_image_paths" in sig.parameters:
        kw["ref_image_paths"] = list(ref_paths) if ref_paths else None
    if "ref_mode" in sig.parameters:
        kw["ref_mode"] = None

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            fn(a, model_name, model_info, prompt, prompt, seed, w, h, **kw)
        except SystemExit as e:
            raise RuntimeError(f"runner {fn_name} falhou (exit {e.code}): {buf.getvalue()[-400:]}")
        except BaseException as e:
            lines = buf.getvalue().strip().splitlines()
            err_line = next((l for l in reversed(lines) if "[ERROR]" in l), None)
            tail = " | ".join(x.strip() for x in lines[-8:])[-700:]
            if err_line:
                err_line = err_line.split("[ERROR]", 1)[1].strip()
            msg = err_line or str(e)
            log("gen-exc", type(e).__name__, msg[:300])
            if err_line and "prompt" in err_line.lower():
                raise ValueError(msg) from e
            raise RuntimeError(f"{msg} || wgp tail: {tail}") from e
    if not out_path.exists():
        raise RuntimeError(f"runner {fn_name} nao gerou {out_path}: {buf.getvalue()[-300:]}")
    tail = buf.getvalue().strip().splitlines()[-3:]
    log(model_name, f"ok seed={seed} {w}x{h}", " | ".join(x.strip()[:120] for x in tail))
    return out_path.read_bytes()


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
        sys.stderr.write("[diffuse-lane] %s\n" % (fmt % args))

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/api/health"):
            self._send(200, {"status": "ok", "models": len(_supported_models()),
                             "images": STATE["images"]})
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [
                {"id": m, "object": "model", "owned_by": "diffuse"} for m in _supported_models()]})
        elif path == "/props":
            self._send(200, {"model": "diffuse"})
        else:
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            # lê o body SEMPRE (HTTP/1.1 keep-alive: body não lido desincroniza a conexão)
            body = self._read_body()
            if path == "/v1/images/edits":
                ctype = self.headers.get("Content-Type") or ""
                if ctype.lower().startswith("multipart/form-data"):
                    fields, files = _parse_multipart(ctype, body)
                    model_name = (fields.get("model") or "").strip()
                    prompt = (fields.get("prompt") or "").strip()
                    n = int(fields.get("n") or 1)
                    steps = int(fields["steps"]) if fields.get("steps") not in (None, "") else None
                    cfg = float(fields["cfg_scale"]) if fields.get("cfg_scale") not in (None, "") else None
                    seed = _seed_or_random(fields.get("seed"))
                    size_s = fields.get("size")
                    items = [raw for _name, raw in files]
                else:
                    req = json.loads(body.decode("utf-8")) if body else {}
                    if not isinstance(req, dict):
                        raise ValueError("body must be a JSON object")
                    model_name = (req.get("model") or "").strip()
                    prompt = (req.get("prompt") or "").strip()
                    n = int(req.get("n") or 1)
                    steps = int(req["steps"]) if req.get("steps") is not None else None
                    cfg = float(req["cfg_scale"]) if req.get("cfg_scale") is not None else None
                    seed = _seed_or_random(req.get("seed"))
                    size_s = req.get("size")
                    items = req.get("images") or ([req["image"]] if req.get("image") else [])
                if not model_name:
                    raise ValueError('"model" is required')
                if model_name not in MODELS:
                    raise ValueError(f"modelo desconhecido: {model_name!r}")
                if not prompt:
                    raise ValueError('"prompt" is required')
                if not items:
                    raise ValueError('"images" is required (imagens de entrada da edição)')
                if n < 1 or n > 4:
                    raise ValueError("n fora de 1..4")
                default = tuple(MODELS[model_name].get("default_size", (1024, 1024)))
                w, h = _parse_size(size_s, default)
                tmpdir = tempfile.mkdtemp(prefix="diffuse_lane_edit_")
                try:
                    ref_paths = _save_refs(items, tmpdir)
                    with LOCK:
                        data = []
                        for i in range(n):
                            raw = _gen_one(model_name, prompt, seed + i, steps, cfg, w, h,
                                           ref_paths=ref_paths)
                            data.append({"b64_json": base64.b64encode(raw).decode("ascii")})
                            STATE["images"] += 1
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                self._send(200, {"created": int(time.time()), "data": data})
                return
            req = json.loads(body.decode("utf-8")) if body else {}
            if not isinstance(req, dict):
                raise ValueError("body must be a JSON object")
            if path == "/v1/images/generations":
                model_name = (req.get("model") or "").strip()
                prompt = (req.get("prompt") or "").strip()
                if not model_name:
                    raise ValueError('"model" is required')
                if model_name not in MODELS:
                    raise ValueError(f"modelo desconhecido: {model_name!r}")
                if not prompt:
                    raise ValueError('"prompt" is required')
                n = int(req.get("n") or 1)
                if n < 1 or n > 4:
                    raise ValueError("n fora de 1..4")
                default = tuple(MODELS[model_name].get("default_size", (1024, 1024)))
                w, h = _parse_size(req.get("size"), default)
                steps = int(req["steps"]) if req.get("steps") is not None else None
                cfg = float(req["cfg_scale"]) if req.get("cfg_scale") is not None else None
                seed = _seed_or_random(req.get("seed"))
                with LOCK:
                    data = []
                    for i in range(n):
                        raw = _gen_one(model_name, prompt, seed + i, steps, cfg, w, h)
                        data.append({"b64_json": base64.b64encode(raw).decode("ascii")})
                        STATE["images"] += 1
                self._send(200, {"created": int(time.time()), "data": data})
                return
            if path == "/sdapi/v1/txt2img":
                model_name = (req.get("model") or "").strip()
                prompt = (req.get("prompt") or "").strip()
                if not model_name:
                    raise ValueError('"model" is required')
                if model_name not in MODELS:
                    raise ValueError(f"modelo desconhecido: {model_name!r}")
                if not prompt:
                    raise ValueError('"prompt" is required')
                n = int(req.get("batch_size") or 1)
                if n < 1 or n > 4:
                    raise ValueError("batch_size fora de 1..4")
                default = tuple(MODELS[model_name].get("default_size", (1024, 1024)))
                size_s = f'{req.get("width") or default[0]}x{req.get("height") or default[1]}'
                w, h = _parse_size(size_s, default)
                steps = int(req["steps"]) if req.get("steps") is not None else None
                cfg = float(req["cfg_scale"]) if req.get("cfg_scale") is not None else None
                seed = _seed_or_random(req.get("seed"))
                with LOCK:
                    imgs, seeds = [], []
                    for i in range(n):
                        raw = _gen_one(model_name, prompt, seed + i, steps, cfg, w, h)
                        imgs.append(base64.b64encode(raw).decode("ascii"))
                        seeds.append(seed + i)
                        STATE["images"] += 1
                info = {"seed": seeds[0], "all_seeds": seeds, "steps": steps, "width": w, "height": h}
                self._send(200, {"images": imgs, "parameters": req, "info": json.dumps(info)})
                return
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
        except ValueError as e:
            self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._send(500, {"error": {"message": str(e), "type": "server_error"}})


def main():
    import faulthandler
    faulthandler.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--diffuse-dir", default=str(Path(__file__).resolve().parent.parent / "diffuse"))
    args = ap.parse_args()

    sys.path.insert(0, args.diffuse_dir)
    global CLI, MODELS, OUTPUTS_DIR
    import diffuse.cli as _cli
    from diffuse.models import MODELS as _M
    from diffuse.paths import OUTPUTS_DIR as _O, setup_environment

    setup_environment()
    # neutraliza o evict: quem evicta é o llama-swap (matrix). Sem isso o runner chama
    # `llama-swap-cli unload` e derruba a própria lane.
    _cli.evict_llm = lambda: None
    _cli.llama_swap_running_models = lambda: []
    # alguns runners (_run_ideogram46_*) fazem `from diffuse.llm import ...` DENTRO da funcao ->
    # pegam as funcoes reais e burlam o patch do cli -> evict_llm() derruba a propria lane.
    import diffuse.llm as _llm
    _llm.evict_llm = lambda: None
    _llm.llama_swap_running_models = lambda: []
    CLI, MODELS, OUTPUTS_DIR = _cli, _M, _O

    log(f"modelos expostos: {', '.join(_supported_models())}")
    srv = LaneServer((args.host, args.port), Handler)
    log(f"listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
