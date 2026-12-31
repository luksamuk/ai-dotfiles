"""dreamlite2_swap — geração/edição de imagem pelo llama-swap (lane dreamlite2).

O DreamLite2 não roda no Wan2GP nem no sd.cpp: o backend é o pacote próprio
`dreamlite2` (repo bytedance/DreamLite2) servido residente no llama-swap pela
lane `dreamlite2` (~/git/ai-dotfiles/llama-swap/dreamlite2_lane.py).

Este módulo é o wiring do diffuse → llama-swap:
  - T2I:  POST /v1/images/generations  (JSON: model, prompt, size, seed, steps)
  - Edit: POST /v1/images/edits        (multipart: 1a imagem = source, demais = refs)
  - resposta OpenAI images API: data[0].b64_json -> PNG em output_path

O llama-swap cuida do load/evict da lane (matrix image_dl2): este caminho NÃO
chama evict_llm() — o swap derruba o LLM que estiver carregado ao subir a lane.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from diffuse.paths import LLAMA_SWAP_URL

DEFAULT_MODEL_ID = "dreamlite2"


def _swap_url(path: str) -> str:
    base = os.environ.get("LLAMA_SWAP_URL", LLAMA_SWAP_URL).rstrip("/")
    return base + path


def _post(path: str, body: bytes, content_type: str, timeout: int) -> dict:
    req = urllib.request.Request(
        path, data=body, method="POST",
        headers={"Content-Type": content_type, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _decode_response(resp: dict) -> bytes:
    try:
        b64 = resp["data"][0]["b64_json"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"resposta inesperada do llama-swap: {str(resp)[:300]}")
    return base64.b64decode(b64)


def _multipart(fields: dict[str, str], files: list[tuple[str, Path]]) -> tuple[bytes, str]:
    boundary = "----dreamlite2swap" + uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n"
                f"{v}\r\n").encode("utf-8")
    for k, p in files:
        p = Path(p)
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                f"filename=\"{p.name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode("utf-8")
        out += p.read_bytes() + b"\r\n"
    out += f"--{boundary}--\r\n".encode("utf-8")
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def generate_image_dreamlite2_swap(
    *,
    prompt: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    output_path: Path,
    ref_images: list[str] | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    timeout: int = 600,
) -> tuple[Path, float]:
    """Gera (T2I) ou edita (ref_images) via lane dreamlite2 do llama-swap.

    A 1a imagem em ref_images é a source; as seguintes são referências
    (multi-ref nativo do DreamLite2). Retorna (output_path, wall_time).
    """
    t0 = time.time()
    size = f"{width}x{height}"
    try:
        if ref_images:
            fields = {
                "model": model_id, "prompt": prompt, "size": size,
                "seed": str(seed), "steps": str(steps),
            }
            files = [("image", Path(p)) for p in ref_images]
            body, ctype = _multipart(fields, files)
            resp = _post(_swap_url("/v1/images/edits"), body, ctype, timeout)
        else:
            body = json.dumps({
                "model": model_id, "prompt": prompt, "size": size,
                "seed": int(seed), "steps": int(steps),
            }).encode("utf-8")
            resp = _post(_swap_url("/v1/images/generations"), body, "application/json", timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:400]
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"llama-swap images request failed: HTTP {exc.code}: {detail}")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"llama-swap inacessivel em {_swap_url('')}: {exc}")

    output_path.write_bytes(_decode_response(resp))
    return output_path, time.time() - t0
