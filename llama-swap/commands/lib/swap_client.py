#!/usr/bin/env python3
"""HTTP client pra lanes da swap via /upstream/<model>/ (stdlib only).

Usado pelos commands/ da casa (genmusic hoje; os próximos depois).
Qualquer request na rota da lane faz o llama-swap spawnar o backend
(cold boot incluso) e proxiar; um backend aquecendo responde 503 nos
endpoints de trabalho — o cliente espera readiness e re-tenta.
"""
import json
import time
import urllib.error
import urllib.request


class SwapError(Exception):
    """Erro de transporte ou resposta de erro do backend."""


class SwapClient:
    def __init__(self, model, host="127.0.0.1", port=12434, timeout=600,
                 prefix="upstream"):
        self.model = model
        self.base = f"http://{host}:{port}/{prefix}/{model}"
        self.timeout = timeout

    def request(self, method, path, payload=None, timeout=None, raw=False):
        url = self.base + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                detail = json.loads(body.decode("utf-8", "replace"))
            except Exception:
                detail = {"error": body.decode("utf-8", "replace")[:400]}
            raise SwapError(f"{e.code} {method} {path}: {detail}") from None
        except urllib.error.URLError as e:
            raise SwapError(f"sem resposta em {url}: {e.reason}") from None
        except TimeoutError:
            raise SwapError(f"timeout em {method} {path}") from None
        if raw:
            return body
        try:
            return json.loads(body)
        except Exception as e:
            raise SwapError(f"JSON invalido de {path}: {e}") from None

    # --- discovery ------------------------------------------------ -----
    def identity(self):
        return self.request("GET", "/api/identity")

    def info(self):
        return self.request("GET", "/api/info")

    def readiness(self):
        """'warming' | 'ready' | 'failed' | None (servico indisponivel)."""
        try:
            return self.info().get("readiness")
        except SwapError:
            return None

    def wait_ready(self, timeout=900, poll=2.0, on_tick=None):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            state = self.readiness()
            if state == "ready":
                return True
            if state == "failed":
                raise SwapError("o backend reportou readiness failed; ver o log do servico")
            if state != last and on_tick:
                on_tick(state or "offline")
                last = state
            time.sleep(poll)
        raise SwapError(f"readiness nao chegou em {timeout:.0f}s")

    # --- acemusic sessions -------------------------------------------- -----
    def create_session(self, payload, ready_timeout=900, on_tick=None):
        try:
            return self.request("POST", "/api/sessions", payload, timeout=60)
        except SwapError as e:
            if "503" not in str(e):
                raise
            self.wait_ready(timeout=ready_timeout, on_tick=on_tick)
            return self.request("POST", "/api/sessions", payload, timeout=60)

    def session(self, sid):
        return self.request("GET", f"/api/sessions/{sid}")

    def events(self, sid, since=0):
        return self.request("GET", f"/api/sessions/{sid}/events?since={since}")

    def follow(self, sid, on_event=None, timeout=1800, poll=1.0):
        """Polling de events ate o termino; retorna o status final."""
        deadline = time.monotonic() + timeout
        last_seen = -1
        warned = False
        while True:
            try:
                reply = self.events(sid, since=max(last_seen, 0))
            except SwapError as e:
                # song na fila ainda não criou o arquivo de events; espera o turno dele
                if "400" in str(e) and "No such file" in str(e):
                    st = self.session(sid).get("status")
                    if st in ("complete", "failed", "stopped", "paused"):
                        return st
                    if not warned and on_event:
                        on_event({"event": "status", "status": "queued (aguardando turno, sem events ainda)"})
                        warned = True
                else:
                    raise
                if time.monotonic() > deadline:
                    raise SwapError(f"song {sid} nao terminou em {timeout:.0f}s")
                time.sleep(poll)
                continue
            for ev in reply.get("events", []):
                seq = ev.get("seq", last_seen + 1)
                if seq <= last_seen:
                    continue
                last_seen = seq
                if on_event:
                    on_event(ev)
            status = reply.get("status")
            if status in ("complete", "failed", "stopped", "paused"):
                return status
            if time.monotonic() > deadline:
                raise SwapError(f"song {sid} nao terminou em {timeout:.0f}s")
            time.sleep(poll)

    def download(self, sid, path, fmt="flac", timeout=600):
        body = self.request("GET", f"/api/sessions/{sid}/{fmt}", raw=True,
                            timeout=timeout)
        with open(path, "wb") as f:
            f.write(body)
        return len(body)
