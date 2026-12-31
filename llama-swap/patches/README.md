Patch NAO incluido no v263 upstream (camada diferente do disableKeepAlives).
Reaplicar: clone upstream -> git apply 0001-sse-keepalive-15s.patch -> make build. Sintoma que motiva: UI reset total em reconnect por conexao SSE idle dropada por intermediario.
Backup binario com o patch INTEIRO: ~/.local/bin/llama-swap.v261-sse.bak (rollback instantaneo).

0002-server-accept-JSON-bodies-on-v1-images-edits-model-i.patch (31/dez/2026)
- /v1/images/edits aceita JSON com model no body (gpt-image style) alem de multipart.
  Sem isso o OMP (que manda o edit como JSON) toma 400 "no model id could be identified".
- Base: fc633eb (main 28/dez) + este patch. O binario instalado em 31/dez e
  "devel (fc633eb+)", buildado com `make native` (ui + embed_ui,embed_src),
  backup do v286 stock em ~/.local/bin/llama-swap.v286.bak.
- Reaplicar num update: git apply patches/0002-*.patch -> make native -> install -> restart.
- /v1/audio/transcriptions continua multipart-only (teste cobre).
