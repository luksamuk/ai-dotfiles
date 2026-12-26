# Model Catalog — llama-swap on RTX 3050 6GB

> **Atualizado 24/dez/2026.** Fonte de verdade = `config.yaml` (gerado de `models/*.yaml`).
> Ids "listados" aparecem no `/v1/models`; "unlisted" é lane registrada sem aparecer
> na listagem (pesos deletados — não usar).

---

## Hardware & Environment

| Item | Value |
|------|-------|
| **GPU** | NVIDIA RTX 3050 Laptop (6 GB VRAM) |
| **VRAM budget** | ~5.2 GB usable (after CUDA/driver overhead) |
| **Model storage** | `~/.llama-models/` |
| **Config repo** | `~/git/ai-dotfiles/llama-swap/` |
| **Runtime config** | `~/.config/llama-swap/config.yaml` (gerado por `build-config.py`) |
| **Daemon** | `llama-swap -config ~/.config/llama-swap/config.yaml -listen 0.0.0.0:12434 -watch-config` |

---

## Inference Engines

| Engine | Binary / runtime | Models |
|--------|------------------|--------|
| **llama.cpp** (upstream) | `~/git/llama.cpp/build/bin/llama-server` | densos, VLMs, LFM3, MiniCPM5 1B/2B, Mistral 5 Nano, OCR/TTS/ASR |
| **ik_llama.cpp** | `~/git/ik_llama.cpp/build/bin/llama-server` | MoE com KV/offload: `minicpm5-15b-a2.5b` |
| **Strata** | `~/git/strata/serve/server.py` + config do qwen4 | `qwen4-35b-a3b` (geometria q4_lite, CUDA sm_86, PLE n-gram) |
| **cafe-llama.cpp** | `~/git/cafe-llama.cpp/build/bin` | experimentais unlisted: `qwen38-flash-next-1m`, `whittle-45b` |
| **julia2 (PyTorch)** | wrapper próprio (CPU) | `julia-2` (decision, `/decide` + `/v1/systemone`) |

Regras de engine: `--fit`/`--fit-target` e mmproj via libmtmd no upstream;
ik prefere MoE (pinned memory); decisões/embeddings são CPU-only (doutrina da casa).

---

## Active Models (listed, 14)

| ID | Nome | Engine | Ctx | Tools | Think | Vision | Quant | VRAM |
|----|------|--------|-----|-------|-------|--------|-------|------|
| `qwen4-35b-a3b` | Qwen4 35B-A3B (APEX I-Compact) | strata | 204800 | sim | sim (`off/low/high/xhigh`) | sim (CPU) | APEX-I-Compact | ~4,8-5,5 GB (pack v2) |
| `minicpm5-15b-a2.5b` | MiniCPM5 15B A2.5B (APEX-I-Quality) | ik | 262144 | sim | sim | não | APEX-I-Quality (10,5 GB) | ~4,7 GB @262K |
| `minicpm5-1b` | MiniCPM5 1B (Q8_0) | llama.cpp | 131072 | sim | sim | não | Q8_0 (1,15 GB) | ~1,6 GB |
| `minicpm5-2b` | MiniCPM5 2B (Q8_0) | llama.cpp | 131072 | sim | sim | não | Q8_0 (2,68 GB) | ~4,9 GB @131K (85%) |
| `mistral-5-nano-95b-a7b` | Mistral 5 Nano 95B-A7B (GSQ-RCO, Strata) | strata ncx | 204800 | sim | sim (`low/high/max`) | sim (Vision.strata CPU) | GSQ-RCO IQ2_XXS (26,2 GiB) | ~5,17 GB (84,2%) boot · pico 5,57 · RAM 18 pin |
| `mistral-5-nano-95b-a7b-abliterated` | Mistral 5 Nano 95B-A7B — Abliterated (jikadafu) | strata ncx | 204800 | sim | sim (`low/high/max`) | sim (Vision.strata CPU) | GSQ-RCO IQ2_XXS abliterated (26,3 GiB) | ~5,2 GB (84%) boot · RAM 18 pin |
| `lfm3-1.7b` | LFM3 1.7B (Q6_K_S) | llama.cpp | 262144 | sim | sim (dual-mode) | não | Q6_K_S (1,4 GB) | ~4,1 GB @262K |
| `lfm3-audio-2b` | LFM3 Audio 2B (Q6_K) | llama.cpp | 32768 | sim | não | não (áudio in/out) | Q6_K (1,43 GB) + mmproj F16 | ~3,9 GB @32K | 
| `minicpm-ocr-1.0` | MiniCPM-OCR 1.0 (Q8_0 + DSpark) | llama.cpp | 131072 | não | não | sim | Q8_0 (0,81 GB) + mmproj F16 | ~3,5 GB |
| `minicpm-ocr-jev` | MiniCPM-OCR Jev (Q8_0) | llama.cpp | 16384 | não | não | sim | Q8_0 (2,01 GB) + mmproj | CPU-only (~3 GB RAM) |
| `d1-2b` | Liquid d1-2B (decision) | llama.cpp | 8192 | não | não | sim | Q8_0 (2,05 GB) | CPU-only |
| `julia-2` | Julia-2 (decision) | julia2 | 32768 | não | não | sim (text+image) | bf16 | CPU-only |
| `embeddinggemma-2` | EmbeddingGemma 2 | llama.cpp | 8192 | não | não | sim (emb.) | Q8_0 (0,8 GB) + mmproj | CPU-only |
| `parakeet-tdt-0.6b-v3` | Parakeet TDT 0.6B v3 (ASR) | llama.cpp | — | não | não | não (áudio) | Q3_K (644 MB) | CPU-only |
| `pingo-ptbr-edge` | Pingo pt-BR Edge (TTS) | llama.cpp | — | não | não | não (TTS) | 4-bit/int8 (8,8 MB) | CPU-only |

---

## Unlisted (lane registrada, sem pesos — NÃO usar)

| ID | Nome | Estado |
|----|------|--------|
| `raon-1-nano` | Raon-1 nano | aposentado 25/nov/2026 — pesos deletados |
| `s5-nano-heretic` | S5-nano Heretic | aposentado 02/dez/2026 — pesos deletados |
| `nanbeige4.2-3b` | Nanbeige 4.2 3B | aposentado 02/dez/2026 — pesos deletados |
| `glm-ocr` | GLM-OCR | aposentado 25/nov/2026 — pesos deletados |
| `qwen38-flash-next-1m` | Qwen3.8 Flash Next 1M | pesos removidos 04/nov/2026 (lane experimental inviável) |
| `whittle-45b` | Whittle Qwen3.8 45B-A3B | aposentado 05/nov/2026 — GGUF deletado |

Restore de cada um está no epitáfio do fragmento em `models/` (ou em
`models/_disabled` / `models/_retired` para os que saíram da pasta ativa).

---

## Matriz (config-footer.yaml)

- `vars`: `mocr`, `mc5`, `q435`, `tnn`, `pkstt`, `pgo`, `eg2`, `mojev`, `lfm317`.
- `sets`:
  - `small_embed`: `lfm317 & eg2 & pkstt & pgo`
  - `small_only`: `lfm317 & pkstt & pgo`
  - `heavy`: `(mc5 | q435 | tnn) & eg2 & pkstt & pgo`
  - `embed_only` / `rerank_embed`: `eg2 & pkstt & pgo`
- `evict_costs`: classe pesada = 9 (`mc5`, `q435`, `tnn`); `mocr` 3; `lfm317` 2; `pkstt`/`pgo`/`mojev`/`eg2` 1.
- `routing.scheduler`: fila fifo com prioridade `qwen4-35b-a3b` 10 e `minicpm5-15b-a2.5b` 1.

Regra de ouro: embedding/TTS/ASR/OCR CPU-only ENTRAM no `&` de todo set de LLM
(sem isso o solver faz ping-pong de eviction).

---

## Templates em uso

`--chat-template-file` só nesses dois fragmentos:

| Template | Modelo |
|----------|--------|
| `templates/nanbeige-chat-template.jinja` | `nanbeige4.2-3b` (unlisted) |
| `templates/nemochonk-nano-95b.jinja` | lane ternaria aposentada 24/dez (histórico; a lane atual usa o template do `tokdir`) |

O resto usa o template embutido no GGUF; o Qwen4 roda com o template Sharp
Qwen4 v1.0.0 dentro do pack do engine Strata. Os outros `.jinja` em
`templates/` são de modelos aposentados (histórico) — `qwen-fixed-chat-template.jinja`,
`lfm2.5-chat-template.jinja`, `k2-horizon-chat-template.jinja`,
`minicpm-v-4.7-chat-template.jinja`, `laguna-chat-template.jinja`,
`granite-4.2-chat-template.jinja`, `athenas-chatml.jinja`, `gpt2-chat-template.jinja`,
`sharp_chat_template.jinja` (usado por lanes `_disabled`).

---

## Known Issues / Pitfalls

- **Nunca editar `config.yaml`** — editar fragmento em `models/` + `python3 build-config.py` (o script sincroniza o runtime; o daemon recarrega com `-watch-config`).
- **VRAM ≤ 86%** é a régua da casa; subir ctx exige cortar em outro lugar.
- `qwen4-35b-a3b`: PLE file-backed (~41 GB no HD) — o pack v2 é o do refresh 23/dez; visão roda na CPU.
- `minicpm5-15b-a2.5b`: `-n-cpu-moe 26` é o piso vencedor do A/B (22 = OOM); DSpark draft estacionado (A/B -11%).
- `mistral-5-nano-95b-a7b`: lane Strata ncx (GSQ-RCO IQ2_XXS, `--ram-gib 18`, pageable 0; VRAM 5,1 cap; visao via Vision.strata CPU desde 26/dez) — a ternaria foi aposentada 24/dez (`_retired/mistral-5-nano-95b-a7b-ternary.yaml`; pesos em `nemochonk-nano-95b/`, HD tambem). Variante abliterated (jikadafu) preparada 26/dez: `mistral-5-nano-95b-a7b-abliterated` (aditiva, mesma classe; nao buildada ainda).
- `lfm3-audio-2b`: a saída de fala depende do llama-tts; realtime não é proxyado pelo swap.
- `d1-2b` / `julia-2`: decision — não geram texto (rota `/v1/systemone` / `/decide`).
- `minicpm-ocr-1.0`: DSpark draft acoplado no cmd (não carrega standalone).
- Unlisted = crash-loop se alguém tentar carregar sem pesos (por isso ficam fora do `/v1/models`).

---

## Changelog

| Date | Change |
|------|--------|
| 2026-05-25 | Initial catalog created — 15 active models, 2 inference engines, benchmark data |
| 2026-09-10 | 10 modelos removidos da frota; `qwen3.6-35b-a3b` reinstalado com APEX-MTP + vision a 131K ctx |
| 2026-10-02 | Decision models `/v1/systemone` (laya, julia-1) |
| 2026-12-24 | Catalog reescrito com a frota atual (14 listados + 6 unlisted); seções de modelos de maio–outubro (gemma4, qwen3.5/3.6, gpt-oss, world, sensenova, kat-coder…) arquivadas em `models/_retired` / `_disabled` / `_removed` |
