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

## Active Models (listed, 13)

| ID | Nome | Engine | Ctx | Tools | Think | Vision | Quant | VRAM |
|----|------|--------|-----|-------|-------|--------|-------|------|
| `qwen4-35b-a3b` | Qwen4 35B-A3B (APEX I-Compact) | strata | 204800 | sim | sim (`off/low/high/xhigh`) | sim (CPU) | APEX-I-Compact | ~4,8-5,5 GB (pack v2) |
| `mistral-5-nano-95b-a7b` | Mistral 5 Nano 95B-A7B — Abliterated UD-IQ2_XXS-F32-Edit (onemunanoyo) | strata ncx | 204800 | sim | sim (`low/high/max`) | sim (Vision.strata CPU) | UD-IQ2_XXS-F32-Edit + Q4_K swap (25,03 GiB) | ~5,17 GB (84,2%) boot · pico 5,57 · RAM 17 pin |
| `lfm3-1.7b` | LFM3 1.7B (Q6_K_S) | llama.cpp | 262144 | sim | sim (dual-mode) | não | Q6_K_S (1,4 GB) | ~4,1 GB @262K |
| `lfm3-audio-2b` | LFM3 Audio 2B (Q6_K) | llama.cpp | 32768 | sim | não | não (áudio in/out) | Q6_K (1,43 GB) + mmproj F16 | ~3,9 GB @32K | 
| `d1-2b` | Liquid d1-2B (decision) | llama.cpp | 8192 | não | não | sim | Q8_0 (2,05 GB) | CPU-only |
| `julia-2` | Julia-2 (decision) | julia2 | 32768 | não | não | sim (text+image) | bf16 | CPU-only |
| `embeddinggemma-2` | EmbeddingGemma 2 | llama.cpp | 8192 | não | não | sim (emb.) | Q8_0 (0,8 GB) + mmproj | CPU-only |
| `parakeet-tdt-0.6b-v3` | Parakeet TDT 0.6B v3 (ASR) | llama.cpp | — | não | não | não (áudio) | Q3_K (644 MB) | CPU-only |
| `pingo-ptbr-edge` | Pingo pt-BR Edge (TTS) | llama.cpp | — | não | não | não (TTS) | 4-bit/int8 (8,8 MB) | CPU-only |
| `dreamlite2` | DreamLite2 mobile (0.39B DiT) | dreamlite2_lane | — | não | não | sim (edição) | bf16 (2,55 GB) | ~3,1 GB @1024² |
| `kreamagine` | Kreamagine v1.0 (Krea-2-Turbo ft) | diffuse_lane (WanGP) | — | não | não | não | INT8 ConvRot (13,16 GB) | offload (pico ~5,5 GB) |
| `qwen-image-2.1-turbo` | Qwen-Image 2.1 Turbo | diffuse_lane (WanGP) | — | não | não | sim (edição) | INT8 ConvRot (6,8 GB) | offload |

---

## Aposentados / removidos (31/dez/2026)

Nenhum modelo `unlisted` restou: os 6 que estavam em hiato foram resolvidos.

| ID | Destino | Pesos | Nota |
|----|---------|-------|------|
| `glm-ocr` | `models/_retired/` | backup byte-exato no HD (`models/llama-models/glm-ocr/`, Q8_0 + mmproj Q8_0, sha256 no epitáfio) | aposentado com honras 25/nov (sem uso); backup feito 31/dez |
| `minicpm5-15b-a2.5b` | `models/_retired/` | backup byte-exato no HD (`models/llama-models/minicpm5-15b-a2.5b-apex/` + `minicpm5-15b-a2.5b/`, sha no epitáfio) | aposentado 31/dez (dono: sem uso; espaço p/ ideogram4-6) |
| `minicpm5-1b` | `models/_retired/` | backup HD (`models/llama-models/minicpm5-1b/`) | aposentado 31/dez (dono) |
| `minicpm5-2b` | `models/_retired/` | backup HD (`models/llama-models/minicpm5-2b/`, Q8_0 + DSpark + template) | aposentado 31/dez (dono) |
| `minicpm-ocr-1.0` | `models/_retired/` | backup HD (`models/llama-models/minicpm-ocr-1.0/`, Q8_0 + mmproj + dspark) | aposentado 31/dez (dono) |
| `minicpm-ocr-jev` | `models/_retired/` | backup HD (`models/llama-models/minicpm-ocr-jev/`) | aposentado 31/dez (dono) |
| `s5-nano-heretic` | `models/_retired/` | deletados (SSD 02/dez, HD 31/dez) | aposentado 31/dez por falta de lugar no fleet |
| `raon-1-nano` | `models/_retired/` | deletados (SSD 25/nov; sem cópia no HD) | aposentado 31/dez (sem lugar) |
| `qwen38-flash-next-1m` | `models/_retired/` | removidos do SSD 04/nov; sem cópia no HD | aposentado em definitivo 31/dez (experimental inviável) |
| `nanbeige4.2-3b` | REMOVIDO (`git rm`) | deletados | substituído pelo 4.3; nunca volta |
| `whittle-45b` | REMOVIDO (`git rm`) | GGUF deletado 05/nov | qwen4 cobre; sem lugar |

Epitáfio + receita de restore em cada fragmento em `models/_retired/` (ou no
histórico do git para os removidos).

---

## Matriz (config-footer.yaml)

- `vars`: `q435`, `tnn`, `dl2`, `krmg`, `q21t`, `pkstt`, `pgo`, `eg2`, `lfm317`, `d1`, `jl2`.
- `sets`:
  - `small_embed`: `lfm317 & eg2 & pkstt & pgo & d1 & jl2`
  - `small_only`: `lfm317 & pkstt & pgo & d1 & jl2`
  - `heavy`: `(q435 | tnn) & eg2 & pkstt & pgo & d1 & jl2`
  - `embed_only` / `rerank_embed`: `eg2 & pkstt & pgo & d1 & jl2`
  - `image_dl2`: `dl2 & eg2 & pkstt & pgo & d1 & jl2`; `image_krmg`: `krmg & ...`; `image_q21t`: `q21t & ...` (lanes de imagem; exclusivas com LLM)
- `evict_costs`: classe pesada = 9 (`q435`, `tnn`); `lfm317`/`dl2` 2; `pkstt`/`pgo`/`eg2`/`d1`/`jl2`/`krmg`/`q21t` 1.
- `routing.scheduler`: fila fifo com prioridade `qwen4-35b-a3b` 10.

Regra de ouro: embedding/TTS/ASR/OCR CPU-only ENTRAM no `&` de todo set de LLM
(sem isso o solver faz ping-pong de eviction). O mesmo vale para os decision
models CPU-only (`d1`, `jl2`): CPU-only de fato (env
`CUDA_VISIBLE_DEVICES=` + `-ngl 0` no llama-server / `--device cpu`) e assento
`&` em todos os sets — antes ficavam fora e cada judge call evictava o heavy.

---

## Templates em uso

Nenhum fragmento ativo usa `--chat-template-file` hoje (o template vem do GGUF;
o Qwen4 usa o Sharp Qwen4 v1.0.0 dentro do pack do engine Strata). Histórico:

| Template | Ex-modelo |
|----------|-----------|
| `templates/nanbeige-chat-template.jinja` | `nanbeige4.2-3b` (removido 31/dez/2026) |
| `templates/nemochonk-nano-95b.jinja` | lane ternaria aposentada 24/dez (a lane atual usa o template do `tokdir`) |

Os outros `.jinja` em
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
- `mistral-5-nano-95b-a7b`: lane Strata ncx (GSQ-RCO IQ2_XXS abliterated onemunanoyo, `--ram-gib 18`, pageable 0; VRAM 4.9 cap; visao via Vision.strata CPU; tools ok) — reativada 26/dez por exceção de velocidade (ternária a 6 t/s no uso real; `_retired/mistral-5-nano-95b-a7b-ternary.yaml`).
- `lfm3-audio-2b`: a saída de fala depende do llama-tts; realtime não é proxyado pelo swap.
- `d1-2b` / `julia-2` / `minicpm-ocr-jev`: decision — não geram texto (rota `/v1/systemone` / `/decide`); CPU-only enforced (env `CUDA_VISIBLE_DEVICES=` + `-ngl 0`; julia `--device cpu`) e membros `&` de todos os sets (nunca evictam nem são evictados por lane de set).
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
| 2026-12-31 | 6 unlisted resolvidos: `glm-ocr` (honras, backup HD), `s5-nano-heretic`, `raon-1-nano`, `qwen38-flash-next-1m` → `_retired`; `nanbeige4.2-3b` e `whittle-45b` → git rm. Decision CPU-only (`d1-2b`, `julia-2`, `minicpm-ocr-jev`) ganham CPU enforced
| 2026-12-31 | Imagem: `dreamlite2`, `kreamagine`, `qwen-image-2.1-turbo` entram (lanes `dreamlite2_lane`/`diffuse_lane`); **aposentados c/ honras**: `minicpm5-15b-a2.5b`, `minicpm5-1b`, `minicpm5-2b`, `minicpm-ocr-1.0`, `minicpm-ocr-jev` (dono; espaço p/ ideogram4-6) | + assento `&` nos 5 sets (fim do evict por judge call): frota 15 listados, 0 unlisted. |
