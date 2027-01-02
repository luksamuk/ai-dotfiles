# Model Catalog — llama-swap on RTX 3050 6GB

> **Atualizado 02/jan/2027.** Fonte de verdade = `config.yaml` (gerado de `models/*.yaml`).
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
| **Tundra** | `~/git/Tundra/.venv/bin/python terminal/strata.py serve --config ~/git/Tundra/qwen4-apex.json` (fork Ampere-first do Strata; ampere-first/Q4_LITE, CUDA 13.5) | `qwen4-35b-a3b` (02/jan/2027; APEX v2 pack + ngram IQ4_NL + DFlash-2) |
| **cafe-llama.cpp** | `~/git/cafe-llama.cpp/build/bin` | experimentais unlisted: `qwen38-flash-next-1m`, `whittle-45b` |
| **julia2 (PyTorch)** | wrapper próprio (CPU) | `julia-2` (decision, `/decide` + `/v1/systemone`) |

Regras de engine: `--fit`/`--fit-target` e mmproj via libmtmd no upstream;
ik prefere MoE (pinned memory); decisões/embeddings são CPU-only (doutrina da casa).

---

## Active Models (listed, 12)

| ID | Nome | Engine | Ctx | Tools | Think | Vision | Quant | VRAM |
|----|------|--------|-----|-------|-------|--------|-------|------|
| `qwen4-35b-a3b` | Qwen4 35B-A3B (APEX I-Compact) | tundra 0.3.2 | 204800 | sim | sim (`off/low/high/xhigh`) | sim (CPU) | APEX-I-Compact | ~5,1-5,4 GB (520 slots) |
| `inkling-2-mini` | Inkling-2-Mini (VAL-APEX-I-MiniPlus V2.1 abliterated) | strata-inkling | 131072 | sim | sim (`off/low/medium/high/xhigh`) | sim (Vision-v2 CPU) | VAL-APEX-I-MiniPlus (12,98 GB) + vision 0,64 | ~4,5 GB VRAM + ~17 GB RAM |
| `lfm3-1.7b` | LFM3 1.7B (Q6_K_S) | llama.cpp | 262144 | sim | sim (dual-mode) | não | Q6_K_S (1,4 GB) | ~4,1 GB @262K |
| `lfm3-audio-2b` | LFM3 Audio 2B (Q6_K) | llama.cpp | 32768 | sim | não | não (áudio in/out) | Q6_K (1,43 GB) + mmproj F16 | ~3,9 GB @32K | 
| `d1-2b` | Liquid d1-2B (decision) | llama.cpp | 8192 | não | não | sim | Q8_0 (2,05 GB) | CPU-only |
| `julia-2` | Julia-2 (decision) | julia2 | 32768 | não | não | sim (text+image) | bf16 | CPU-only |
| `embeddinggemma-2` | EmbeddingGemma 2 | llama.cpp | 8192 | não | não | sim (emb.) | Q8_0 (0,8 GB) + mmproj | CPU-only |
| `parakeet-tdt-0.6b-v3` | Parakeet TDT 0.6B v3 (ASR) | llama.cpp | — | não | não | não (áudio) | Q3_K (644 MB) | CPU-only |
| `pingo-ptbr-edge` | Pingo pt-BR Edge (TTS) | llama.cpp | — | não | não | não (TTS) | 4-bit/int8 (8,8 MB) | CPU-only |
| `dreamlite2` | DreamLite2 mobile (0.39B DiT) | dreamlite2_lane | — | não | não | sim (edição) | bf16 (2,55 GB) | ~3,1 GB @1024² |
| `ideogram4-6` | Ideogram 4.6 Dev (9.3B) | diffuse_lane (WanGP) | — | não | não | sim (edição multi-ref) | INT8 ConvRot (9,59+8,94+0,35 GB) | offload (pico ~5,5 GB) |
| `minicpm-o-5.5` | MiniCPM-o 5.5 (35B-A3B omni) | llama.cpp-omni + omni_lane | 16384 | não | não | sim (CPU) + áudio | Q4_K_M (21,17 GB) | trunk ~4,4 GB; experts 21 GB RAM |

---

## Aposentados / removidos (02/jan/2027)

Nenhum modelo `unlisted` restou: os 6 que estavam em hiato foram resolvidos.

| ID | Destino | Pesos | Nota |
|----|---------|-------|------|
| `mistral-5-nano-95b-a7b` | `models/_retired/` | backup byte-exato no HD (`models/llama-models/nemochonk-ud-q4swap/`, sha provado 02/jan; engine ncx no HD tools/strata) | Gordão desinstalado 02/jan/2027 (dono; SSD apertado). Restaura no epitáfio. |
| `kreamagine` | `models/_retired/` | backup HD (`models/image/krea2/`, sha provado 02/jan) | desinstalada 02/jan/2027 (dono; SSD) |
| `qwen-image-2.1-turbo` | `models/_retired/` | backup HD (`models/image/qwen-image-2.1-turbo/` + LoRAs em `tools/diffuse/models/qwen-image-2.1/`, sha provado 02/jan) | desinstalada 02/jan/2027 (dono; SSD) |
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

- `vars`: `q435`, `ink`, `dl2`, `pkstt`, `pgo`, `eg2`, `lfm317`, `d1`, `jl2` (02/jan: `tnn`/`krmg`/`q21t` saíram; `ink` voltou).
- `sets`:
  - `small_embed`: `lfm317 & eg2 & pkstt & pgo & d1 & jl2`
  - `small_only`: `lfm317 & pkstt & pgo & d1 & jl2`
  - `heavy`: `(q435 | ink) & eg2 & pkstt & pgo & d1 & jl2`
  - `embed_only` / `rerank_embed`: `eg2 & pkstt & pgo & d1 & jl2`
  - `image_dl2`: `dl2 & eg2 & pkstt & pgo & d1 & jl2`; `image_idg`: `idg & ...` (lanes de imagem; exclusivas com LLM)
- `evict_costs`: classe pesada = 9 (`q435`, `ink`); `lfm317`/`dl2` 2; `pkstt`/`pgo`/`eg2`/`d1`/`jl2`/`idg` 1.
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
- `qwen4-35b-a3b`: desde 02/jan no Tundra 0.3.2 (--ple-gguf ngram IQ4_NL 10,7GB, --ple-io direct; DFlash-2 draft pack; --kv-resident 20480; --prefill-head-alias). Visão CPU (tundra-vision).
- `minicpm5-15b-a2.5b`: `-n-cpu-moe 26` é o piso vencedor do A/B (22 = OOM); DSpark draft estacionado (A/B -11%).
- `inkling-2-mini`: lane Strata `strata-inkling` 0.101 (v0.2.49, DFlash-2 default-on); 131072 ctx, `--chunk 416`, `--vram-reserve-mib 2500`, `--ram-experts-gb 6`, KV fp8 auto; visão via Vision-v2 CPU (`--vision`).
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
| 2027-01-02 | **Desinstalados** (dono; SSD apertado): `mistral-5-nano-95b-a7b` (Gordão), `kreamagine`, `qwen-image-2.1-turbo` + LoRAs qwen21 → `_retired/` com epitáfio; backup HD sha-provado. **Restaurado** `inkling-2-mini` (Strata 0.2.49 `strata-inkling` 0.101, DFlash-2). Set `heavy` = `(q435 | ink)`; `ink` evict 9; `tnn`/`krmg`/`q21t` fora. |
