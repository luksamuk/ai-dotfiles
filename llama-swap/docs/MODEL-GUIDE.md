# Model Selection Guide

> Atualizado 24/dez/2026. Fonte: `llama-swap/config.yaml` + `/v1/models`.

### Active Listed Models (14)

| Model | Engine | VRAM | Context | Features |
|-------|--------|------|---------|----------|
| **qwen4-35b-a3b** | Strata (geometria q4_lite) | ~4,8-5,5 GB | 204800 | `thinking` (off/low/high/xhigh), `tools`, `vision` (CPU) |
| **minicpm5-15b-a2.5b** | ik + `-n-cpu-moe 26` | ~4,7 GB @262K | 262144 | `thinking`, `tools` |
| **minicpm5-1b** | llama.cpp upstream | ~1,6 GB | 131072 | `thinking`, `tools` |
| **minicpm5-2b** | llama.cpp upstream (`--fit-target 900`) | ~4,9 GB @131K | 131072 | `thinking`, `tools` |
| **mistral-5-nano-95b-a7b** | Strata ncx 0.2.44 | ~5,2 GB (84%) boot | 204800 | `thinking` (low/high/max), `tools`, `vision` (Vision.strata CPU) |
| **mistral-5-nano-95b-a7b-abliterated** | Strata ncx 0.2.44 (onemunanoyo abliterated) | ~5,2 GB | 204800 | `thinking` (low/high/max), `tools`, `vision` |
| **lfm3-1.7b** | llama.cpp upstream | ~4,1 GB @262K | 262144 | `thinking` (dual-mode), `tools` |
| **lfm3-audio-2b** | llama.cpp upstream | ~3,9 GB @32K | 32768 | `tools`, áudio in/out |
| **minicpm-ocr-1.0** | llama.cpp upstream (+ DSpark) | ~3,5 GB | 131072 | `vision` (OCR) |
| **minicpm-ocr-jev** | llama.cpp upstream | CPU-only | 16384 | `vision` (OCR + decision) |
| **d1-2b** | llama.cpp upstream | CPU-only | 8192 | decision (`/v1/systemone`) |
| **julia-2** | runtime julia2 (PyTorch) | CPU-only | 32768 | decision (`/decide`) |
| **embeddinggemma-2** | llama.cpp upstream | CPU-only | 8192 | embedding |
| **parakeet-tdt-0.6b-v3** | llama.cpp upstream | CPU-only | — | ASR (áudio) |
| **pingo-ptbr-edge** | llama.cpp upstream | CPU-only | — | TTS pt-BR |

### Unlisted (sem pesos — NÃO usar)

`raon-1-nano`, `s5-nano-heretic`, `nanbeige4.2-3b`, `glm-ocr`,
`qwen38-flash-next-1m`, `whittle-45b` — todos aposentados com pesos
deletados; epitáfio/restore no fragmento.

### Backend Summary

| Backend | Use For | Key Flags |
|---------|---------|-----------|
| **llama.cpp upstream** | densos, VLMs, LFM3, MiniCPM5 1B/2B, Mistral 5 Nano, OCR/TTS/ASR | `--fit on --fit-target`, `--jinja`, `--reasoning off` |
| **ik_llama.cpp** | MoE com KV/offload (`minicpm5-15b-a2.5b`) | `--fit --fit-margin`, `-khad/-vhad`, `--defer-experts`, `--flash-attn auto`, `--parallel-tool-calls` |
| **Strata** | `qwen4-35b-a3b` (qwen4exp, q4_lite, sm_86) | config `strata-qwen4-35b-a3b-*.json`; PLE n-gram via `--ple-gguf`; template Sharp |
| **cafe-llama.cpp** | experimentais que não cabem no ik | `-hmoe` (pinned RAM) / `-ssd`, `-ctk/-ctv turbo4`, `--fit-target` |

### Backend notes — cafe-llama.cpp (fork quimmedes/Ark)

- Usado nas lanes experimentais unlisted (`qwen38-flash-next-1m`, `whittle-45b`).
- `-hmoe` = experts pinned em RAM; `-ssd` = experts streamados do NVMe por mmap.
- Não tem (ik-only): `--parallel-tool-calls`, `--defer-experts`, `--prefetch-experts`,
  `--k/v-cache-hadamard`, `--no-graph-reuse`, `--fit-margin` (usar `--fit-target`).
- Nunca `--pipeline-parallel` com ctx >= 131K (buffer DMA ~ctx -> OOM).
- turbo KV em arch híbrida SWA (laguna) CORROMPE — usar q4_0 lá.
- Detalhes: skill `llama-swap-fleet` → `references/cafe-llama-cpp-eval.md`.

### Known Incompatibilities

- **cafe + turbo em laguna (SWA híbrida)**: turbo2/3/4 corrompem a saída mesmo em ctx curto — usar q4_0.
- **cafe + `--pipeline-parallel`**: buffer DMA cresce com o ctx (48GB @131K) — proibido em ctx longo.
- **ik + `--no-mmproj`**: flag não existe; ik ignora mmproj automaticamente.
- **ik + Gemma 4**: precisa `--jinja` para template custom (histórico — Gemma 4 fora da frota).
