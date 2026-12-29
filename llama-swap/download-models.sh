#!/bin/bash
# Download GGUF models for llama-swap
# Usage: ./download-models.sh [model-name]
#
# Available models:
#   qwen38-flash-next-1m - Qwen3.8-Flash-Next UD-IQ1_M split 3 (~74.5 GB) + MTP draft Q4_0 (2.2 GB) - lane experimental cafe, NOT production (dormammu's brother)
#   qwen4-35b-a3b - Qwen4-35B-A3B Unsloth UD-IQ2_M split 2 (26.6 GB) + mmproj F16 (0.9 GB) - Qwen4 flagship MoE, vanilla -cmoe, 1M native ctx (day-zero 03/dec/2026)
#   [icompact 04/dec/2026] mudler APEX-I-Compact (29.3 GB) + mmproj F16 mudler - variante preservada no ic ik (chaves qwen4-35b-a3b-icompact[-mmproj])
#   [uncensored 05/dec/2026] mudler uncensored I-Compact (29.3 GB) + mmproj BF16 do publicador - QUANT VIVO da lane no ik (chaves qwen4-35b-a3b-uncensored[-mmproj])
#   [APOSENTADO 15/nov/2026] qwen3.8-flash-coder — reprovado no gate agentic; fragment _disabled/ + epitaph; GGUF deletado
#   cyber-tiel-coder     - Cyber-Tiel-Coder-35B MiniPlus (~14.75 GB) + MTP draft (1.48 GB) + mmproj (0.61 GB) - finetune cybersec da linhagem ornith-1.5
#   inkling-2-mini       - Inkling-2-Mini Abliterated MiniPlus (~12.98 GB) - looped MoE TML, vanilla (arch #32694), text-only (mmproj no repo)
#   groot-19b            - Groot-19B-A3B MiniPlus (~8.42 GB) + mmproj q8 (0.61 GB), MTP embed - distill GrootTeam, agent MoE multiproposito
#   qwen3.5-0.8b         - Qwen3.5-0.8B UD-Q3_K_XL (~0.46 GB) + mmproj (~196 MB) - fits in VRAM, vision+text
#   qwen3.5-4b           - Qwen3.5-4B MoQ-3.75 (~1.92 GB) - fits in VRAM
#   [REMOVED] lfm2-8b-moe — superseded by LFM2.5-8B-A1B, disabled May 2026
#   [REMOVED Sep 2026] qwen3.5-9b — user request
#   [REMOVED] gemma4-e4b — disabled Jul 2026, redundant with E2B (no code use case, E2B is lighter)
#   gemma4-e2b       - Gemma-4 E2B Q4_0 QAT (~3.2 GB) - higher quality than PTQ, text-only
#   [REMOVED] gemma4-12b — incompetent at code, 6.7GB freed, Jun 2026
#   [REMOVED] gemma4-e2b (PTQ) — superseded by QAT, Jun 2026
#   [REMOVED] nemotron-3-nano-4b — poor quality, superseded by Qwen3.5-4B/9B
#   lfm2.5-vl-450m       - LFM2.5-VL-450M Q4_0 (0.22 GB) + mmproj F16 - vision/OCR
#   lfm2.5-vl-1.6b-extract - LFM2.5-VL-1.6B-Extract Q4_K_M (0.70 GB) + mmproj F16 - structured vision extraction (JSON)
#   lfm2.5-vl-450m-extract - LFM2.5-VL-450M-Extract Q4_K_M (0.22 GB) + mmproj F16 - ultra-light structured extraction (JSON)
#   [REMOVED] lfm2.5-1.2b — superseded by LFM2.5-8B-A1B, disabled May 2026
#   lfm2.5-2.6b           - LFM2.5-2.6B Q6_K (~2.22 GB) - dense hybrid, agentic RL, on-device, 128K ctx
#   raon-1-nano          - KRAFTON Raon-1 nano Q4_K_M (~2.08 GB) - dense RDA+MLA híbrido, arch raon1nano (ik_llama)
#   qwen2.5-coder-1.5b-pollard - Qwen2.5-Coder-1.5B-Instruct Pollard IQ4_XS (~824 MB) - FIM, imatrix, CPU-only
#   [APOSENTADO 12/nov/2026] bonsai-27b — _disabled/ + epitaph; GGUFs preservados
#   openbonsai-qwen3.5-9b - webbrain-one PTQ1_0 ternary 9B (~2.0 GB), OpenBonsai framework, cafe backend
#   [APOSENTADO 12/nov/2026] qwen3.5-4b-3d-coder — _disabled/ + epitaph
#   lfm2.5-1.2b-think      - LFM2.5-1.2B-Thinking Q8_0 (~1.25 GB) - edge reasoning, CoT
#   lfm2-24b              - LFM2-24B-A2B Q4_K_M (~14.4 GB) - MoE hybrid, 2.3B active
#   [REMOVED] granite-4.1-3b — tool-calling failed in Pi, removed May 2026
#   [REMOVED] granite-4.1-8b — tool-calling failed in Pi, removed May 2026
#   [REMOVED] granite-4.0-h-1b — removed from fleet May 2026
#   [REMOVED] granite-4.0-h-1b-vllm — removed from fleet May 2026
#   [REMOVED] glm-4.7-flash — superseded by Qwen3.6 35B MoE
#   [APOSENTADO 21/dez/2026] minicpm-v-4.7-35b    - MiniCPM-V 4.7 35B-A3B (backup HD) - fora da frota; restore: fragment _disabled/minicpm-v-4.7-35b.yaml (GGUF oficial thinking Q4_K_M)
#   minicpm-v-4.6        - MiniCPM-V 4.6 Q5_K_M (~0.54 GB) + mmproj F16 (~1.03 GB) - VLM, video+text, 256K ctx
#   qwen3-vl-4b          - Qwen3-VL-4B-Instruct Q4_K_M (~2.5 GB) + mmproj Q8_0 (~454 MB) - VLM, native grounding, 256K ctx
#   lfm2.5-vl-3b         - LFM2.5-VL-3B Q6_K (~2.22 GB) + mmproj Q8_0 (~583 MB) - VLM, grounding + OCR with layout, 32K ctx
#   smolvlm2-500m-video  - SmolVLM2-500M-Video Q8_0 (~437 MB) + mmproj Q8_0 (~109 MB) - ultra-light video VLM
#   [REMOVED] minicpm5-1b — disabled Jul 2026, LFM2.5-230M better for tool calling at smaller size
#   minicpm5-1b-agentic   - MiniCPM5-1B Nemotron SFT+DPO agentic tool use Q4_K_M (~688 MB) - fine-tuned tool calling
#   smolllm3-3b           - SmolLM3-3B UD-Q5_K_XL (~2.06 GB) - dense, tool-calling, 128K ctx
#   qwopus-coder-9b       - Qwopus3.5-9B-Coder Q4_K_M (~5.63 GB) + mmproj - agentic coding + tools
#   [REMOVED Sep 2026] qwen3.5-4b-abliterated — user request
#   glm-ocr               - GLM-OCR Q8_0 (~0.95 GB + 0.48 GB mmproj) - OCR/document specialist
#   minicpm-ocr-1.0       - MiniCPM-OCR 1.0 Q8_0 (~0.81 GB + 0.90 GB mmproj) - doc parse OCR EN/zh (text/table/formula)
#   minicpm-ocr-jev       - MiniCPM-OCR-Jev Q8_0 (~2.01 GB + 0.67 GB mmproj) - OCR candidate quality scorer (decision model, CPU-only)
#   minicpm-ocr-dspark    - MiniCPM-OCR DSpark draft Q8_0 (~0.33 GB) - speculative draft for minicpm-ocr-1.0 (not standalone)
#   pingo-ptbr-edge      - Pingo pt-BR Edge v2 TTS (repo inteiro, ~5.6 MB: C puro + 148 KiB pesos + samples) - CPU-only, bridge chama c/say (nao e GGUF)
#   nomic-embed-text-v2-moe - Nomic Embed v2 MoE Q4_K_M (~0.33 GB) - embedding, RAG/search
#   nemotron-3-embed-1b - Nemotron 3 Embed 1B Q8_0 (~1.2 GB) - embedding, RAG/search (MANUAL CONVERSION)
#   embeddinggemma-2    - EmbeddingGemma 2 Q8_0 (~0.31 GB + 0.55 GB mmproj) - embedding multimodal (texto+img+audio), RAG/search
#   [REMOVED] littlelamb-0.3b-tc — removed from fleet Jun 2026 (tool-calling broken, too small to be useful)
#   webworld-8b          - WebWorld-8B i1-Q5_K_M (~5.9 GB) - web world model, predicts next page state
#   qwen3.6-35b-a3b      - Qwen3.6-35B-A3B APEX I-Compact (~17.3 GB) - MoE coding + tools
#   [REMOVED] gemma4-26b-a4b — removed from fleet Jun 2026 (replaced by Qwen 3.6 + North Mini Code)
#   gpt-oss-20b          - GPT-OSS 20B Q4_K_M (~11 GB) - Dense coding, text-only
#   [REMOVED] granite-4.0-h-1b-vllm — removed from fleet May 2026
#   [REMOVED] granite-4.0-h-1b — removed from fleet May 2026
#   mellum2-12b-thinking  - Mellum2-12B-A2.5B-Thinking Q4_K_M (~7.6 GB) - JetBrains MoE, reasoning + tools, manual conversion
#   ornstein-36-35b       - Ornstein 3.6 35B SABER Q4_K_M (~21.7 GB) - Qwen3.6 MoE NSC-ACE-SABER fine-tune, test only
#   nemotron-omni-30b     - [REMOVED] NVIDIA Nemotron 3 Nano Omni 30B — audio didn't work in GGUF, replaced by AgentWorld
#   [REMOVED] agentworld-35b — removed from fleet Jun 2026 (unused), reactivated Jul 2026 with APEX
#   agentworld-35b      - Qwen AgentWorld 35B-A3B APEX I-Compact (~16.5 GB) - native language world model, 7 agent environments
#   agents-a1-35b        - Agents-A1 35B-A3B APEX I-Compact (~16.5 GB) - 35B MoE, long-horizon search, engineering, research, tool calling
#   laguna-xs-2.1        - Laguna XS 2.1 33B/3B Q3_K_M (~16.1 GB) - Poolside MoE agentic coding, ik_llama only
#   ds-r1-distill-14b    - [REMOVED] Dense 14B, poor perf on RTX 3050
#   ds-r1-distill-32b    - [REMOVED] Dense 32B, very slow on limited VRAM
#   qwopus-35b           - Qwopus3.6-35B-A3B-v1 APEX I-Compact (~16.5 GB) - MoE coding+reasoning SFT
#   [REMOVED] qwen3.5-9b-ace — superseded by Qwopus for agentic tasks
#   [REMOVED] nanbeige4.1-3b — multi-turn tool calling broken (#22684), GGUF deleted
#   nanbeige4.2-3b        - Nanbeige 4.2 3B Q4_K_M (~2.4 GB) - Looped Transformer, thinking + XML tools
#   nanbeige4.3-3b        - Nanbeige 4.3 3B Q4_K_M (~2.6 GB) - Looped Transformer 2x22, 512K native, RL-QAT quant
#   ornstein-36-35b       - Ornstein 3.6 35B SABER Q4_K_M (~21.7 GB) - Qwen3.6 MoE NSC-ACE-SABER fine-tune, test only
#   locate-anything       - LocateAnything-3B Q8_0 (~6.3 GB) - NVIDIA visual grounding, NOT llama-server (subprocess CLI)
#   [REMOVED 02/dez/2026] lfm3-1.7b-loop - LFM3 1.7B depth-loop surgery — extinção total (dono): fragment git rm, surgery scripts removidos, GGUF deletado
#   all                  - Download all models
#
# If no argument, downloads qwen3.5-4b (fits entirely in 6GB VRAM)

set -e

MODELS_DIR="${HOME}/.llama-models"

# Create directory
mkdir -p "$MODELS_DIR"

# HF cache on disk (not tmpfs) — /tmp can be too small for models >16GB
export HF_HUB_CACHE="${HOME}/.cache/huggingface"

# Model definitions
# Format: "repo filename [local_filename]"
# If local_filename is provided, the file is renamed after download
# NOTE: MTP GGUFs available (unsloth/Qwen3.5-XB-MTP-GGUF) but Qwen3.5 SSM architecture
# requires ~1.3GB Gated Delta Net compute buffer per context, making MTP unusable on 6GB VRAM
declare -A MODELS=(
  ["qwen3.5-0.8b"]="unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-UD-Q3_K_XL.gguf"
  # Migrated from MoQ/DFlash to Unsloth Q4_K_M on upstream llama.cpp (Jul 2026)
  # DFlash was slower on 6GB GPU (draft on CPU: 38ms/tok vs 22ms/tok without)
  # Consolidated: formerly qwen3.5-4b-mtp, now canonical qwen3.5-4b (Jul 2026)
  # Uses ik_llama + hadamard KV + UD-Q4_K_XL (2.8 GB)
  ["qwen3.5-4b"]="unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-UD-Q4_K_XL.gguf"
  # ["qwen3.5-4b-3d-coder"]=[APOSENTADO 12/nov/2026] _disabled/ + epitaph
  # Portal cores (casa) — GGUFs publicados nos repos -GGUF (10/nov 2026)
  ["portal-core-space"]="luksamuk/portal-core-space-GGUF portal-core-space-Q8_0.gguf portal-core-space/portal-core-space-Q8_0.gguf"
  ["portal-core-fact"]="luksamuk/portal-core-fact-GGUF portal-core-fact-Q8_0.gguf portal-core-fact/portal-core-fact-Q8_0.gguf"
  ["spark-x2.6-4b"]="XHToken/Spark-X2.6-4B-GGUF Spark-X2.6-4B-Q4_K_M.gguf"
  ["raon-1-nano"]="KRAFTON/Raon-1-nano-gguf raon-1-nano-Q4_K_M.gguf raon-1-nano/raon-1-nano-Q4_K_M.gguf"
  ["raon-1-mini-preview"]="KRAFTON/Raon-1-mini-preview-gguf raon-1-mini-preview-IQ4_XS.gguf raon-1-mini-preview/raon-1-mini-preview-IQ4_XS.gguf"
  ["nemotron-bolt-e4b"]="unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf"
  ["nemotron-bolt-e4b-dflash"]="unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"
  # ["qwen3.5-4b-mtp"] — consolidated into qwen3.5-4b, Jul 2026
  # [REMOVED] lfm2-8b-moe — superseded by LFM2.5-8B-A1B, disabled May 2026
  # ["lfm2.5-8b-a1b"]="mudler/LFM2.5-8B-A1B-APEX-GGUF LFM2.5-8B-A1B-APEX-I-Compact.gguf"  # REMOVED Sep 10 2026
  # LFM2.5-2.6B - Liquid AI on-device agentic model, dense hybrid, 128K context
  # Q6_K = 2.22 GB, reasoning model, trained with agentic RL inside Hermes Agent
  ["lfm2.5-2.6b"]="LiquidAI/LFM2.5-2.6B-GGUF LFM2.5-2.6B-Q6_K.gguf"
  # lfm3 family: weights in lfm3-1.7b/ subdir; Heretic 1.7b + VL instalados manualmente (27/out).
  # 05/dez/2026: lfm3-audio-2b/ e lfm3-omni-2b/ = corpos heretic Q6_K (maternion Audio; mradermacher
  # sobre mizahnyx heretic-v2 no Omni) + mmproj oficiais LiquidAI — instalados por hf download
  # posicional (comando no header de cada fragment). Era Pollard (Q6_K) apagada por ordem do dono.
  # [REMOVED 02/dez/2026] lfm3-1.7b-loop — extinção total (dono): fragment git rm, surgery scripts removidos, GGUF deletado
  #   (era: ["lfm3-1.7b-loop"]="LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q8_0.gguf lfm3-1.7b/LFM3-1.7B-Q8_0.gguf")
  # Pollard Coder IQ4_XS with imatrix (FIM, CPU-only, coexists with GPU MoE)
  ["qwen2.5-coder-1.5b-pollard"]="PollardWeights/Qwen2.5-Coder-1.5B-Instruct-Pollard Qwen2.5-Coder-1.5B-Instruct-Pollard-IQ4_XS.gguf"
  # Pollard Qwen3.8-27B IQ3_S — dense VLM DeltaNet, exact imatrix, from Q8_0 source (~12 GB)
  # REMOVED Aug 30 2026 — superseded by bonsai-27b (1-bit 27B, 10x faster on this box)
  # ["qwen3.8-27b-pollard"]="PollardWeights/Qwen3.8-27B-Pollard Qwen3.8-27B-Pollard-IQ3_S.gguf"
  # PrismML Bonsai 27B 1-bit — Qwen3.6-27B binary weights, Q1_0 upstream CUDA (3.8 GB)
  # ["bonsai-27b"]=[APOSENTADO 12/nov/2026] GGUFs preservados em disco (~/.llama-models/bonsai-27b/)
  ["saluki-27b"]="ConwayResearch/Underdog-Saluki-27B-1.0 Underdog-Saluki-27B-1.0-IQ2-mix.gguf saluki-27b/Underdog-Saluki-27B-1.0-IQ2-mix.gguf"
  # PrismML Bonsai 2 27B — Qwen3.8-27B ternary PTQ1_0 (1.75 bpw), cafe CUDA kernels (5.54 GB)
  # Oct 10 2026: TROCA definitiva — original deletado (user), Heretic v2 (OS-Software) em disco (mesmo formato/kernels)
  # ["bonsai2-27b"] removed Sep 20 2026 — reativado como heretic; ver fragment models/bonsai2-27b-heretic.yaml
  ["bonsai2-27b-heretic"]="OS-Software/Ternary-Bonsai-2-27B-Uncensored-Heretic-v2-GGUF Ternary-Bonsai-2-27B-Uncensored-Heretic-v2-PTQ1_0.gguf"
  # OpenBonsai Qwen3.5-9B — PTQ1_0 ternary independente (webbrain-one, Apache-2.0), formato Prism, cafe CUDA (2.0 GB)
  ["openbonsai-qwen3.5-9b"]="webbrain-one/openbonsai-qwen-3.5-9b OpenBonsai-Qwen3.5-9B-PTQ1_0.gguf openbonsai/OpenBonsai-Qwen3.5-9B-PTQ1_0.gguf"
  # Ling-3.0-tiny - inclusionAI BailingMoE3 hybrid KDA+MLA, 7.9B/1.3B active, 128 experts
  # APEX I-Compact = 3.99 GB, abliterated. ik_llama.cpp backend (PR #2295).
  ["ling-3.0-tiny"]="SC117/Ling-3.0-tiny-abliterated-APEX-GGUF Ling-3.0-tiny-abliterated-APEX-I-Compact.gguf"
  # Qwen3.8-Flash-Next 125B-A6B "grandão" — lane experimental UD-IQ1_M (~74.5 GiB, split 3)
  # Fragment: models/qwen38-flash-next-1m.yaml. MTP draft: quimmedes Q4_0 (2.2 GiB).
  # O download-models baixa a parte 001; partes 002/003 ficam no mesmo dir (baixe junto).
  ["qwen38-flash-next-1m"]="unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf qwen38-flash-next-ud-iq1m/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf"
  ["qwen38-flash-next-1m-mtp"]="quimmedes/Qwen3.8-Flash-Next-MTP-GGUF mtp-Qwen3.8-Flash-Next-Q4_0.gguf qwen38-flash-next-ud-iq1m/mtp/mtp-Qwen3.8-Flash-Next-Q4_0.gguf"
  # Qwen4-35B-A3B day-zero 03/dec/2026, pedido do dono. UD-IQ2_M split 2; byte-checked vs tree API 03/dec/2026.
  ["qwen4-35b-a3b"]="unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf Qwen4-35B-A3B/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
  ["qwen4-35b-a3b-shard2"]="unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf Qwen4-35B-A3B/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf"
  ["qwen4-35b-a3b-icompact"]="mudler/Qwen4-35B-A3B-APEX-GGUF Qwen4-35B-A3B-APEX-I-Compact.gguf Qwen4-35B-A3B/APEX-I-Compact/Qwen4-35B-A3B-APEX-I-Compact.gguf"
  # LANE ATUAL (drop-in 05/dec): mudler uncensored I-Compact sobre o checkpoint do publicador (byte-exato 29,276,680,352 vs tree API); icompact base preservado acima.
  ["qwen4-35b-a3b-uncensored"]="mudler/Qwen4-35B-A3B-Uncensored-APEX-GGUF Qwen4-35B-A3B-Uncensored-APEX-I-Compact.gguf Qwen4-35B-A3B/Uncensored-APEX-I-Compact/Qwen4-35B-A3B-Uncensored-APEX-I-Compact.gguf"
  # Qwen3.8-Flash-Coder — moe-slice do Flash-Next (Jab1718, 160/512 experts, DoRA em cima) + quant IsValorum APEX-I-NanoPlus
  # Fragment: models/qwen3.8-flash-coder.yaml (+ -fast). Text-only (slice sem encoder de visao).
  # ["qwen3.8-flash-coder"]="IsValorum/Qwen3.8-Flash-Coder-APEX-I-NanoPlus-GGUF Qwen3.8-Flash-Coder-85GB.APEX-I-NanoPlus.gguf qwen3.8-flash-coder/Qwen3.8-Flash-Coder-85GB.APEX-I-NanoPlus.gguf"
  # Cyber-Tiel-Coder 35B-A3B (peculiar-ragdoll, linhagem ornith-1.5 abliterated) + quant IsValorum APEX-I-MiniPlus V2.1
  # Fragment: models/cyber-tiel-coder.yaml (+ -fast). MTP draft externo (-md), mmproj Q8_0 incluso.
  ["cyber-tiel-coder"]="IsValorum/Cyber-Tiel-Coder-35B-A3B-APEX-I-MiniPlus-V2.1-GGUF Cyber-Tiel-Coder-35B-A3B.APEX-I-MiniPlus-V2.1.gguf cyber-tiel-coder/Cyber-Tiel-Coder-35B-A3B.APEX-I-MiniPlus-V2.1.gguf"
  ["cyber-tiel-coder-mtp"]="IsValorum/Cyber-Tiel-Coder-35B-A3B-APEX-I-MiniPlus-V2.1-GGUF mtp-Cyber-Tiel-Coder-35B-A3B.gguf cyber-tiel-coder/mtp-Cyber-Tiel-Coder-35B-A3B.gguf"
  ["cyber-tiel-coder-mmproj"]="IsValorum/Cyber-Tiel-Coder-35B-A3B-APEX-I-MiniPlus-V2.1-GGUF mmproj-Q8_0.gguf cyber-tiel-coder/mmproj-Q8_0.gguf"
  # Inkling-2-Mini (Thinking Machines, looped MoE) — GSQ-RCO Q2_K_XL ISTA-DASLab (standard GGUF, >=b12611), text-only no ik
  ["inkling-2-mini"]="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf inkling-gsq-rco/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
  # inkling-2-mini-mmproj aposentado junto (lane ik text-only; mmproj inkling2v nao carrega no ik)
  # Groot-19B-A3B (GrootTeam distill, qwen35moe) + MiniPlus IsValorum — revival 15/nov da lane aposentada
  ["groot-19b"]="IsValorum/Groot-19B-A3B-261023-APEX-I-MiniPlus-V2.1-GGUF Groot-19B-A3B-261023.APEX-I-MiniPlus-V2.1.gguf groot-19b/Groot-19B-A3B-261023.APEX-I-MiniPlus-V2.1.gguf"
  ["groot-19b-mmproj"]="IsValorum/Groot-19B-A3B-261023-APEX-I-MiniPlus-V2.1-GGUF mmproj-GrootTeam_Groot-19B-A3B-261023-q8_0.gguf groot-19b/mmproj-GrootTeam_Groot-19B-A3B-261023-q8_0.gguf"
  # [REMOVED Sep 2026] qwen3.5-9b — user request
  # [REMOVED] gemma4-e4b — disabled Jul 2026, redundant with E2B (no code use case)
  # ["gemma4-e4b"]="unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q4_K_M.gguf"
  # ["gemma4-e2b"]="google/gemma-4-E2B-it-qat-q4_0-gguf gemma-4-E2B_q4_0-it.gguf"  # REMOVED Sep 10 2026
  # [REMOVED] gemma4-12b — incompetent at code, 6.7GB freed, Jun 2026
#   [REMOVED] gemma4-e2b (PTQ) — superseded by QAT, Jun 2026
  # [REMOVED] nemotron-3-nano-4b — poor quality, superseded by Qwen3.5-4B/9B
  ["lfm2.5-vl-450m"]="LiquidAI/LFM2.5-VL-450M-GGUF LFM2.5-VL-450M-Q8_0.gguf"
  # LFM2.5-VL-1.6B-Extract — structured vision extraction, returns JSON not free-form text
  # lfm2 arch — upstream llama.cpp ONLY (ik_llama.cpp does not support lfm2)
  ["lfm2.5-vl-1.6b-extract"]="LiquidAI/LFM2.5-VL-1.6B-Extract-GGUF LFM2.5-VL-1.6B-Extract-Q4_K_M.gguf"
  # LFM2.5-VL-450M-Extract — ultra-light structured extraction (450M params)
  # Same Extract family as 1.6B but smaller — edge deployment, faster inference
  ["lfm2.5-vl-450m-extract"]="LiquidAI/LFM2.5-VL-450M-Extract-GGUF LFM2.5-VL-450M-Extract-Q4_K_M.gguf"
  # LFM2.5-VL-450M-Hand-Tracking — fine-tuned hand detection VLM (luksamuk)
  # Trained from LFM2.5-VL-450M-Extract on HaGRID+COCO, 100% acc, 0 FP, 0 FN
  # Q8_0 (379MB) + Q4_K_M (229MB) + mmproj F16 (190MB)
  ["lfm2.5-vl-450m-hand-tracking-q8_0"]="luksamuk/LFM2.5-VL-450M-Hand-Tracking-GGUF LFM2.5-VL-450M-hand-tracking-Q8_0.gguf"
  ["lfm2.5-vl-450m-hand-tracking-q4_k_m"]="luksamuk/LFM2.5-VL-450M-Hand-Tracking-GGUF LFM2.5-VL-450M-hand-tracking-Q4_K_M.gguf"
  # [REMOVED] lfm2.5-1.2b — superseded by LFM2.5-8B-A1B, disabled May 2026
  # Only Instruct variant was in fleet; Thinking variant never downloaded
  # [REMOVED] lfm2.5-1.2b-think — superseded by LFM2.5-8B-A1B, disabled May 2026
  ["lfm2-24b"]="LiquidAI/LFM2-24B-A2B-GGUF LFM2-24B-A2B-Q4_K_M.gguf"
  # Granite 4.1 — dense, Apache 2.0, strong tool-calling + code
  # NOTE: Gemma 4 MTP assistants available but NOT useful on RTX 3050 6GB
  # E2B: MTP overhead > speedup (10.6 vs 38.3 tok/s). E4B: OOM with MTP.
  # To download+convert manually for other hardware:
  #   hf download google/gemma-4-E2B-it-assistant --local-dir ~/.llama-models/gemma-4-E2B-it-assistant
  #   python3 ~/git/ik_llama.cpp/convert_hf_to_gguf.py ~/.llama-models/gemma-4-E2B-it-assistant --outfile ~/.llama-models/gemma-4-E2B-it-assistant-Q4_K_M.gguf --outtype q4_k_m
  # glm-4.7-flash removed
  ["qwen3.6-35b-a3b"]="mudler/Qwen3.5-35B-A3B-APEX-GGUF Qwen3.5-35B-A3B-APEX-I-Compact.gguf Qwen3.6-35B-A3B-APEX-I-Compact.gguf"
  # Ornith-1.0-35B — post-trained Qwen 3.5 35B MoE, self-scaffolding agentic coding RL
  # Same qwen35moe arch as Qwen 3.6 — ik_llama compatible, K-quants standard
  # APEX I-Compact ~16.5GB — 22% smaller than Q4_K_M, imatrix v1.3 calibrated
  ["ornith-1.0-35b"]="mudler/Ornith-1.0-35B-APEX-GGUF Ornith-1.0-35B-APEX-I-Compact.gguf"
  # KAT-Coder-V2.5-Dev — post-trained Qwen 3.6 35B MoE, SFT+RL agentic coding (SWE-bench 69.4)
  # Same qwen35moe arch — ik_llama compatible, same APEX Compact footprint as Ornith
  ["kat-coder-v2.5-dev"]="mudler/KAT-Coder-V2.5-Dev-APEX-GGUF KAT-Coder-V2.5-Dev-APEX-I-Compact.gguf"
  # [REMOVED] granite-4.0-h-1b — removed from fleet May 2026
  ["qwopus-35b"]="mudler/Qwopus3.6-35B-A3B-v1-APEX-GGUF Qwopus3.6-35B-A3B-v1-APEX-I-Compact.gguf"
  # [REMOVED] gemma4-26b-a4b APEX I-Compact — superseded by QAT Q4_0 (faster, smaller, same quality)
  # [REMOVED] gemma4-26b-a4b QAT Q4_0 — removed from fleet Jun 2026 (replaced by Qwen 3.6 + North Mini Code)
  # GPT-2 124M — museum piece (2019 original). NOT downloadable via script:
  # GGUF is a LOCAL conversion of openai-community/gpt2 safetensors
  # (hf download openai-community/gpt2 model.safetensors config.json merges.txt
  #  vocab.json tokenizer_config.json + convert_hf_to_gguf.py --outtype f16).
  # Conversion requires the h.0.attn.bias patch in conversion/gpt2.py (see model YAML).
  # ["gpt-2-124m"]="<local conversion>"
  ["gpt-oss-20b"]="unsloth/gpt-oss-20b-GGUF gpt-oss-20b-Q4_K_M.gguf"
  # North-Mini-Code — Cohere 30B-A3B MoE agentic coding model, Q4_K_M (18.6 GB)
  # Architecture: cohere2moe — requires ik_llama patches (see model YAML for details)
  # Re-activated Jul 2026
  # [DISABLED 2026-07-10] Laguna XS 2.1 — kernel OOM killer, 257 experts expand to 29GB RAM
  # ["laguna-xs-2.1"]="AtomicChat/Laguna-XS-2.1-GGUF Laguna-XS-2.1-Q3_K_M.gguf"
  # [REMOVED] ministral-3-3b — removed from fleet May 2026
  # MiniCPM-V 4.6 — VLM with SigLIP2-400M, Qwen3.5-0.8B backbone, 256K ctx, video+image+text
  # Uses qwen35 arch — supported in both ik_llama.cpp and upstream
  # Q5_K_M: good q/size ratio for a 1.3B model that fits entirely in VRAM
  ["minicpm-v-4.6"]="openbmb/MiniCPM-V-4.6-gguf MiniCPM-V-4_6-Q5_K_M.gguf"
  # [APOSENTADO 21/dez/2026] MiniCPM-V 4.7 35B-A3B — fora da frota (GGUF deletado, backup HD); entrada histórica abaixo (IsValorum/nov-era)
  # ["minicpm-v-4.7-35b"]="IsValorum/..."
  # ["minicpm-v-4.7-35b-mmproj"]="IsValorum/..."
  # Qwen3-VL-4B-Instruct — dense 4B VLM with native 2D/3D grounding, qwen3vl arch
  ["qwen3-vl-4b"]="Qwen/Qwen3-VL-4B-Instruct-GGUF Qwen3VL-4B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
  # LFM2.5-VL-3B — Liquid AI VLM with SigLIP2 NaFlex, grounding + OCR with layout, lfm2_vl arch
  ["lfm2.5-vl-3b"]="LiquidAI/LFM2.5-VL-3B-GGUF LFM2.5-VL-3B-Q6_K.gguf"
  # SmolVLM2-500M-Video — ultra-light video VLM, llama arch, 500M params
  ["smolvlm2-500m-video"]="ggml-org/SmolVLM2-500M-Video-Instruct-GGUF SmolVLM2-500M-Video-Instruct-Q8_0.gguf mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
  # [REMOVED] minicpm5-1b — disabled Jul 2026, LFM2.5-230M better for tool calling at smaller size
  ["minicpm5-1b-agentic"]="ewinregirgojr/MiniCPM5-1B-Agentic-Tooluse-GGUF MiniCPM5-1B-Agentic-Tooluse-Nemotron-DPO.Q4_K_M.gguf"
  # SmolLM3-3B — HuggingFace dense model, dual tool-calling (XML+Python), 128K ctx
  # Uses smollm3 arch — supported in both ik_llama.cpp and upstream
  ["smolllm3-3b"]="unsloth/SmolLM3-3B-GGUF SmolLM3-3B-UD-Q5_K_XL.gguf"
  # [REMOVED] littlelamb-0.3b-tc — removed from fleet Jun 2026 (tool-calling broken, too small)
  # WebWorld-8B — Qwen3-8B web world model, predicts next page state given current state + action
  # Uses qwen3 arch — ik_llama.cpp segfaults, use upstream only
  # i1 (imatrix) quantization for better quality at aggressive compression
  ["webworld-8b"]="mradermacher/WebWorld-8B-i1-GGUF WebWorld-8B.i1-Q5_K_M.gguf"
  # [REMOVED] ds-r1-distill-14b — Dense 14B, poor perf on RTX 3050, SSD pressure
  # [REMOVED] ds-r1-distill-32b — Dense 32B, very slow on limited VRAM, SSD pressure
  # [REMOVED] qwen3.5-9b-ace — analyzed, worse perplexity than 9B regular (no imatrix)
  # Qwopus3.5-9B-Coder — Qwen3.5-9B fine-tuned for agentic coding + tool calling (Trace Inversion + GLM-5.1 traces)
  # Uses qwen35 arch — supported in both ik_llama.cpp and upstream
  # "Coder" name = agentic coding focus, but also does browser/memory/delegation traces
  ["qwopus-coder-9b"]="Jackrong/Qwopus3.5-9B-Coder-GGUF Qwopus3.5-9B-coder-Exp-Q4_K_M.gguf"
  # Hy-MT2-1.8B — Tencent Hunyuan Translation Model v2.0, 33 langs + 5 dialects
  # Uses hunyuan_v1_dense arch — upstream llama.cpp ONLY (no ik support)
  # Potential TranslateGemma alternative for Sprachspiel translate mode
  ["hy-mt2-1.8b"]="tencent/Hy-MT2-1.8B-GGUF Hy-MT2-1.8B-Q4_K_M.gguf"
  # [REMOVED] translategemma-4b — removed from fleet Jun 2026 (unused)
  # ["translategemma-4b"]="mradermacher/translategemma-4b-it-GGUF translategemma-4b-it.Q4_K_M.gguf"
  # Qwen3.5-4B-abliterated -- refusal-removed variant (Huihui/Qwen3.5-4B-abliterated)
  # Same qwen35 arch as base Qwen3.5-4B, Abliterix orthogonalized steering
  # Renamed from Qwen3.5-4B-abliterated-i1-GGUF to Huihui-Qwen3.5-4B-abliterated-GGUF (Aug 2026)
  # [REMOVED Sep 2026] qwen3.5-4b-abliterated — user request
  # GLM-OCR -- OCR and document understanding specialist (glm4 arch, mmproj required)
  # #1 on OmniDocBench V1.5 (94.62). Complements LFM2.5-VL-450M.
  # Q8_0 model + Q8_0 mmproj from official ggml-org release
  ["glm-ocr"]="ggml-org/GLM-OCR-GGUF GLM-OCR-Q8_0.gguf"
  # MiniCPM-OCR 1.0 -- OpenBMB doc parsing (text/table/formula, EN+zh), arch qwen35
  # backbone 752M Q8_0 (812 MB) + mmproj F16 4x-downsample (901 MB, scale_factor 2)
  ["minicpm-ocr-1.0"]="openbmb/MiniCPM-OCR-1.0-gguf MiniCPM-OCR-1_0-Q8_0.gguf minicpm-ocr-1.0/MiniCPM-OCR-1_0-Q8_0.gguf"
  # MiniCPM-OCR-Jev -- OpenBMB OCR candidate quality scorer (decision, CPU-only)
  # backbone 1.9B Q8_0 (2.01 GB) + mmproj F16 (671 MB)
  ["minicpm-ocr-jev"]="openbmb/MiniCPM-OCR-Jev-gguf MiniCPM-OCR-Jev-Q8_0.gguf minicpm-ocr-jev/MiniCPM-OCR-Jev-Q8_0.gguf"
  # MiniCPM-OCR DSpark draft -- speculative draft head (arch dflash, block_size 15)
  # paired with minicpm-ocr-1.0 via --spec-type draft-dspark; not standalone
  ["minicpm-ocr-dspark"]="openbmb/MiniCPM-OCR-1.0-DSpark-gguf dspark-MiniCPM-OCR-1_0-Q8_0.gguf minicpm-ocr-dspark/dspark-MiniCPM-OCR-1_0-Q8_0.gguf"
  # ["pingo-ptbr-edge"] — repo inteiro (nao e arquivo unico): arm dedicada no case (hf download do repo completo -> audio/pingo-ptbr-edge)
  # Nomic Embed v2 MoE -- embedding model for RAG/semantic search/similarity
  # 475M params (305M active), 768-dim with Matryoshka, 100+ languages
  # Q4_K_M only 328MB -- runs via /v1/embeddings with --embeddings --pooling mean
  ["nomic-embed-text-v2-moe"]="nomic-ai/nomic-embed-text-v2-moe-GGUF nomic-embed-text-v2-moe.Q4_K_M.gguf nomic-embed-text-v2-moe-Q4_K_M.gguf"
  # Nemotron-3-Embed-1B -- NVIDIA multilingual embedding model for RAG/semantic search
  # 1.14B params (pruned from Ministral-3-3B), 2048-dim mean-pooled, 34 languages
  # Q8_0 ~1.2 GB -- MANUAL CONVERSION (no community Q8_0 GGUF available)
  # Converted from BF16 safetensors -> F16 GGUF -> Q8_0 via llama.cpp convert_hf_to_gguf.py + llama-quantize
  # Steps: 1) hf download nvidia/Nemotron-3-Embed-1B-BF16 2) Patch config.json architectures to Ministral3ForCausalLM
  # 3) python3 convert_hf_to_gguf.py --outtype f16 4) llama-quantize Q8_0 5) Clean up safetensors + F16
  ["nemotron-3-embed-1b"]="LOCAL nemotron-3-embed-1b/nemotron-3-embed-1b-Q8_0.gguf"
  # EmbeddingGemma 2 — Google multimodal embedding (texto+img+audio+video, 768d MRL, Apache 2.0)
  # 740M (texto 270M + vision 170M + audio 300M), ctx 8K — lançado 06/10/2026
  # Q8_0 texto (~310 MB) + mmproj Q8_0 vision+audio (~555 MB) — ggml-org oficial
  ["embeddinggemma-2"]="ggml-org/embeddinggemma-2-GGUF embeddinggemma-2-Q8_0.gguf embeddinggemma-2/embeddinggemma-2-Q8_0.gguf"
  ["embeddinggemma-2-mmproj"]="ggml-org/embeddinggemma-2-GGUF mmproj-embeddinggemma-2-Q8_0.gguf embeddinggemma-2/mmproj-embeddinggemma-2-Q8_0.gguf"
  # Nanbeige4.1-3B — BOSS Zhipin dense 3B reasoning + agentic coding model
  # Architecture: LlamaForCausalLM (llama) — supported in ALL backends
  # Q4_K_M ~1.8 GB — fits entirely in 6GB VRAM with room to spare
  # ALWAYS THINKS (no [handle-think-EXTINTO 12/nov/2026] toggle) — uses think/end_think format (same as Qwen3)
  # Tool calling uses XML func_call tags — NOT OpenAI-compatible JSON
  # head_dim=128 → attn_rot ✅, vocab 166K (larger than Qwen3.5's 151K)
  # [REMOVED] nanbeige4.1-3b — multi-turn tool calling broken (#22684), GGUF deleted
  # Nanbeige4.2-3B — Looped Transformer (22 layers x2 = 44 effective), 3B non-embedding
  # Architecture: nanbeige — supported in upstream llama.cpp (PR #25994, #27730)
  # Multi-turn tool calling FIXED vs 4.1. Thinking toggle via enable_thinking.
  # Q4_K_M ~2.4 GB — fits entirely in 6GB VRAM
  ["nanbeige4.2-3b"]="owao/Nanbeige4.2-3B-GGUF Nanbeige4.2-3B-Q4_K_M.gguf nanbeige4.2-3b/nanbeige4.2-3b-Q4_K_M.gguf"
  # Nanbeige4.3-3B — Looped Transformer (22 layers x2 = 44 effective), 3B non-embedding, 512K native
  # Architecture: nanbeige (same as 4.2) — no fork needed, upstream build 4333+
  # Vendor official GGUF: QAD + RL-QAT quant-aware training (Q6_K rec, Q4_K_M KV target q5_1/q5_1)
  # Q4_K_M ~2.60 GiB — fits entirely in 6GB VRAM
  ["nanbeige4.3-3b"]="Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q4_K_M.gguf nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf"
  # nanbeige4.3-3b-q6: quant ladder A/B (Q6_K recommended do vendor) — fora do disco 09/dez (peso nao usado);
  # re-download pra A/B quant, 3.72 GB
  ["nanbeige4.3-3b-q6"]="Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q6_K.gguf nanbeige4.3-3b/Nanbeige4.3-3B-Q6_K.gguf"
  # Ornith-1.5-35B ONYX (el4) — APEX-evolution quant, MTP head PRESERVED (blk.40.nextn Q8_0)
  # compact tier 16.4GB — experiment vs incumbent APEX Compact (15.4GB, MTP stripped)
  ["ornith-1.5-35b-onyx"]="el4/Ornith-1.5-35B-A3B-ONYX-GGUF Ornith-1.5-35B-A3B-ONYX-compact.gguf ornith-1.5-35b/Ornith-1.5-35B-A3B-ONYX-compact.gguf"
  # Mellum2-12B-A2.5B-Thinking — JetBrains MoE 12B/2.5B, reasoning + tool calling
  # Architecture: Qwen3-MoE derivative (MellumForCausalLM alias registered in ik)
  # MANUAL CONVERSION (2026-06-01): no community GGUF available yet
  # Converted from BF16 safetensors → F16 GGUF → Q4_K_M via ik_llama.cpp's convert_hf_to_gguf.py
  # Steps: 1) Register MellumForCausalLM alias 2) Patch rope_parameters 3) Add mellum tokenizer hash 4) Convert F16 5) Quantize Q4_K_M
  # Swap for community GGUF when available
  ["mellum2-12b-thinking"]="LOCAL Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf"
  # Ornstein 3.6 35B SABER — Qwen3.6-35B-A3B NSC-ACE-SABER fine-tune, +2.87pp BFCL tool calling
  # Architecture: qwen35moe (same as Qwen3.6-35B-A3B-APEX), no APEX quant, standard Q4_K_M
  # TEST ONLY: evaluating as potential replacement for Qwen3.6-APEX
  ["ornstein-36-35b"]="GestaltLabs/Qwen3.6-35B-A3B-NSC-ACE-SABER-GGUF Qwen3.6-35B-A3B-NSC-ACE-SABER-Q4_K_M.gguf"
  # AgentWorld-35B — reactivated Jul 2026, switched to mudler APEX I-Compact (16.5GB vs 20GB Q4_K_M)
  ["agentworld-35b"]="mudler/Qwen-AgentWorld-35B-A3B-APEX-GGUF Qwen-AgentWorld-35B-A3B-APEX-I-Compact.gguf"
  # Agents-A1-35B — 35B MoE agentic model, Qwen3.5 base, long-horizon search + tool calling
  ["agents-a1-35b"]="mudler/Agents-A1-APEX-GGUF Agents-A1-APEX-I-Compact.gguf"
  # Nex-N2-mini — 35B MoE agentic (Qwen3.5-35B-A3B-Base), APEX I-Compact (~16.5 GB)
  # Re-activated Jul 2026 (second chance, benchmark comparison)
  # GLM-4.7-Flash — 30B MoE with MLA (Multi-head Latent Attention), 4 active experts
  # deepseek2 arch, smallest 35B-class in fleet (14.6GB), Apache-2.0
  ["glm-4.7-flash"]="mudler/GLM-4.7-Flash-APEX-GGUF GLM-4.7-Flash-APEX-I-Compact.gguf"
  # Athenas-Symbiote-9B — Qwen3.5-9B LoRA fine-tune for Brazilian Portuguese (legal/OAB/ENEM)
  # Instruct model, 32K context, qwen35 arch — ik_llama compatible
  # Q4_K_M ~5.63 GB — fits in VRAM with --fit
  ["athenas-symbiote-9b"]="Kodjaoglanian/Athenas-Symbiote-9B-GGUF Athenas-Symbiote-9B-Q4_K_M.gguf"
  # Decision models (System One, /v1/systemone #29818) — judges for laya-snake
  # Official ggml-org conversions (BF16); routing pending llama-swap #1195
  ["laya"]="ggml-org/Laya-GGUF Laya-BF16.gguf decision-models/Laya-GGUF/Laya-BF16.gguf"
  ["julia-1"]="ggml-org/Julia-1-GGUF Julia-1-BF16.gguf decision-models/Julia-1-GGUF/Julia-1-BF16.gguf"
)

# Multimodal projector files (downloaded alongside their vision models)
# Format: "repo filename [local_filename]"
declare -A MMPROJ=(
  ["saluki-27b"]="ConwayResearch/Underdog-Saluki-27B-1.0 mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf saluki-27b/mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf"
  # mmproj bonsai-27b: aposentado junto (GGUF preservado)
  # mmproj 3d-coder: aposentado 12/nov/2026 junto do modelo (restaurar no epitaph)
  ["lfm2.5-vl-450m"]="LiquidAI/LFM2.5-VL-450M-GGUF mmproj-LFM2.5-VL-450m-F16.gguf"
  ["lfm2.5-vl-1.6b-extract"]="LiquidAI/LFM2.5-VL-1.6B-Extract-GGUF mmproj-LFM2.5-VL-1.6B-Extract-F16.gguf"
  ["lfm2.5-vl-450m-extract"]="LiquidAI/LFM2.5-VL-450M-Extract-GGUF mmproj-LFM2.5-VL-450M-Extract-F16.gguf"
  # LFM2.5-VL-450M-Hand-Tracking — shared mmproj (same vision encoder as Extract)
  ["lfm2.5-vl-450m-hand-tracking-q8_0"]="luksamuk/LFM2.5-VL-450M-Hand-Tracking-GGUF mmproj-LFM2.5-VL-450M-hand-tracking-F16.gguf"
  # LFM2.5-VL-3B mmproj — Q8_0 vision encoder (583 MB)
  ["lfm2.5-vl-3b"]="LiquidAI/LFM2.5-VL-3B-GGUF mmproj-LFM2.5-VL-3B-Q8_0.gguf"
  ["lfm2.5-vl-450m-hand-tracking-q4_k_m"]="luksamuk/LFM2.5-VL-450M-Hand-Tracking-GGUF mmproj-LFM2.5-VL-450M-hand-tracking-F16.gguf"
  ["qwen3.6-35b-a3b"]="mudler/Qwen3.5-35B-A3B-APEX-GGUF mmproj-F16.gguf mmproj-Qwen3.6-35B-A3B-F16.gguf"
  ["qwen4-35b-a3b"]="unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf Qwen4-35B-A3B/mmproj-F16.gguf"
  ["qwen4-35b-a3b-icompact-mmproj"]="mudler/Qwen4-35B-A3B-APEX-GGUF mmproj-Qwen4-35B-A3B-F16.gguf Qwen4-35B-A3B/APEX-I-Compact/mmproj-Qwen4-35B-A3B-F16.gguf"
  ["qwen4-35b-a3b-uncensored-mmproj"]="mudler/Qwen4-35B-A3B-Uncensored-APEX-GGUF mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf Qwen4-35B-A3B/Uncensored-APEX-I-Compact/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
  ["qwen3.5-4b"]="unsloth/Qwen3.5-4B-GGUF mmproj-F16.gguf mmproj-Qwen3.5-4B-F16.gguf"
  # [REMOVED Sep 2026] qwen3.5-9b mmproj — user request
  ["gemma4-e4b"]="unsloth/gemma-4-E4B-it-GGUF mmproj-F16.gguf mmproj-gemma-4-E4B-F16.gguf"
# [REMOVED] gemma4-e2b mmproj — deleted Jun 2026, vision not needed (dedicated VLMs in fleet)
  ["qwen3.5-0.8b"]="unsloth/Qwen3.5-0.8B-GGUF mmproj-F16.gguf mmproj-Qwen3.5-0.8B-F16.gguf"
  # [REMOVED] ministral-3-3b mmproj — removed from fleet May 2026
  # MiniCPM-V 4.6 — mmproj includes SigLIP2-400M vision encoder (1.03 GB F16)
  ["minicpm-v-4.6"]="openbmb/MiniCPM-V-4.6-gguf mmproj-model-f16.gguf mmproj-MiniCPM-V-4.6-F16.gguf"
  # Qwen3-VL-4B mmproj — Q8_0 vision encoder (454 MB)
  ["qwen3-vl-4b"]="Qwen/Qwen3-VL-4B-Instruct-GGUF mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
  # SmolVLM2-500M-Video mmproj — Q8_0 vision encoder (109 MB)
  ["smolvlm2-500m-video"]="ggml-org/SmolVLM2-500M-Video-Instruct-GGUF mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
  # Qwopus3.5-9B-Coder — vision model, mmproj renamed for clarity
  ["qwopus-coder-9b"]="Jackrong/Qwopus3.5-9B-Coder-GGUF mmproj.gguf mmproj-Qwopus3.5-9B-coder-F16.gguf"
  # MiniCPM-OCR 1.0 mmproj -- F16 vision projector, 4x downsample ONLY (no 16x variant)
  ["minicpm-ocr-1.0"]="openbmb/MiniCPM-OCR-1.0-gguf mmproj-model-f16-4x.gguf minicpm-ocr-1.0/mmproj-model-f16-4x.gguf"
  # MiniCPM-OCR-Jev mmproj -- F16 vision projector (671 MB)
  ["minicpm-ocr-jev"]="openbmb/MiniCPM-OCR-Jev-gguf mmproj-model-f16.gguf minicpm-ocr-jev/mmproj-model-f16.gguf"
  # DSpark draft has NO mmproj (uses the minicpm-ocr-1.0 projector; draft-only repo)
  # GLM-OCR mmproj -- Q8_0 vision projection model
  ["glm-ocr"]="ggml-org/GLM-OCR-GGUF mmproj-GLM-OCR-Q8_0.gguf"
  # [REMOVED] nemotron-omni-30b mmproj — model replaced by AgentWorld (no vision)

)

# Legacy aliases with colons (for backwards compatibility)
declare -A ALIASES=(
  ["qwen3.5:4b"]="qwen3.5-4b"
  # [REMOVED Sep 2026] qwen3.5:9b alias
  ["gemma4:e4b"]="gemma4-e4b"
  ["gemma4:e2b"]="gema4-e2b"
  ["nemotron-3-nano:4b"]="nemotron-3-nano-4b"
)

download_model() {
  local key="$1"
  
  # Resolve legacy aliases (colon -> hyphen)
  if [[ -n "${ALIASES[$key]}" ]]; then
    echo "Note: '$key' is deprecated, use '${ALIASES[$key]}' instead"
    key="${ALIASES[$key]}"
  fi
  
  local repo_file="${MODELS[$key]}"
  
  if [[ -z "$repo_file" ]]; then
    echo "Error: Unknown model '$key'"
    echo "Available: raon-1-nano, groot-19b, groot-19b-mmproj, qwen38-flash-next-1m, qwen38-flash-next-1m-mtp, cyber-tiel-coder, cyber-tiel-coder-mtp, cyber-tiel-coder-mmproj, inkling-2-mini, qwen3.5-4b, nanbeige4.2-3b, nanbeige4.3-3b, gemma4-e4b, gemma4-e2b, lfm2.5-vl-450m, lfm2.5-vl-1.6b-extract, lfm2.5-8b-a1b, lfm2.5-2.6b, qwen2.5-coder-1.5b-pollard, qwen3.6-35b-a3b, ornith-1.0-35b, kat-coder-v2.5-dev, agentworld-35b, agents-a1-35b, glm-4.7-flash, athenas-symbiote-9b, qwopus-35b, gpt-oss-20b, minicpm-v-4.6, qwen3-vl-4b, smolvlm2-500m-video, minicpm5-1b-agentic, smolllm3-3b, webworld-8b, qwopus-coder-9b, hy-mt2-1.8b, glm-ocr, minicpm-ocr-1.0, minicpm-ocr-jev, minicpm-ocr-dspark, openbonsai-qwen3.5-9b, nomic-embed-text-v2-moe, nemotron-3-embed-1b, mellum2-12b-thinking, ornstein-36-35b, laya, julia-1, qwen4-35b-a3b, qwen4-35b-a3b-shard2, qwen4-35b-a3b-mmproj, qwen4-35b-a3b-icompact, qwen4-35b-a3b-icompact-mmproj, qwen4-35b-a3b-uncensored, qwen4-35b-a3b-uncensored-mmproj, pingo-ptbr-edge, all"
    return 1
  fi
  
  # Parse arguments: repo, remote_filename, [local_filename]
  local repo remote_file local_file
  read -r repo remote_file local_file <<< "$repo_file"
  
  # If no local filename specified, use remote filename
  local_file="${local_file:-$remote_file}"
  
  echo "Downloading $remote_file from $repo..."
  
  if [[ -f "$MODELS_DIR/$local_file" ]]; then
    echo "  ✓ Already exists: $MODELS_DIR/$local_file"
  else
    # Download directly to models dir (avoids tmpfs /tmp for large models)
    hf download "$repo" "$remote_file" --local-dir "$MODELS_DIR"
    
    # Rename if needed (mkdir -p handles local filenames in subdirectories)
    if [[ "$remote_file" != "$local_file" ]]; then
      echo "  Renaming: $remote_file → $local_file"
      mkdir -p "$MODELS_DIR/$(dirname "$local_file")"
      mv "$MODELS_DIR/$remote_file" "$MODELS_DIR/$local_file"
    fi
    
    echo "  ✓ Downloaded: $MODELS_DIR/$local_file"
  fi
  
  # Download mmproj if applicable
  local mmproj_entry="${MMPROJ[$key]}"
  if [[ -n "$mmproj_entry" ]]; then
    local mmproj_repo mmproj_remote_file mmproj_local_file
    read -r mmproj_repo mmproj_remote_file mmproj_local_file <<< "$mmproj_entry"
    mmproj_local_file="${mmproj_local_file:-$mmproj_remote_file}"
    
    echo "Downloading mmproj: $mmproj_remote_file from $mmproj_repo..."
    
    if [[ -f "$MODELS_DIR/$mmproj_local_file" ]]; then
      echo "  ✓ Already exists: $MODELS_DIR/$mmproj_local_file"
    else
      hf download "$mmproj_repo" "$mmproj_remote_file" --local-dir "$MODELS_DIR"
      
      if [[ "$mmproj_remote_file" != "$mmproj_local_file" ]]; then
        echo "  Renaming: $mmproj_remote_file → $mmproj_local_file"
        mv "$MODELS_DIR/$mmproj_remote_file" "$MODELS_DIR/$mmproj_local_file"
      fi
      echo "  ✓ Downloaded mmproj: $MODELS_DIR/$mmproj_local_file"
    fi
  fi
}

show_sizes() {
  echo ""
  echo "Model Sizes (quantization noted):"
  echo "  qwen38-flash-next-1m  ~74.5 GB (UD-IQ1_M, split 3) + 2.2 GB MTP draft - lane EXPERIMENTAL cafe -cmoe, qwen4exp"
  echo "  qwen4-35b-a3b         26.6 GB (UD-IQ2_M split 2) + 0.9 GB mmproj F16 - Qwen4 flagship MoE, vanilla -cmoe, engram file-backed, 1M native"
  echo "  qwen4-35b-a3b-icompact 29.3 GB (mudler APEX-I-Compact) + 0.9 GB mmproj F16 - variante preservada (04/dez/2026), ik -cmoe/-dple"
  echo "  qwen4-35b-a3b-uncensored 29.3 GB mudler uncensored I-Compact + 0.9 GB mmproj BF16 - QUANT VIVO da lane (05/dez/2026), ik -cmoe/-dple/-dexp"
  echo "  qwen3.5-0.8b          ~0.47 GB  (UD-Q3_K_XL) + ~0.20 GB mmproj - Tiny, vision+text"
  echo "  qwen3.5-4b            ~2.80 GB  (UD-Q4_K_XL) - ik_llama + hadamard KV, 131K ctx"
  echo "  gemma4-e4b           ~4.63 GB  (Q4_K_M) - Fits in VRAM + mmproj"
  echo "  gemma4-e2b       ~3.2 GB   (Q4_0 QAT) - Text-only, higher quality than PTQ"
  echo "  [REMOVED] gemma4-12b — incompetent at code, 6.7GB freed, Jun 2026"
#   [REMOVED] gemma4-e2b (PTQ) — superseded by QAT, Jun 2026
  echo "  [REMOVED] nemotron-3-nano-4b — poor quality"
  echo "  lfm2.5-vl-450m        0.22 GB  (Q4_0) - Fits in VRAM, vision/OCR + mmproj"
  echo "  lfm2.5-vl-1.6b-extract 0.70 GB  (Q4_K_M) + 0.82 GB mmproj - Structured vision extraction (JSON), lfm2 arch (upstream llama.cpp only)"
  echo "  lfm2.5-2.6b          ~2.22 GB  (Q6_K) - Dense hybrid, agentic RL, on-device, 128K ctx, 16 langs"
  echo "  qwen2.5-coder-1.5b-pollard ~824 MB (Pollard IQ4_XS) - FIM, imatrix, CPU-only"
  echo "  [APOSENTADO 12/nov/2026] bonsai-27b (Q1_0 1-bit + mmproj, GGUFs preservados)"
  echo "  bonsai2-27b          ~5.95 GB (PTQ1_0 v5) - ternario PrismML (fork prismml-eng branch prism)"
  echo "  openbonsai-qwen3.5-9b ~2.00 GB (PTQ1_0 ternary 1.58 bpw) - OpenBonsai Qwen3.5-9B, cafe CUDA, text-only, ~3.8 GB VRAM @131K"
  echo "  [APOSENTADO 12/nov/2026] qwen3.5-4b-3d-coder (2.71 GB + 0.64 mmproj)"
  echo "  bonsai2-27b-heretic  ~5.54 GB (PTQ1_0 ternary 1.75 bpw, heretic v2) - Bonsai 2 (Qwen3.8-27B) uncensored, cafe CUDA kernels, text-only, ~5.6 GB VRAM + ~3.5 GB RAM"
  # [REMOVED] lfm2.5-1.2b — superseded by LFM2.5-8B-A1B
  # [REMOVED] lfm2.5-1.2b-think — superseded by LFM2.5-8B-A1B
  echo "  lfm2-24b            ~14.40 GB  (Q4_K_M) - Heavy offload, MoE hybrid"
  echo "  [REMOVED] granite-4.1-3b — tool-calling failed in Pi"
  echo "  [REMOVED] granite-4.1-8b — tool-calling failed in Pi"
  echo "  [REMOVED] granite-4.0-h-1b — removed from fleet May 2026"
  # glm-4.7-flash removed
  echo "  qwen3.6-35b-a3b    ~17.30 GB  (APEX I-Compact) - Heavy offload, MoE coding + tools"
  echo "  ornith-1.0-35b     ~16.50 GB  (APEX I-Compact) - Post-trained Qwen 3.5 35B MoE, agentic coding RL"
  echo "  [APOSENTADO 15/nov/2026] qwen3.8-flash-coder — see _disabled/ epitaph"
  echo "  groot-19b          ~8.42 GB + 0.61 mmproj (MiniPlus) - distill GrootTeam 19B-A3B, agent MoE (revival)"
  echo "  cyber-tiel-coder    ~14.75 GB + 1.48 MTP + 0.61 mmproj (APEX-I-MiniPlus) - finetune cybersec da ornith-1.5 (peculiar-ragdoll), lanes cafe/ik"
  echo "  inkling-2-mini      ~9.12 GB (GSQ-RCO Q2_K_XL ISTA-DASLab) - looped MoE TML Inkling-2-Mini, ik text-only"
  echo "  kat-coder-v2.5-dev ~16.50 GB  (APEX Compact) - Post-trained Qwen 3.6 35B MoE, SOTA agentic coding (SWE-bench 69.4)"
  echo "  agents-a1-35b      ~16.50 GB  (APEX I-Compact) - 35B MoE, long-horizon search + tool calling"
  echo "  glm-4.7-flash      ~14.60 GB  (APEX I-Compact) - 30B MoE MLA, smallest 35B-class, fast"
  echo "  athenas-symbiote-9b ~5.63 GB  (Q4_K_M) - Qwen3.5-9B LoRA PT-BR legal (OAB/ENEM), 32K ctx"
  echo "  qwopus-35b        ~16.50 GB  (APEX I-Compact) - Heavy offload, MoE coding+reasoning SFT"
  # [REMOVED] gemma4-26b-a4b — removed from fleet Jun 2026
  echo "  gpt-oss-20b      ~11.00 GB  (Q4_K_M) - Heavy offload, dense coding text-only"
  echo "  minicpm-v-4.6      ~0.54 GB  (Q5_K_M) + 1.03 GB mmproj - VLM video+image+text, 256K ctx"
  echo "  qwen3-vl-4b        ~2.50 GB  (Q4_K_M) + 454 MB mmproj - VLM native grounding, 256K ctx"
  echo "  lfm2.5-vl-3b       ~2.22 GB  (Q6_K) + 583 MB mmproj - VLM grounding + OCR layout, 32K ctx"
  echo "  smolvlm2-500m-video ~437 MB  (Q8_0) + 109 MB mmproj - ultra-light video VLM, 500M"
  # [REMOVED] minicpm5-1b — disabled Jul 2026
  echo "  minicpm5-1b-agentic ~0.69 GB  (Q4_K_M) - Nemotron SFT+DPO agentic tool use fine-tune"
  echo "  smolllm3-3b         ~2.06 GB  (UD-Q5_K_XL) - Dense, dual tool-calling (XML+Python), 128K ctx"
  echo "  [REMOVED] littlelamb-0.3b-tc — tool-calling broken, too small to be useful"
  echo "  webworld-8b         ~5.90 GB  (i1-Q5_K_M) - Web world model, predicts next page state"
  echo "  ds-r1-distill-14b    [REMOVED] — poor perf on RTX 3050"
  echo "  ds-r1-distill-32b    [REMOVED] — very slow on limited VRAM"
  echo "  [REMOVED] nemotron-3-nano-4b"
  echo "  [REMOVED] qwen3.5-9b-ace — worse perplexity, no imatrix quant"
  echo "  qwopus-coder-9b      ~5.63 GB  (Q4_K_M) + mmproj - Dense 9B, agentic coding + tools"
  echo "  glm-ocr             ~0.95 GB  (Q8_0) + 0.48 GB mmproj - OCR/document specialist"
  echo "  minicpm-ocr-1.0     ~0.81 GB  (Q8_0) + 0.90 GB mmproj - doc parse OCR EN/zh + DSpark draft paired"
  echo "  minicpm-ocr-jev     ~2.01 GB  (Q8_0) + 0.67 GB mmproj - OCR quality scorer (decision, CPU-only)"
  echo "  pingo-ptbr-edge     ~5.6 MB   (repo v2: fonte C + 148 KiB de pesos + samples) - TTS pt-BR 199k params, 24 kHz, CPU-only, bridge chama c/say"
  echo "  nomic-embed-text-v2-moe  ~0.33 GB  (Q4_K_M) - Embedding, RAG/search/similarity"
  echo "  nemotron-3-embed-1b      ~1.2 GB   (Q8_0)   - Embedding, multilingual RAG (MANUAL CONVERSION)"
  echo "  nanbeige4.2-3b       ~2.40 GB  (Q4_K_M) - Looped Transformer 3B, thinking + XML tools (nanbeige fork)"
  echo "  nanbeige4.3-3b       ~2.60 GB  (Q4_K_M) - Looped Transformer 2x22 3B, 512K native, RL-QAT quant (vendor GGUF)"
  echo "  mellum2-12b-thinking  ~7.60 GB  (Q4_K_M) - JetBrains MoE 12B/2.5B, reasoning + tools (manual conversion)"
  echo "  ornstein-36-35b       ~21.70 GB (Q4_K_M) - Qwen3.6-35B NSC-ACE-SABER fine-tune, +2.87pp BFCL (test only)"
  echo "  agentworld-35b      ~16.50 GB  (APEX I-Compact) - Qwen native language world model, 7 agent environments"
  echo "  laguna-xs-2.1       ~16.10 GB  (Q3_K_M) - Poolside 33B/3B MoE agentic coding, ik_llama only"
  echo "  nemotron-omni-30b    ~22.30 GB (UD-Q4_K_XL) + 1.5 GB mmproj - NVIDIA omnimodal MoE (text+image+audio), upstream only"
  echo "  [REMOVED] lfm3-1.7b-loop ~2.10 GB (Q8_0) - LFM3 1.7B depth-loop surgery — removed 02/dez/2026 (fragment+scripts+GGUF fora)"
  echo ""
  echo "vLLM-only models (safetensors, auto-downloaded on first serve):"
  echo "  [REMOVED] granite-4.0-h-1b-vllm — removed from fleet May 2026"
  echo ""
  echo "GGUF models (removed):"
  echo "  [REMOVED] granite-4.0-h-1b — removed from fleet May 2026"
  echo ""
  echo "Legacy names with colons (still work):"
  echo "  qwen3.5:4b   → qwen3.5-4b"
  echo "  gemma4:e4b   → gemma4-e4b"
  echo "  gemma4:e2b   → gemma4-e2b"
  echo "  nemotron-3-nano:4b → nemotron-3-nano-4b"
  echo ""
}

# Main
case "${1:-qwen3.5-4b}" in

  "pingo-ptbr-edge")
    # Repo inteiro (nao e arquivo unico): v2 = fonte C + pesos 148 KiB + samples.
    pingo_dst="$MODELS_DIR/audio/pingo-ptbr-edge"
    if [[ -f "$pingo_dst/model.safetensors" ]]; then
      echo "  ✓ Already exists: $pingo_dst"
    else
      mkdir -p "$pingo_dst"
      hf download semfence/pingo-ptbr-edge --local-dir "$pingo_dst"
      echo "  ✓ Downloaded: $pingo_dst"
    fi
    [[ -x "$pingo_dst/c/say" ]] || { make -C "$pingo_dst/c" >/dev/null && echo "  ✓ Built: $pingo_dst/c/say"; }
    ;;
  *)
    download_model "$1"
    ;;
  "qwen3.5:4b"|"qwen3.5:9b"|"gemma4:e4b"|"gemma4:e2b")
    # Legacy aliases with colons
    show_sizes
    download_model "$1"
    ;;
  "all")
    show_sizes
    echo "Downloading all models..."
    for key in "${!MODELS[@]}"; do
      download_model "$key"
    done
    ;;
  "sizes")
    show_sizes
    ;;
  *)
    echo "Unknown model: $1"
    exit 1
    ;;
esac

echo ""
echo "Models directory: $MODELS_DIR"
echo "Contents:"
ls -lh "$MODELS_DIR"/*.gguf 2>/dev/null || echo "  (no GGUF files yet)"
