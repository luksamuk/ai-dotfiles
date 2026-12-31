# llama-swap Configuration

This directory contains configuration files for running local LLMs with 
[llama-swap](https://github.com/mostlygeek/llama-swap) - a model swapping proxy 
for llama.cpp.

> **📋 Config Architecture:** The config is now split into modular fragments.
> See [ARCHITECTURE.md](ARCHITECTURE.md) for the full structure, workflow, and build process.
> **Do not edit `config.yaml` directly** — edit model fragments in `models/` and run `python3 build-config.py`.

## Overview

**Hardware Target:** NVIDIA RTX 3050 Laptop (6GB VRAM)

This configuration uses a **dual-binary setup** for optimal performance:
- **llama.cpp** (upstream) for dense models — better mmap performance
- **ik_llama.cpp** (Iwan Kawrakow's fork) for MoE models — faster prompt processing via pinned memory

For details on why two binaries, benchmark results, and flag differences, see [docs/BINARIES.md](docs/BINARIES.md).

## Documentation

| Document | Content |
|----------|---------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Config fragment system — how `models/`, `config-base.yaml`, and `build-config.py` work |
| [docs/BINARIES.md](docs/BINARIES.md) | ik_llama.cpp vs upstream — benchmarks, flags, known limitations |
| [docs/SETUP.md](docs/SETUP.md) | Prerequisites, installation, model downloads |
| [docs/USAGE.md](docs/USAGE.md) | Running llama-swap, CLI commands, testchat |
| [docs/MODEL-GUIDE.md](docs/MODEL-GUIDE.md) | Model selection — standard, thinking, tool-calling, vLLM models |
| [docs/CONFIG-DETAILS.md](docs/CONFIG-DETAILS.md) | Key parameters, `--fit` behavior, VRAM considerations |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | OOM errors, model not loading, slow inference |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Version history and changes |

## Quick Start

```bash
# Start the service
systemctl --user restart llama-swap

# List available (active) models
llama-swap-cli list

# Chat with a model
llama-swap-cli testchat qwen4-35b-a3b

# Rebuild config after editing fragments
cd ~/git/ai-dotfiles/llama-swap
python3 build-config.py
# The daemon runs with -watch-config: it reloads the new config automatically.
# NEVER send SIGHUP. Note: a reload can cut an in-flight streaming request —
# avoid rebuilding while a benchmark or long inference session is running.
```

See [docs/USAGE.md](docs/USAGE.md) for full usage details and [docs/SETUP.md](docs/SETUP.md) for installation.

## Related Files

| File | Purpose |
|------|---------|
| `config.yaml` | ⚡ Generated config — do not edit directly |
| `config-base.yaml` | Header + macros (source of truth) |
| `config-footer.yaml` | Hooks + matrix (source of truth) |
| `build-config.py` | Assembles fragments into `config.yaml` |
| `models/*.yaml` | Active model definitions |
| `models/_disabled/*.yaml` | Disabled models (out of the build) |
| `models/_retired/*.yaml` | Aposentados com honras (out of the build; epitáfio + restore) |
| `models/_removed/*.yaml` | Dead code (reference only, not built) |
| `download-models.sh` | Download GGUF models from HuggingFace |
| `run.sh` | Run llama-swap directly (no systemd) |
| `llama-swap-cli` | CLI helper for model management |
| `testchat/` | Interactive chat test script |
| `llama-swap.service.template` | systemd user service template |
| `MTP-NOTES.md` | Multi-Token Prediction benchmarks and notes |
| `templates/` | Custom Jinja chat templates (see below) |

## Custom Chat Templates

Some models use custom Jinja chat templates loaded via `--chat-template-file`
instead of the template embedded in their GGUF metadata.

| Template | Models | Description |
|----------|--------|-------------|
| `nanbeige-chat-template.jinja` | nanbeige4.2-3b (removido 31/dez/2026) | template do card (looped 3B; `tool_call_format` xml) — histórico |
| `nemochonk-nano-95b.jinja` | lane ternaria aposentada 24/dez (histórico) | template do card Mistral 5 Nano (reasoning_effort low/high/max; default high) |

Os demais `.jinja` em `templates/` são de modelos aposentados (histórico):
`qwen-fixed-chat-template.jinja`, `lfm2.5-chat-template.jinja`,
`laguna-chat-template.jinja`, `k2-horizon-chat-template.jinja`,
`minicpm-v-4.7-chat-template.jinja`, `granite-4.2-chat-template.jinja`,
`athenas-chatml.jinja`, `gpt2-chat-template.jinja`, `sharp_chat_template.jinja`,
`afm-4.5b-tool_use.jinja`.

### Qwen Fixed Chat Template (histórico)

O `qwen-fixed-chat-template.jinja` foi usado pelos Qwen 3.5/3.6 da frota de
mai–nov/2026 (hoje aposentados). Segue no repo como referência.

The file is sourced from
[froggeric/Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(v21.3, Apache-2.0 license).

**Attribution:**
- Original models: Alibaba Cloud (Qwen team)
- Template fixes: [froggeric](https://huggingface.co/froggeric)

**Key fixes over the stock Qwen template:**
- Cured "Empty Think" poisoning that causes agentic loop stalls
- Two-tier error escalation for consecutive tool call failures
- Enforced chronological history for improved KV cache hit rate
- Flattened Jinja AST for better llama.cpp throughput
- 100% minijinja-safe
- Dynamic payload truncation for long tool responses
- Anthropic `message.thinking` payload support
- Auto-injected closing tags before tool boundaries

**Applied to:** Qwen 3.5 and 3.6 models only (4B, 4B-abliterated, 9B, 35B-A3B).
Ornith models are excluded — they have a modified template from post-training.

**Original templates backup:** `templates/_backup-qwen-original/` contains the
stock `tokenizer.chat_template` extracted from each GGUF before the override
was applied. To revert, remove the `--chat-template-file` line from the model
fragment and rebuild the config.