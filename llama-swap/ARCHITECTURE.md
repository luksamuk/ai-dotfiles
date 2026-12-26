# llama-swap Config Architecture

This directory uses a **fragmented config system** — instead of one monolithic `config.yaml`, the configuration is split into modular files that are assembled by `build-config.py`.

## Why Fragments?

The original `config.yaml` grew to 1100+ lines with 16 model definitions, 9 of which are disabled (`unlisted: true`) with comment-heavy tombstones. This made it hard to:
- Find and edit a specific model's parameters
- Track which models are active vs disabled
- Maintain per-model documentation without scroll fatigue
- Avoid merge conflicts when editing multiple models

## Structure

```
llama-swap/
├── config-base.yaml          # Header + macros (everything before models)
├── config-footer.yaml        # Hooks + matrix (everything after models)
├── config.yaml               # ⚡ GENERATED — do not edit directly!
├── build-config.py           # Assembler script
├── models/
│   ├── qwen4-35b-a3b.yaml    # Active models (14 listados)
│   ├── minicpm5-15b-a2.5b.yaml
│   ├── minicpm5-1b.yaml
│   ├── minicpm5-2b.yaml
│   ├── mistral-5-nano-95b-a7b.yaml   # Strata ncx GSQ-RCO (24/dez; substitui a ternaria; visao 26/dez)
│   ├── mistral-5-nano-95b-a7b-abliterated.yaml   # abliterated jikadafu (preparado 26/dez)
│   ├── lfm3-1.7b.yaml
│   ├── lfm3-audio-2b.yaml
│   ├── minicpm-ocr-1.0.yaml
│   ├── minicpm-ocr-jev.yaml
│   ├── d1-2b.yaml
│   ├── julia-2.yaml
│   ├── embeddinggemma-2.yaml
│   ├── parakeet-tdt-0.6b-v3.yaml
│   ├── pingo-ptbr-edge.yaml
│   ├── _disabled/             # Fora da frota (unlisted/sem uso) — cada um com unlisted: true
│   │   ├── bonsai-2.5-27b.yaml
│   │   └── ...
│   ├── _retired/              # Aposentados com honras (epitáfio + restore)
│   │   ├── spark-x2.6-4b.yaml
│   │   └── ...
│   └── _removed/              # Dead code (reference only, not built)
│       └── ...
├── download-models.sh
├── llama-swap-cli
├── run.sh
├── llama-swap.service.template
├── MTP-NOTES.md
├── MODEL_CATALOG.md
├── README.md
└── ARCHITECTURE.md            # ← You are here
```

## Workflow

### Editing a Model

1. Edit the model's fragment file in `models/` or `models/_disabled/`
2. Run `python3 build-config.py` to regenerate `config.yaml`
3. The script auto-syncs to `~/.config/llama-swap/config.yaml`
4. llama-swap auto-reloads on file change (watch-config, verified v255) — no restart needed.
   If reload fails (WARN in `journalctl --user -u llama-swap`), fix the referenced file and
   `# watch-config auto-reloads after build-config.py (NEVER send SIGHUP)` to recover. Restart only for daemon-level issues.

### Activating a Disabled Model

1. Move `models/_disabled/<model>.yaml` → `models/<model>.yaml`
2. Remove `unlisted: true` from the fragment (it's only needed in `_disabled/`)
3. Add the model ID to the `ORIGINAL_ORDER` list in `build-config.py`
4. Run `python3 build-config.py`

### Disabling an Active Model

1. Move `models/<model>.yaml` → `models/_disabled/<model>.yaml`
2. Add `unlisted: true` after the `description:` field in the fragment
3. Remove the model ID from the `ORIGINAL_ORDER` list in `build-config.py`
4. Run `python3 build-config.py`

### Adding a New Model

1. Create `models/<model-id>.yaml` with the model definition (see existing fragments for format)
2. Add the model ID to `ORIGINAL_ORDER` in `build-config.py` (in the desired position)
3. Add matrix vars/sets/evict_costs in `config-footer.yaml`
4. Run `python3 build-config.py`

### Permanently Removing a Model

1. Delete `models/_disabled/<model>.yaml`
2. Remove the model ID from `ORIGINAL_ORDER` in `build-config.py`
3. Remove matrix vars/sets/evict_costs in `config-footer.yaml`
4. Run `python3 build-config.py`

If you want to keep the config for future reference, move it to `models/_removed/` instead of deleting.

## Build Script Reference

```
python3 build-config.py              # Build, validate, and write config.yaml
python3 build-config.py --check      # Validate only (don't write)
python3 build-config.py --diff       # Show diff against current config.yaml
python3 build-config.py --list       # List all model fragments with status
```

Validation checks:
- Each fragment must parse as valid YAML with exactly 1 model key
- The assembled config must have `models` and `macros` sections
- Each model must have `cmd` and `name` fields
- Matrix `vars` must reference existing model IDs

## Fragment Format

Each model fragment is a YAML file containing a single model definition with its comments. Example:

```yaml
  # -------------------------------------------
  # MINICPM5-1B - dense 1B on-device (Q8_0)
  # -------------------------------------------
  "minicpm5-1b":
    name: "MiniCPM5 1B"
    description: "Dense 1B Transformer built for on-device deployment..."
    cmd: |
      ${llama_server} --port ${PORT}
      --model ${models_dir}/minicpm5-1b/MiniCPM5-1B-Q8_0.gguf
      ...
```

Note: The 2-space indent is required — model keys and properties are at the same indent level as they appear in the final `config.yaml` under the `models:` key.

## Matrix Design Principles

### Embedding/Reranker Coexistence (CRITICAL)

Embedding and reranker models (`nomic`, `lfmemb`, `lfmcol`) are CPU-only (~0.5GB total, zero VRAM). They **must** coexist with any LLM in the swap matrix.

**Why**: The solver uses set membership to determine coexistence. If an embedding var is missing from an LLM's set, the solver sees them as mutually exclusive. This causes **ping-pong eviction** — the embedding evicts the LLM (high cost), then the LLM evicts the embedding (low cost), repeating forever.

**Rule**: Every LLM set (`small_only`, `small_vision`, `medium`, `heavy`, `vision_only`, etc.) must AND-in the embedding/reranker vars:

```yaml
# CORRECT
heavy: "(qw36 | orn35 | a1 | aw | glm) & (nomic | lfmemb)"

# WRONG — lfmemb missing = ping-pong eviction
heavy: "(qw36 | orn35 | a1 | aw | glm) & nomic"
```

When adding a new embedding/reranker model, add it to the `&` clause of **every** LLM set. When adding a new LLM set, include all existing embedding/reranker vars in the `&` clause.

See `references/new-model-workflow.md` §6 for the full workflow rule.

## Key Files

| File | Purpose |
|------|---------|
| `config-base.yaml` | Header comments + macros (no models, no hooks, no matrix) |
| `config-footer.yaml` | Hooks + matrix section (vars, sets, evict_costs) |
| `config.yaml` | ⚡ Generated output — DO NOT EDIT |
| `build-config.py` | Assembler: base + models + footer → config.yaml |
| `models/*.yaml` | Active model definitions |
| `models/_disabled/*.yaml` | Disabled models (unlisted: true) |
| `models/_removed/*.yaml` | Dead code for reference (not built) |

## Original Order Preservation

Models are assembled in a specific order defined by `ORIGINAL_ORDER` in `build-config.py`. This matches the original monolithic config to minimize diffs. New models not in this list are appended alphabetically at the end.