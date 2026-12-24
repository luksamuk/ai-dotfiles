# Cline CLI Config

Backup of Cline CLI configuration files.

## Files

- `providers.json` → `~/.cline/data/settings/providers.json`
  - API key replaced with `PLACEHOLDER_USE_LOCAL_KEY` (no PII)
  - `model` ainda é um id antigo da frota; ao restaurar, aponte pro id vivo no `/v1/models` (ex.: `qwen4-35b-a3b`):
    `cline auth -p openai-compatible -k <your-key> -m qwen4-35b-a3b`
- `cline_mcp_settings.json` → `~/.cline/data/settings/cline_mcp_settings.json`
  - MCP servers: searxng, duckduckgo e linear (no PII)

## Restore

```bash
mkdir -p ~/.cline/data/settings/
cp providers.json ~/.cline/data/settings/providers.json
cp cline_mcp_settings.json ~/.cline/data/settings/cline_mcp_settings.json
# Then set your API key:
cline auth -p openai-compatible -k <your-key>
```