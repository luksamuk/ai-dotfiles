# dsh (DeepSeek Harness) — config da casa

Harness de agentes da DeepSeek (Cordis), instalado com **node isolado** e
configurado 100% manual (sem web UI). Espelho dos arquivos vivos de `~/.dsh`.

## Topologia (contrato de instalação — não desvirtue)

- **Node isolado**: `~/.local/opt/node-dsh` (v24.22.1, cache própria
  `node-dsh/npm-cache`, corepack/pnpm dentro). O outro node da máquina é o do
  Hermes (`~/.hermes/node`) — NUNCA instalar/rodar dsh com ele.
- **PATH**: symlink `~/.local/bin/dsh` + wrapper `~/.local/bin/pnpm` (injeta o
  PATH do node isolado antes de executar; sem ele o `/update` morre em
  `spawn pnpm ENOENT`).
- **DSH_HOME** = `~/.dsh`: profiles (patches por profile), sessions, storages,
  `.env`, `.credentials.yaml` (os dois ÚLTIMOS NÃO SÃO BACKUPADOS — segredo).
- **Profiles**: `tui` (terminal), `headless` (one-shot `--json`) e `web`
  (web UI; 3080, bind em IP tailnet; token de pairing a cada boot). Os TRÊS
  usam o mesmo catálogo de modelos (llama-swap 12434 + ollama cloud 11434).
- **Versões (24/dez/2026)**: dsh `0.3.0-rc.1`; `@deepseek-ai/dsh-mcp-client`
  `0.2.2-rc.5`; `@deepseek-harness-tui/dsh-tui` `0.21.2`;
  `dsh-web-search-searxng` `0.5.1`. Os pins vivem em `profiles/<p>/package.json`
  (manifest de restore).
- Skill de referência: `llama-swap-fleet` + `deepseek-harness` (Hermes).

## O que tem aqui

- `profiles/{tui,headless,web}/cordis.patch.yml` — catálogo do provider
  `llama-swap` (8 ids: lfm3-1.7b, lfm3-audio-2b, minicpm-ocr-1.0,
  minicpm5-15b-a2.5b, qwen4-35b-a3b, minicpm5-1b, minicpm5-2b,
  mistral-5-nano-95b-a7b) + `ollama-cloud` (23 `:cloud`), rota default,
  `reasoningEfforts` por modelo, web search searxng, subagentes desligados
  (`tool-subagent*`), deepseek desativado.
  - Regra da casa: thinking é default da frota; **um id por modelo** (não
    existe mais variante de thinking).
  - Defaults: `tui`/`headless` = `minicpm5-15b-a2.5b`; `web` =
    `qwen4-35b-a3b` com `reasoningEffort: xhigh`.
  - Catálogo é ESTÁTICO por design (não há auto-sync); ao entrar/sair modelo da
    frota, editar os 3 profiles + espelho (skill llama-swap-fleet →
    `references/harness-sync.md`).
- `profiles/<p>/package.json` — pins das dependências.
- `env.example` — estrutura do `~/.dsh/.env` (dummies + token do MCP searxng).
- `plugins/dsh-attachment-local-jpeg` — patch local do `attachment-local`
  (força JPEG; o mmproj do ik não decodifica WebP). Reaplicar após update do
  runtime (é patch in-place no `node_modules` do dsh).

## Restore

```bash
# 1. node isolado + dsh (pin por política de 7 dias)
mkdir -p ~/.local/opt/node-dsh && tar -xJf node-v24.22.1-linux-x64.tar.xz -C ~/.local/opt
export PATH="$HOME/.local/opt/node-dsh/bin:$PATH" npm_config_cache=$HOME/.local/opt/node-dsh/npm-cache
npm i -g @deepseek-ai/dsh@0.3.0-rc.1
corepack enable --install-directory ~/.local/opt/node-dsh/bin   # pnpm

# 2. profiles + plugins (pins do package.json)
dsh plugin --profile tui add @deepseek-harness-tui/dsh-tui@0.21.2
dsh plugin --profile tui add @deepseek-ai/dsh-mcp-client@0.2.2-rc.5
dsh plugin --profile headless add @deepseek-ai/dsh-mcp-client@0.2.2-rc.5
dsh plugin --profile web add @deepseek-ai/dsh-mcp-client@0.2.2-rc.5
dsh plugin --profile tui add dsh-web-search-searxng@0.5.1
dsh plugin --profile headless add dsh-web-search-searxng@0.5.1
dsh plugin --profile web add dsh-web-search-searxng@0.5.1
cp profiles/tui/cordis.patch.yml ~/.dsh/profiles/tui/
cp profiles/headless/cordis.patch.yml ~/.dsh/profiles/headless/
cp profiles/web/cordis.patch.yml ~/.dsh/profiles/web/

# 3. env
cp env.example ~/.dsh/.env && $EDITOR ~/.dsh/.env   # preencher SEARXNG_MCP_TOKEN

# 4. symlinks
ln -sf ~/.local/opt/node-dsh/bin/dsh ~/.local/bin/dsh
# wrapper pnpm: export PATH="$HOME/.local/opt/node-dsh/bin:$PATH"; exec .../bin/pnpm "$@"

# 5. valida
dsh --profile headless --dump-config   # YAML da composição; exit 0 e stderr limpo
dsh --profile headless --json "diga: VIVO"
```

## O que NÃO mora aqui (por quê)

- `~/.dsh/.env` real — token do MCP (segredo).
- `~/.dsh/.credentials.yaml` — credenciais (cofre).
- `~/.dsh/sessions/` + `storages/` — conteúdo de conversa (privado).
- `~/.dsh-tui/onboarding.json` — flag de first-run (regenerável).
