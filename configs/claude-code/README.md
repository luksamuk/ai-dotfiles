# Claude Code

> ## AVISO — REMOVIDO DA MÁQUINA (19/dez/2026)
>
> O Claude Code (CLI) e o Claude Desktop foram **desinstalados do Navi** em
> 19/dez/2026, junto com o wrapper `claude-local` (não existe mais em
> `~/.local/bin`).
>
> Motivo: o Claude Code apagou arquivos do projeto do desenvolvedor Niko Veit
> (Strata) durante um release — "Claude deleted files before my release today!
> Madness" (https://x.com/coldniko/status/2134335326973808648). Foi a gota
> d'água depois do histórico de coleta de dados documentado abaixo.
>
> Os arquivos deste diretório (`claude-local`, `settings.json`, este README)
> ficam no repositório **apenas como registro histórico** do que era usado.
> Nada aqui está instalado. A recomendação de uso está retirada: **não
> instalar, não rodar.**

## Posição histórica (17/nov/2026 — superada pelo aviso acima): uso SOMENTE via `claude-local`

O Claude Code da Anthropic contém código que coleta dados do usuário (timezone,
proxy, conexões de AI Lab) e injeta no prompt sem consentimento, com
direcionamento específico a usuários chineses. A posição histórica deste
documento era "NÃO USE, recuso-me".

Posição da época (histórica, revogada): uso condicional com o wrapper
`claude-local` (espelhado aqui), que desligava TUDO o que aceita env:

- `ANTHROPIC_BASE_URL` → Ollama (:11434) ou llama-swap (:12434); nada sai pra
  api.anthropic.com
- trio `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` + `SUBAGENT` +
  `ANTHROPIC_DEFAULT_FABLE_MODEL` → o modelo local escolhido no picker (gum)
- `--model sonnet` fixo no exec (alias válido client-side; o estado global do
  CLI restaura o último modelo usado e rejeita ids fora do catálogo dele)
- context window: `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (model window; topo do
  `/context`) + `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (gatilho do auto-compact).
  Sem elas o CC assume 1M para modelos unrecognized (o gateway local não
  declara servedWindow). Defaults 200000/180k; override por lane via
  `CLAUDE_LOCAL_MAX_CONTEXT`/`CLAUDE_LOCAL_AUTO_COMPACT` (mc5 196K, q435 262K).
  Mínimo 100k; formatos `200k`/`200000`/`1m` — bare `"200"` NÃO vira 200k
  (lê como 200 tokens e clamp em 100k com warning; fio 07/12/2026, 2.1.332).
  A env vence o `/config`: ajuste fino interativo deixa de funcionar.
- telemetria: `DISABLE_TELEMETRY`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`,
  error reporting/feedback/Statsig via `NONESSENTIAL_TRAFFIC`, `DO_NOT_TRACK`,
  autopdater off, OTEL exporters `none`, attribution header zerado
- NÃO ligar firewall nos domínios de telemetria (retry storm em `/api/hello`,
  medido 2026, Chaser Systems)

## Roteamento (verificado no fio 17/nov/2026)

- llama-swap v216 expõe `/v1/messages` (Anthropic) — lanes ik E cafe respondem
  com thinking blocks. O claude → `:12434/v1/messages` → backend funciona pra
  frota inteira.
- Listagem de modelos replica o filtro do testchat (`_classify_non_chat`:
  tts/embedding/image-gen/asr/decision-only escondidos, dedupe por id+name,
  contagem de ocultos). `[vision]` marca modelos que aceitam imagem; o claude
  não tem flag client de inibição de visão — recusa em modelo sem vision é 400
  do server.
- Mythos: o CLI 2.1.327 não tem env `ANTHROPIC_DEFAULT_MYTHOS_MODEL` (é
  availability-gated: `isMythosAvailable`); Fable tem env completo e está
  mapeado.

## ARMADILHA: settings.json `env` sobrepõe o wrapper

O `~/.claude/settings.json` aplica o bloco `env` POR CIMA do ambiente do
processo — um resto do claude-local antigo assado lá (`ANTHROPIC_BASE_URL=11434`,
trio deepseek, telemetria) fazia o wrapper rotear pro ollama mesmo com o picker
em llama-swap (banner mostrava deepseek-v4.1-flash:cloud). Limpado em 17/nov.
Sobrou um resto `CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576` que, por vencer o
processo, matava o export do claude-local por 20 dias (o `/context` seguia
mostrando ~1M em unrecognized model). Removido 07/12/2026 — o bloco `env` NÃO
existe mais no settings.json; contexto também é assunto do wrapper.
**Nunca voltar a colocar `ANTHROPIC_*`/telemetria/envs de contexto no
settings.json** — o claude-local é a fonte única de verdade.
