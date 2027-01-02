# Configs do Strata (lane qwen4-35b-a3b)

O json vivo fica em ~/git/strata/terminal/strata-qwen4-35b-a3b-gsq-rco-q3kxxs.json (o fragment aponta pra la;
o nome do arquivo e historico: a lane comecou no Q3_K_XXS da era poly). Aqui fica a copia versionada de cada
estado que rodou em producao, pra rollback sem depender do checkout do Strata.

- strata-qwen4-35b-a3b-gsq-rco-iq3xxs.json — estado de producao 17/dez (aprovado pelo dono): IQ3_XXS, pack
  strata-pack-iq3xxs, ctx 204800, kv int8 + kv-resident 8192, reserva 1920, visao CPU (strata-vision), spec 2.
Rollback = copiar de volta pro caminho vivo e reiniciar a lane.
- strata-qwen4-35b-a3b-apex-icompact-unc.json — producao noite 17/dez: APEX I-Compact unc (mudler), pack/trunk
  em ~/.llama-models/Qwen4-35B-A3B/Uncensored-APEX-I-Compact/, --ple-gguf = tabela BF16 do repo ISTA (a IQ4_NL
  embutida e ignorada), ram-keep 6, reserva 1920. Trunk/pack sao DERIVADOS do original de 29 GB (qwen4_split_gguf
  -> iq_pack --compat-bf16); o original fica no HD externo (sha 5c6f77af..., indice corrigido 17/dez).
- strata-qwen4-35b-a3b-apex-icompact-unc-v2.json — 24/dez/2026: pack v2 do refresh I-Compact (mudler, imatrix APEX v2, sha dec6fe59).
  Pack/trunk em ~/.llama-models/Qwen4-35B-A3B/Uncensored-APEX-I-Compact-v2/ (trunk40 + strata-pack; original de 29,16 GB baixado la).
  Rollback = copiar o json v1 (strata-qwen4-35b-a3b-apex-icompact-unc.json) pro caminho vivo E reconstruir os packs v1
  (originais no HD: v2 dec6fe59; v1 5c6f77af) — os packs derivados v1 saíram do SSD em 24/dez.
- strata-mistral-5-nano-95b-a7b.json — 24/dez/2026: lane mistral-5-nano-95b-a7b (NemoChonk/Mistral 5 Nano GSQ-RCO IQ2_XXS no engine Strata ncx; herda id/aliases da lane ternaria, aposentada em _retired/).
  Pesos em ~/.llama-models/nemochonk-ud-q4swap/ (GGUF UD-Q4swap 25,03 GiB + Vision.strata + tokdir; ver docs/RECIPE-gordao-ud-q4swap.md).
  Binario ncx do checkout ~/git/strata (build-nemochonk, v0.2.42). --ctx 204800, --kv q4_0, --cpu-experts 20,
  --vram-reserve-mib 256 em args; user_args = --vram-gib 4.9 --ram-gib 18 (24/dez noite: baixado de 5.1 -> 4.9 p/ aliviar VRAM; plano 4.53 de 4.90, pool 375, nvidia 84.2% no boot); env NCX_PAGEABLE_RAM_GIB=0 (24/dez noite, pos-teste: com 1,8 o residente ia a 91,5% de RAM; sem, 78-83%; custo ~22% no decode frio).
  Copia viva: ~/git/strata/terminal/strata-mistral-5-nano-95b-a7b.json (o fragment aponta pra la).

- strata-inkling-2-mini-unc.json — 02/jan/2027 (reativacao, Strata v0.2.49): lane inkling-2-mini (VAL-APEX-I-MiniPlus V2.1
  abliterated no strata-inkling 0.1.101, build-q4/src/inkling2). Pesos ~/.llama-models/inkling-2-mini-apex-unc/ (restaurados
  do HD 02/jan, GGUF sha daa17967...). args: --max-context 131072, --kv auto (fp8), --vram-reserve-mib 2500, --chunk 416,
  --ram-experts-gb 12, --parallel 1, --vision (Vision-v2). env: STRATA_INK_PIN_GB=12.
  ATENCAO (v0.2.49): com --ram-experts-gb 6 o cap virou DURO e o excesso (1052 de 3072 experts) ia pro novo tier de
  streaming SSD (#7169 "GGUF GPU+RAM+SSD streaming active") -> 9 t/s. Com 12 + STRATA_INK_PIN_GB=12 a arena fica
  11,72 GB pinada (2881 host + 191 GPU, tier pool 0.65 GiB) -> 19 t/s decode no smoke 02/jan. Nao baixar o ram-experts-gb
  pra <=10 sem conferir o log. Copia viva: ~/git/strata/terminal/strata-inkling-2-mini-unc.json (gitignored no repo do Strata;
  o fragment aponta pra la).

- tundra-qwen4-35b-a3b-apex-i-compact.json — 02/jan/2027: lane qwen4-35b-a3b MIGRADA pro Tundra 0.3.2 (fork Ampere-first do
  Strata; build ampere-first em ~/git/Tundra, CUDA 13.5 sm_86). Mesmo pack APEX v2 + trunk40; --ple-gguf ngram IQ4_NL
  (models/qwen4/ngram, 10,7GB, --ple-io direct); --kv int8 + --kv-resident 20480; --expert-cache auto (520 slots);
  --prefill-head-alias --short-read 0; DFlash-2 draft (spec 6, conf 0.35, tap block-input). Fonte viva:
  ~/git/Tundra/qwen4-apex.json (o fragment aponta pra la). Bench 02/jan (64 tok, N=3): decode 67/60/55 t/s
  (short/2,8K/10,9K) e prefill 1.044/1.180 vs Strata 40/40/43 e 1.037/1.193.
  Apoio do Tundra (ngram IQ4_NL, mmproj-F16, dflash pack, cvec, expert-profile-40x256, dir-NHT):
  ~/.llama-models/Qwen4-35B-A3B/tundra/ (movidos do ~/git/Tundra/models em 02/jan — peso de LLM mora em .llama-models).
