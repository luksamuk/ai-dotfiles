# RECEITA — Gordão "UD-Q4swap" (quant custom da casa, 26/dez/2026)

Quant **derivado** do NemoChonk / Mistral 5 Nano 95B-A7B para o engine Strata **ncx**.
Base: abliteration do onemunanoyo em cima dos UD quants da Unsloth (UD-IQ2_XXS-F32-Edit).
Motivo: o leitor GGUF do ncx (`ncx_pack.cpp: gguf_type_to_ncx_code`) só aceita
F32(0), Q8_0(8), Q4_K(12), IQ1_S(19), IQ1_M(29), IQ2_XXS(16), IQ2_XS(17), IQ2_S(22),
IQ3_XXS(18), IQ3_S(21), IQ4_XS(23), BF16(30) — o UD tem Q5_K/Q6_K nos densos.

## Arquivo produzido
`NemoChonk-Nano-95B-A7B-Preview-Abliterated-UD-IQ2_XXS-F32-Edit-ncx-q4.gguf`
`~/.llama-models/nemochonk-ud-q4swap/` — 26.879.644.096 B (25,03 GiB)
dtypes: {F32:632, Q8_0:181, Q4_K:177, IQ2_XXS:25, IQ2_XS:9, IQ1_S:13, IQ2_S:9, IQ4_XS:2}
= Q5_K (138) → Q4_K ; Q6_K (54) → Q8_0 ; todo o resto copiado (34 tensores F32-edit preservados, experts IQ intactos)

## Insumos
- fonte: `onemunanoyo/NemoChonk-Nano-95B-A7B-Preview-UD-Abliterated-GGUF` :: `NemoChonk-Nano-95B-A7B-Preview-Abliterated-UD-IQ2_XXS-F32-Edit.gguf`
  27.132.899.872 B, sha256 5727040298a7a5c1b6354ac8cf233733df1f870afa8fa94762cd332fe28c2b59
- `~/git/llama.cpp` build 4886 (commit 681ace6c6, 19/dez/2026) + **patch local** em `src/llama-quant.cpp`:
  `metadata[i].requires_imatrix = (metadata[i].target_type != tensor->type) && tensor_requires_imatrix(...)`
  (sem o patch o llama-quantize aborta em "requires an importance matrix" para tensor cujo tipo-alvo é IQ mesmo quando é só cópia)
- rebuild só do quantizador: `cmake --build build --target llama-quantize -j 6` (unit própria / MemoryMax se for pelo worker)

## tensor-type-file (obrigatório: padrões ANCORADOS)
A lista usada está versionada em `docs/RECIPE-gordao-ud-q4swap.types.txt` (1048 linhas `^nome$=tipo`).
Gerado do header do GGUF fonte (1048 tensores): uma linha `^<nome com escape de regex>$=<GGML_TYPE>`.
Regra: Q5_K→Q4_K, Q6_K→Q8_0, resto→tipo atual.
**Pitfall**: padrão sem âncora `output.weight` casa também `blk.N.attn_output.weight` e rebaixou os 17 F32 attn_output a Q8_0 numa 1ª rodada (silencioso).

## Comando
```
llama-quantize --allow-requantize --tensor-type-file /tmp/udabl_tensor_types_q4.txt \
  <F32-Edit>.gguf <...>-ncx-q4.gguf Q8_0 8
```
(o ftype do argumento é irrelevante: todos os tensores estão travados no arquivo; 8 threads → ~135 s)

## Verificações
- dtypes ⊆ whitelist (ver acima)
- `strata-nemochonk-ncx --info <arquivo>`: 40 blocos, 28 MoE × 512 experts = 21,70 GiB; 992 tensors
- ao vivo: trunk 2,68 GiB; pool 0,57 GiB (334 slots); GPU 4,93/5,68 GiB (delta 411); load 17,3 s; decode 12,8 t/s @contexto curto; RAM pin 17,0 GiB

## Lane (strata-configs/strata-mistral-5-nano-95b-a7b.json)
exe `build-nemochonk/strata-nemochonk-ncx`; args `--model <ncx-q4.gguf> --ctx 204800 --kv q4_0 --cpu-experts 20 --vram-reserve-mib 256`;
user_args `--vram-gib 4.9 --ram-gib 17`; env `NCX_PAGEABLE_RAM_GIB=0`;
`nemochonk_vision .../nemochonk-ud-q4swap/NemoChonk-Nano-95B-A7B-Vision.strata` (cpu); tokenizer `nemochonk-ud-q4swap/tokdir`.

## Histórico das tentativas
1. Q5_K→Q8_0 — 26,18 GiB, **trunk 3,73 GiB**: não cabia (plano 4,89 em orçamento 4,9; subiu pra vram 5,5 → 93% VRAM e pool 0,24) — descartado.
2. Q5_K→Q4_K (vigente) — trunk 2,68 → cabe com `--vram-gib 4.9` (83% VRAM).

## Notas
- fonte F32-Edit e a variante Q8_0 apagadas do SSD 26/dez (re-baixar pela sha se preciso).
- GSQ-RCO (abliterated onemunanoyo, ISTA skeleton) reprovado no snake 26/dez -> GGUF + extras apagados (HD e SSD); 26/dez noite os dirs foram fundidos em nemochonk-ud-q4swap/ (GGUF + Vision.strata + tekken + tokdir).
- Vision: o wrapper so reconhece GGUF ncx por nome com "gsq-rco" (nemochonk_family.is_gsqrco_path) -> patch local 26/dez: tambem aceita "-ncx-" no nome.
- Patch local em ~/git/strata/terminal/strata_control/nemochonk_family.py (is_gsqrco_path) e ~/git/llama.cpp/src/llama-quant.cpp.
