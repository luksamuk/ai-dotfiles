"""Model registry — all supported models and their configurations."""
from __future__ import annotations

# ── Model registry ─────────────────────────────────────────────────────────
# Each entry defines:
#   backend_type: which backend module handles generation
#   bits: quantization description
#   dir: model directory under MODELS_DIR
#   description: human-readable description
#   enhance_model: default LLM for prompt enhancement
#   enhance_type: "qwen21" | "vision" | "agate" | "moss" (natural language;
#                 "ideogram" é legado JSON, sem entry viva hoje)
#   default_size: (width, height) tuple, optional
#   hf_files: list of {repo, files, subdir?, rename?, hf_path?} for auto-download
#   components: list of {name, path, size_gb} for diffuse list display
#   category: "image" or "video"

MODELS: dict[str, dict] = {
    # ── Image generation ────────────────────────────────────────────────────
    # Bonsai Image 4B Ternary (gemlite + HQQ kernels, subprocess venv)
    "ternary-gemlite": {
        "backend_id": "bonsai-ternary-gemlite",
        "dir": "bonsai-image-4B-ternary-gemlite",
        "backend_type": "bonsai",
        "category": "image",
        "bits": "1.58-bit",
        "description": "Bonsai Image 4B Ternary — 1.58-bit gemlite, 95% of FP16 quality, fast T2I",
        "default_size": (512, 512),
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "vision",
        "components": [
            {"name": "Bonsai 4B Ternary transformer (gemlite int2)", "path": "bonsai-image-4B-ternary-gemlite/transformer-gemlite-int2", "size_gb": 1.5},
            {"name": "Qwen3 text encoder (HQQ 4-bit)", "path": "bonsai-image-4B-ternary-gemlite/text_encoder-hqq-4bit", "size_gb": 2.8},
            {"name": "FLUX.2 VAE (AutoencoderKLFlux2)", "path": "bonsai-image-4B-ternary-gemlite/vae", "size_gb": 0.17},
        ],
    },
    "qwen-image-2.1": {
        "backend_id": "qwen-image-2.1-wan2gp",
        "dir": "qwen-image-2.1-UC-wan2gp",
        "backend_type": "qwen21_wan2gp",
        "lora_root": "qwen21",
        "category": "image",
        "bits": "INT8 ConvRot (abenzerps UC repack)",
        "description": "Qwen-Image 2.1 7B UNCENSORED — edit/outpaint/RGBA/4K nativos do Wan2GP, TE Qwen3-VL-8B abliterated convrot. --turbo = LoRA distill sobre o base (passada 2)",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "qwen21",
        "default_size": (1024, 1024),
        "components": [
            {"name": "qwen-image-2.1-UC-int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/qwen-image-2.1-UC-int8_convrot.safetensors", "size_gb": 7.26},
            {"name": "qwen3vl_8b_int8_convrot.safetensors (TE, abliterated)", "path": "Wan2GP/ckpts/qwen3vl_8b_int8_convrot.safetensors", "size_gb": 9.35},
            {"name": "qwen_image_2.1_vae_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/qwen_image_21/qwen_image_2.1_vae_bf16.safetensors", "size_gb": 0.68},
        ],
    },
    # Qwen-Image 2.1 Viggle Turbo REMOVIDO 15/out (user: "nós removemos ele")
    # — entry do diffuse registry fora; fragment do swap em _disabled/.
    # Qwen-Image 2.1 TURBO OFICIAL (Alibaba distill, 09/10) — 8 steps, cfg=1.0.
    # MIGRADO 16/out ao Wan2GP (backend wan2gp_backend): o path sd.cpp (Turbo
    # Q4_K_M da abenzerps + custom sigmas sd-cli) foi aposentado junto — o
    # WanGP carrega o turbo int8_convrot com denoise em GPU (profile 5) e TE
    # Sakura GGUF local (remap blk.* nativo do handler). Réguas no
    # references/qwen-image-2.1.md.
    "qwen-image-2.1-turbo": {
        "backend_id": "qwen-image-2.1-turbo-wan2gp",
        "dir": "qwen21-turbo-wan2gp",  # weights live in WanGP ckpts/, not here
        "backend_type": "qwen21_turbo_wan2gp",
        "lora_root": "qwen21",
        "category": "image",
        "bits": "INT8 ConvRot (DDM repack) — official Alibaba turbo checkpoint",
        "description": "Qwen-Image 2.1 Turbo OFICIAL — 8 steps, cfg=1.0, TE Sakura uncensored, T2I + editing via Wan2GP",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "qwen21",
        "default_size": (1024, 1024),
        "components": [
            {"name": "qwen_image_21_turbo_7B_int8_convrot.safetensors (DiT, official turbo)", "path": "Wan2GP/ckpts/qwen_image_21_turbo_7B_int8_convrot.safetensors", "size_gb": 6.76},
            {"name": "Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit GGUF (TE, abliterated)", "path": "Wan2GP/ckpts/Qwen3-VL-8B-Instruct/Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf", "size_gb": 8.11},
            {"name": "qwen_image_21_vae.safetensors (VAE, F32 DDM repack)", "path": "Wan2GP/ckpts/qwen_image_21/qwen_image_21_vae.safetensors", "size_gb": 1.26},
        ],
    },
    # Ideogram 4.6 Dev (open-weights 9/dez, upstream Wan2GP 10/dez) — T2I +
    # edição multi-ref com snapback; 12 steps, guidance 0, preset V4_6_TURBO_12.
    # Pesos no espelho público do DDM (DeepBeepMeep/Ideogram4): transformer +
    # TE Qwen3-VL-8B em int8_convrot, VAE flux2 do espelho Flux2. Magic Prompt
    # (JSON captions) entra como enhancer na fase 2. Censura no TREINO
    # (safety.md oficial), zero camada de runtime no caminho WanGP.
    # Resolução default (T2I e --ref I-mode): 1024x1024 — a âncora oficial do
    # modelo em 3 fontes independentes (kwargs do pipeline ideogram4_main.py,
    # settings deepy edit/gen e docs/inference.md bucket Square). O modelo
    # nativo aceita qualquer mult de 16, lados >=256, total <=4096x4096, AR <=6:1;
    # bucket oficial landscape 3:2 = 1536x1024.
    "ideogram4-6": {
        "backend_id": "ideogram4-6-wan2gp",
        "dir": "ideogram4-6-wan2gp",  # weights live in WanGP ckpts/, not here
        "backend_type": "ideogram46_wan2gp",
        "lora_root": "ideogram4_6",
        "category": "image",
        "bits": "INT8 ConvRot (DDM repack — espelho público)",
        "description": "Ideogram 4.6 Dev 9.3B — edição multi-ref de primeira classe (snapback preserva pixels), T2I até 4K, 12 steps sem CFG, ~19 GB no WanGP ckpts",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "ideogram",
        "default_size": (1024, 1024),
        "components": [
            {"name": "Ideogram4_6_Transformer_int8_convrot.safetensors (DiT 9.3B)", "path": "Wan2GP/ckpts/Ideogram4_6_Transformer_int8_convrot.safetensors", "size_gb": 9.59},
            {"name": "Qwen3-VL-8B-Instruct_int8_convrot.safetensors (TE)", "path": "Wan2GP/ckpts/Qwen3-VL-8B-Instruct_int8_convrot.safetensors", "size_gb": 8.94},
            {"name": "flux2_vae.safetensors (VAE)", "path": "Wan2GP/ckpts/flux2_vae.safetensors", "size_gb": 0.35},
        ],
    },
    # Agate preview 001 (Logolabs) — 260M thinker-steered FCDM, pure PyTorch backend.
    # Fixed 256×256 output (architecture limit), 50 steps cfg 3.0. Fast: ~8s first run
    # (CUDA graph warmup), ~2-4s after. Niche: flat logos/icons, spatial composition drafts.
    # Pipeline code ships in the repo (agate/*.py, imported via sys.path from the model dir).
    "agate-preview-001": {
        "backend_id": "agate-preview-001",
        "dir": "agate-preview-001",
        "backend_type": "agate",
        "category": "image",
        "bits": "BF16 (native, no quant)",
        "description": "Agate 001 — 260M FCDM, fixed 256×256, GenEval 0.550, flat logos/icons + spatial drafts in seconds",
        "default_size": (256, 256),
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "agate",
        "hf_files": [
            {"repo": "Logolabs/agate-preview-001",
             "files": ["config.json", "generator.safetensors",
                        "text_encoder/model.safetensors", "text_encoder/tokenizer.json",
                        "text_encoder/tokenizer_config.json", "text_encoder/config.json",
                        "text_encoder/special_tokens_map.json",
                        "agate/__init__.py", "agate/pipeline.py", "agate/text_encoder.py",
                        "agate/fcdm_t2i.py", "agate/fcdm_thinker2.py", "agate/fcdm_planner.py"]},
            {"repo": "stabilityai/sd-vae-ft-mse",
             "files": ["config.json", "diffusion_pytorch_model.safetensors"],
             "subdir": "vae"},
        ],
        "components": [
            {"name": "generator.safetensors (FCDM-T2 thinker+UNet)", "path": "agate-preview-001/generator.safetensors", "size_gb": 0.76},
            {"name": "Ettin-68M text encoder (ModernBERT)", "path": "agate-preview-001/text_encoder/model.safetensors", "size_gb": 0.27},
            {"name": "SD-VAE-ft-MSE decoder", "path": "agate-preview-001/vae/diffusion_pytorch_model.safetensors", "size_gb": 0.33},
            {"name": "agate/ pipeline code (imported from model dir)", "path": "agate-preview-001/agate", "size_gb": 0.0},
        ],
    },
    # Tessera-small (TheJagStudio) — masked diffusion de tokens de paleta, 47.6M params.
    # Sprites 16x16 estilo emoji (4 variações/prompt), ONNX int8 quantized (cfahlgren1),
    # 100% CPU (onnxruntime), ~6s por lote no i7-13650HX. CC BY-NC 4.0 cobre o modelo
    # E as imagens geradas — uso pessoal/estudo; comercial = licença separada do autor.
    "tessera-small": {
        "backend_id": "tessera-small-onnx",
        "dir": "tessera-small",
        "backend_type": "tessera",
        "category": "image",
        "bits": "int8 (ONNX, CPU-only)",
        "description": "Tessera-small — 47.6M masked diffusion de tokens de paleta, sprites 16x16 (paleta 15+1, formato 4bpp SNES), CPU-only, CC BY-NC",
        "default_size": (16, 16),
        "hf_files": [
            {"repo": "cfahlgren1/tessera-small-onnx",
             "files": ["tessera_w8.onnx", "clip_text_w8.onnx", "tokenizer.json", "palette.json"]},
        ],
        "components": [
            {"name": "tessera_w8.onnx (denoiser 47.5M, int8)", "path": "tessera-small/tessera_w8.onnx", "size_gb": 0.051},
            {"name": "clip_text_w8.onnx (CLIP ViT-B/32 TE, int8)", "path": "tessera-small/clip_text_w8.onnx", "size_gb": 0.064},
            {"name": "tokenizer.json + palette.json (512 cores RGBA)", "path": "tessera-small/", "size_gb": 0.002},
        ],
    },
    # Agate preview 003 (Logolabs) — 261M thinker-steered FCDM multi-res (512 native).
    # QIB 32.6 (vs 001 28.2, SD1.5 29.1), GenEval 0.554. Prompt pipeline embutido
    # (normalize/spell). API superset do 001: pipe(prompt, seed, steps, cfg, resolution=...).
    "agate-preview-003": {
        "backend_id": "agate-preview-003",
        "dir": "agate-preview-003",
        "backend_type": "agate",
        "category": "image",
        "bits": "BF16 (native, no quant)",
        "description": "Agate 003 — 261M FCDM multi-res 512/256, QIB 32.6, flat logos/icons + spatial drafts",
        "default_size": (512, 512),
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "agate",
        "hf_files": [
            {"repo": "Logolabs/agate-preview-003",
             "files": ["config.json", "generator.safetensors",
                        "text_encoder/model.safetensors", "text_encoder/tokenizer.json",
                        "text_encoder/tokenizer_config.json", "text_encoder/config.json",
                        "text_encoder/special_tokens_map.json",
                        "agate/__init__.py", "agate/pipeline.py", "agate/text_encoder.py",
                        "agate/fcdm_t2i.py", "agate/fcdm_thinker2_mr.py", "agate/fcdm_planner.py",
                        "agate/marking.py", "agate/prompt_norm.py"]},
            {"repo": "stabilityai/sd-vae-ft-mse",
             "files": ["config.json", "diffusion_pytorch_model.safetensors"],
             "subdir": "vae"},
        ],
        "components": [
            {"name": "generator.safetensors (FCDM-T2-MR thinker+UNet)", "path": "agate-preview-003/generator.safetensors", "size_gb": 0.74},
            {"name": "Ettin-68M text encoder (ModernBERT)", "path": "agate-preview-003/text_encoder/model.safetensors", "size_gb": 0.26},
            {"name": "SD-VAE-ft-MSE decoder", "path": "agate-preview-003/vae/diffusion_pytorch_model.safetensors", "size_gb": 0.33},
            {"name": "agate/ pipeline code (imported from model dir)", "path": "agate-preview-003/agate", "size_gb": 0.0},
        ],
    },
    "flux-3": {
        "backend_id": "flux3-image-klein-wan2gp",
        "dir": "flux-3-image-klein",
        "backend_type": "flux3_wan2gp",
        "lora_root": "flux3_klein",
        "category": "image",
        "bits": "INT8 ConvRot (DDM repack)",
        "description": "FLUX 3 Klein — 5.6B destilado (16 steps cfg 1.0), best-in-class text-render, edição c/ até 10 refs, via Wan2GP; SFW",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "vision",
        "default_size": (1024, 1024),
        "components": [
            {"name": "flux3_image_klein_sd_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/flux3_image_klein_sd_int8_convrot.safetensors", "size_gb": 5.9},
            {"name": "qwen3vl_4b_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3-VL-4B-Instruct/qwen3vl_4b_int8_convrot.safetensors", "size_gb": 4.9},
            {"name": "flux2_vae.safetensors (VAE)", "path": "Wan2GP/ckpts/flux3/flux2-vae.safetensors", "size_gb": 0.35},
        ],
    },
    # MOSS-Image SFT (Wan2GP / DeepBeepMeep — 16/out). DiT 5B single-stream da
    # OpenMOSS (Apache 2.0): king do text-render aberto (96.3 LLTB) + layout
    # JSON nativo w/ bounding boxes. Treinado sob a doutrina "annotate rather
    # than filter" (TR oficial) — naturalmente uncensored; o guia oficial usa
    # "nsfw" como NEGATIVE tag default. 50 steps, CFG 3, shift 5, SLG layer 22
    # embutido no pipeline. T2I puro no Wan2GP upstream (sem ref-image/mask) —
    # edição estruturada anda pelo layout JSON. Pesos: repack DDM int8_convrot
    # (DiT 5.41G + TE Qwen3.5-9B int8 8.96G + VAE flux2 small decoder 61MB).
    "h3-image": {
        "backend_id": "h3-image-wan2gp",
        "lora_root": "minimax_h3",
        "dir": "h3-image",
        "backend_type": "h3img_wan2gp",
        "category": "image",
        "bits": "INT8 ConvRot pruned_rank8 (oficial; pDMD só com --turbo)",
        "description": "H3-Image oficial (MiniMaxAI) pruned 20B, pDMD 2-step — 16 MP nativo @2 steps, zero CFG, edição com até 16 refs, enhance com o system nativo do h3_image.py, via Wan2GP def casa (TE GGUF Q4_K_M fixado)",
        "default_size": (4096, 4096),
        "components": [
            {"name": "MiniMax-H3-Image-pruned_rank8_int8_convrot.safetensors (transformer oficial)", "path": "Wan2GP/ckpts/MiniMax-H3-Image-pruned_rank8_int8_convrot.safetensors", "size_gb": 21.1},
            {"name": "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf (text encoder, COMPARTILHADO)", "path": "Wan2GP/ckpts/Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", "size_gb": 13.58},
            {"name": "minimax_h3_pdmd_2nfe_bf16.safetensors (LoRA pDMD 2-step)", "path": "Wan2GP/loras/minimax_h3/minimax_h3_pdmd_2nfe_bf16.safetensors", "size_gb": 1.4},
            {"name": "minimax_h3_image_vae_fp16.safetensors (VAE image)", "path": "Wan2GP/ckpts/minimax_h3_image/minimax_h3_image_vae_fp16.safetensors", "size_gb": 1.2},
        ],
    },
    # Krea 2 — GonzaLomo v5.0 (GBRX, Civitai 2761943): full fine-tune da base
    # Krea 2 (DiT ~13B single-stream, 28 blocos) com repack int8_convrot "clean"
    # padrao WanGP + TE Qwen3-VL-4B (espelho Fibo2, compartilhado com fibo2/
    # flux3-klein) + VAE qwen_image (AutoencoderKLQwenImage, 16ch). WanGP def
    # nativo upstream (models/krea2) expoe raw/turbo/edit; a lane da casa usa a
    # receita RAW (52 steps, CFG 3.5). Fonte Civitai: baixada a mao (auto-
    # download do wgp nao funciona). O sd.cpp da casa tambem reconhece a arch
    # (VERSION_KREA2) mas por decreto F5 a rota canônica e WanGP.
    "krea2": {
        "backend_id": "krea2-wan2gp",
        "dir": "krea2-wan2gp",  # weights live in WanGP ckpts/, not here
        "backend_type": "krea2_wan2gp",
        "wangp_model_type": "krea2_gonzalomo_v5",
        "sample_steps": 6,
        "cfg_scale": 1.0,
        "lora_root": "krea2",
        "category": "image",
        "bits": "INT8 ConvRot (GBRX repack)",
        "description": "Krea 2 GonzaLomo v5.0 — T2I CFG 1.0 / 6 steps (regua empirica do dono; RAW 52/cfg 3.5 = fallback), TE Qwen3-VL-4B, VAE qwen, via Wan2GP def nativo",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "krea2",
        "default_size": (1024, 1024),
        "components": [
            {"name": "gonzalomo_krea2_v5_int8_convrot.safetensors (DiT GonzaLomo v5.0)", "path": "Wan2GP/ckpts/gonzalomo_krea2_v5_int8_convrot.safetensors", "size_gb": 13.18},
            {"name": "Qwen3-VL-4B-Instruct_int8_convrot.safetensors (TE, compartilhado com fibo2/flux3)", "path": "Wan2GP/ckpts/Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_int8_convrot.safetensors", "size_gb": 4.84},
            {"name": "qwen_vae.safetensors (VAE qwen_image, compartilhado)", "path": "Wan2GP/ckpts/qwen_vae.safetensors", "size_gb": 0.25},
        ],
    },
    # Krea 2 - Kreamagine v1.0 (RealRebelAI, HF realrebelai/Kreamagine_v1.0):
    # finetune de ESTILO do Krea-2-Turbo (dataset do Grok Imagine v0.9/v1.0;
    # LoRA Kreamagine_LoRA mergeada a 0.75). Mesma arch do Turbo
    # (krea2_turbo: 8 steps, cfg 0), DiT INT8 ConvRot formato ComfyUI native
    # (groupsize 256, per_row), 878 tensores (mesmo set do gonzalomo). TE
    # Qwen3-VL-4B + VAE qwen compartilhados com o krea2. Def WanGP:
    # defaults/krea2_kreamagine.json (model_type krea2_kreamagine).
    "kreamagine": {
        "backend_id": "kreamagine-wan2gp",
        "dir": "kreamagine-wan2gp",  # weights live in WanGP ckpts/, not here
        "backend_type": "krea2_wan2gp",
        "wangp_model_type": "krea2_kreamagine",
        "sample_steps": 8,
        "cfg_scale": 0.0,
        "lora_root": "krea2",
        "category": "image",
        "bits": "INT8 ConvRot (Comfy native, groupsize 256)",
        "description": "Kreamagine v1.0 (RealRebelAI) - finetune de estilo do Krea-2-Turbo (luz mais agressiva, mais micro-detalhe), T2I 8 steps cfg 0, TE Qwen3-VL-4B, VAE qwen, via WanGP def nativo",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "krea2",
        "default_size": (1024, 1024),
        "components": [
            {"name": "Kreamagine-INT8-ConvRot.safetensors (DiT Kreamagine v1.0)", "path": "Wan2GP/ckpts/Kreamagine-INT8-ConvRot.safetensors", "size_gb": 13.16},
            {"name": "Qwen3-VL-4B-Instruct_int8_convrot.safetensors (TE, compartilhado com fibo2/flux3)", "path": "Wan2GP/ckpts/Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_int8_convrot.safetensors", "size_gb": 4.84},
            {"name": "qwen_vae.safetensors (VAE qwen_image, compartilhado)", "path": "Wan2GP/ckpts/qwen_vae.safetensors", "size_gb": 0.25},
        ],
    },
    "moss-image": {
        "backend_id": "moss-image-wan2gp",
        "lora_root": "moss_image",
        "dir": "moss-image",
        "backend_type": "moss_wan2gp",
        "category": "image",
        "bits": "INT8 ConvRot (DDM repack)",
        "description": "MOSS-Image SFT — 5B OpenMOSS, text-render best-in-class, layout JSON, uncensored por doutrina de treino, via Wan2GP",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "moss_image_sft_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/moss_image_sft_int8_convrot.safetensors", "size_gb": 5.41},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "moss-image-base": {
        "backend_id": "moss-image-base-wan2gp",
        "dir": "moss-image-base",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (DDM repack)",
        "description": "MOSS-Image Base — 5B OpenMOSS pre-treino, mesma arch/TE/VAE do SFT (sem o pós-treino de dados curados), via Wan2GP",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "moss_image_base_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/moss_image_base_int8_convrot.safetensors", "size_gb": 5.41},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "moss-image-kromoss": {
        "backend_id": "moss-image-kromoss-wan2gp",
        "dir": "moss-image-kromoss",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (repack do lodestones no proprio repo do Kromoss)",
        "description": "Kromoss — full fine-tune do MOSS-Image Base @1024px (fix de blurriness, checkpoint 7000 EMA), mesma arch/TE/VAE/pipeline do SFT, via Wan2GP",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "kromoss_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/kromoss_int8_convrot.safetensors", "size_gb": 5.41},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "moss-imagine": {
        "backend_id": "moss-imagine-wan2gp",
        "dir": "moss-imagine",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (realrebelai, merge rank-32 sobre o SFT)",
        "description": "MOSS-Imagine — adaptacao do SFT com dataset gerado pelo Grok Imagine (look fotografico/cinematografico/editorial), mesma arch/TE/VAE/pipeline do SFT; tensores bf16 bit-identicos ao SFT da casa, qkv fundido (layout Comfy-Org), via Wan2GP",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "moss_imagine_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/moss_imagine_int8_convrot.safetensors", "size_gb": 5.41},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "moss-image-photoreal": {
        "backend_id": "moss-image-photoreal-wan2gp",
        "dir": "moss-image-photoreal",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (kimrf / Civitai 3021669 — merge sobre o SFT, layout Comfy-Org qkv fundido)",
        "description": "MOSS Photographic Realism — merge da comunidade (kimrf) sobre o MOSS-Image SFT com foco photo/lighting; BF16 norm/TE bit-identicos ao SFT da casa, delta de camada ~1.5-2.5% (régua SFT-Base). Mesma arch/TE/VAE/pipeline do SFT, via Wan2GP. Fonte Civitai: baixada à mão (auto-download do wgp não funciona).",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "moss_image_photoreal_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/moss_image_photoreal_int8_convrot.safetensors", "size_gb": 5.41},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "snofs-moss-sft": {
        "backend_id": "snofs-moss-sft-wan2gp",
        "dir": "snofs-moss-sft",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (Civitai 3057904, v1.1a SFT — full fine-tune do MOSS-Image, Ashen3)",
        "description": "SNOFS Moss 1.1a SFT — full fine-tune NSFW do MOSS-Image (Ashen3, Civitai 3057904): treinado no base e depois com uma porção low-rank de SFT; linguagem natural (SNOFS é treinado em NL); mesma arch/TE/VAE/pipeline do MOSS-Image; baixado à mão do Civitai (token), int8_convrot",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "snofs_moss_sft_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/snofs_moss_sft_int8_convrot.safetensors", "size_gb": 5.04},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "snofs-moss-base": {
        "backend_id": "snofs-moss-base-wan2gp",
        "dir": "snofs-moss-base",
        "backend_type": "moss_wan2gp",
        "lora_root": "moss_image",
        "category": "image",
        "bits": "INT8 ConvRot (Civitai 3057904, v1.1a Base — full fine-tune do MOSS-Image, Ashen3)",
        "description": "SNOFS Moss 1.1a Base — full fine-tune NSFW do MOSS-Image Base (Ashen3, Civitai 3057904); o autor recomenda usar com pelo menos uma LoRA parcial extraída do SFT; linguagem natural; mesma arch/TE/VAE/pipeline do MOSS-Image; baixado à mão do Civitai (token), int8_convrot",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "moss",
        "default_size": (1024, 1024),
        "components": [
            {"name": "snofs_moss_base_int8_convrot.safetensors (DiT)", "path": "Wan2GP/ckpts/snofs_moss_base_int8_convrot.safetensors", "size_gb": 5.04},
            {"name": "qwen3_5_9b_text_int8_convrot.safetensors (text encoder)", "path": "Wan2GP/ckpts/Qwen3.5-9B/qwen3_5_9b_text_int8_convrot.safetensors", "size_gb": 8.96},
            {"name": "flux2_small_decoder_bf16.safetensors (VAE)", "path": "Wan2GP/ckpts/moss_image/flux2_small_decoder_bf16.safetensors", "size_gb": 0.06},
        ],
    },
    "fibo2-edit-turbo": {
        "backend_id": "fibo2-sdcpp",
        "dir": "fibo2",
        "backend_type": "fibo_sdcpp",
        "transformer": "fibo2_edit_turbo_int8_convrot.safetensors",
        "cfg_scale": 1.0,
        "category": "image",
        "bits": "INT8 ConvRot",
        "description": "BRIA Fibo 2.0 Edit Turbo — edicao multi-referencia em 4 passos (CFG 1), TE Qwen3-VL-4B, VAE FLUX.2, via sd.cpp (arch fibo2 nativa)",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "fibo",
        "default_size": (1024, 1024),
        "components": [
            {"name": "fibo2_edit_turbo_int8_convrot.safetensors (DiT)", "path": "fibo2/diffusion_models", "size_gb": 8.41},
            {"name": "Qwen3VL-4B-Instruct-Q4_K_M.gguf (text encoder)", "path": "fibo2/te", "size_gb": 2.50},
            {"name": "flux2-vae.safetensors (VAE FLUX.2)", "path": "fibo2/vae", "size_gb": 0.34},
        ],
    },
    # fibo2-dev REMOVIDO 24/out: A/B com seed e caption VGL congelados deu 263s (20 passos,
    # CFG 5) contra 39s do edit-turbo (4 passos, CFG 1) — qualidade igual ou melhor no turbo,
    # so perdendo aderencia literal ao campo lighting. Transformer de 8,4 GB deletado.
    # Unica vantagem do dev seria negative prompt (CFG 1 desliga guidance); se precisar, rebaixar.

    # ── DreamLite2 (ByteDance 0.39B DiT mobile) — servido pelo llama-swap (lane dreamlite2) ──
    # Wiring: backends/dreamlite2_swap.py (HTTP → /v1/images/generations | /v1/images/edits).
    # Pesos em ~/.llama-models/dreamlite2/DreamLite2-mobile (fora do MODELS_DIR do diffuse);
    # o load/evict é do llama-swap (matrix image_dl2). Mobile = 4 steps, CFG-free (sem negative).
    "dreamlite2": {
        "backend_id": "dreamlite2-llama-swap",
        "dir": "dreamlite2/DreamLite2-mobile",
        "backend_type": "dreamlite2_swap",
        "category": "image",
        "bits": "bf16 mobile (4 steps, CFG-free)",
        "description": "ByteDance DreamLite2 mobile via llama-swap (lane dreamlite2): T2I + edicao instrucional single/multi-ref; 1024² em ~1s",
        "enhance_model": "ornith-1.5-35b-heretic",
        "enhance_type": "vision",
        "default_size": (1024, 1024),
        "components": [
            {"name": "DreamLite2-mobile (text_encoder 1.75 + transformer 0.77 + vae 10.7MB) [em ~/.llama-models/dreamlite2]", "path": "dreamlite2", "size_gb": 2.55},
        ],
    },

}
