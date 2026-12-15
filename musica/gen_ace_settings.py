#!/usr/bin/env python3
"""Gera o settings JSON do WanGP para o ACE Music V1 Flash (família flash do `musica`).

Uso: gen_ace_settings.py --settings OUT.json --letra TEXTO --alt TEXTO --dur N --steps N --seed N

O prompt vira a letra (tags [Verse]/[Chorus] em linha própria); o alt_prompt vira a
legenda/estilo. Instrumental: o wrapper já passa "[Instrumental]" na letra. Os demais
campos seguem o exemplo oficial do WanGP (shared/deepy/settings/gen_song/ACE Music
V1 Flash.json) com os valores validados na casa em 12/2026.
"""
import argparse
import json
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--settings", required=True, help="caminho do JSON de saída")
    p.add_argument("--letra", required=True, help="letra (ou [Instrumental])")
    p.add_argument("--alt", required=True, help="legenda/estilo (alt_prompt)")
    p.add_argument("--dur", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()

    settings = {
        "settings_version": 2.81,
        "model_type": "ace_music_v1_flash",
        "type": "ACE Music V1 Flash",
        "prompt": a.letra,
        "alt_prompt": a.alt,
        "duration_seconds": a.dur,
        "num_inference_steps": a.steps,
        "sample_solver": "ab3",
        "guidance_scale": 1,
        "temperature": 1,
        "top_k": 100,
        "top_p": 0.95,
        "seed": a.seed,
        "audio_prompt_type": "0",
        "model_mode": 0,
        "custom_guide": None,
        "custom_settings": {"save_score": 1},
        "prompt_enhancer": "",
        "multi_prompts_gen_type": "FG",
        "image_mode": 0,
    }
    with open(a.settings, "w", encoding="utf-8") as fh:
        json.dump(settings, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
