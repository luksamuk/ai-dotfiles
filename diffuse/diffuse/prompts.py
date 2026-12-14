"""System prompts for LLM enhancement — loaded from YAML files."""
from __future__ import annotations

from pathlib import Path

import yaml

from diffuse.paths import PROMPTS_DIR

# ── Prompt name → YAML file mapping ────────────────────────────────────────
_PROMPT_FILES: dict[str, str] = {
    "ideogram_enhance": "ideogram_enhance.yaml",
    "vision_enhance": "vision_enhance.yaml",
    "qwen21_enhance": "qwen21_enhance.yaml",
    "krea2_enhance": "krea2_enhance.yaml",
    "krea2_enhance_nsfw": "krea2_enhance_nsfw.yaml",
    "agate_enhance": "agate_enhance.yaml",
    "moss_enhance": "moss_enhance.yaml",
    "fibo_enhance": "fibo_enhance.yaml",
    "anima_enhance": "anima_enhance.yaml",
    "edit_vision": "edit_vision.yaml",
    "edit_vision_multi": "edit_vision_multi.yaml",
    "vision_analysis": "vision_analysis.yaml",
}

# ── Cache ───────────────────────────────────────────────────────────────────
_cache: dict[str, str] = {}


def _load_prompt(name: str) -> str:
    """Load a system prompt from YAML, with caching."""
    if name in _cache:
        return _cache[name]

    filename = _PROMPT_FILES.get(name)
    if filename is None:
        raise ValueError(f"Unknown prompt: {name!r}. Available: {list(_PROMPT_FILES)}")

    path = PROMPTS_DIR / filename
    if not path.exists():
        # Fallback: try to find it relative to the package
        path = Path(__file__).resolve().parent.parent / "prompts" / filename

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    content = data.get("content", "").strip()
    if not content:
        raise ValueError(f"Prompt file {path} has empty 'content' field")

    _cache[name] = content
    return content


def _toggle_safety_rules(content: str, nsfw: bool) -> str:
    """When nsfw=False, uncomment #-prefixed safety avoidance lines.
    When nsfw=True, keep them commented (disabled)."""
    if nsfw:
        return content

    lines = content.split('\n')
    result = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith('#'):
            uncommented = stripped[2:] if stripped.startswith('# ') else stripped[1:]
            uncommented = uncommented.replace(' — disabled (LoRA bypasses the content filter)', '')
            result.append(uncommented)
        else:
            result.append(line)
    return '\n'.join(result)


# ── Convenience accessors ───────────────────────────────────────────────────
def get_ideogram_enhance_prompt(nsfw: bool = False) -> str:
    return _toggle_safety_rules(_load_prompt("ideogram_enhance"), nsfw)


def get_vision_enhance_prompt(nsfw: bool = False) -> str:
    return _toggle_safety_rules(_load_prompt("vision_enhance"), nsfw)


def get_qwen21_enhance_prompt(nsfw: bool = False) -> str:
    """Qwen-Image 2.1 has no content filter, so the Ideogram safety-rule rewrite
    does not apply — the prompt is used verbatim."""
    return _load_prompt("qwen21_enhance")


def get_krea2_enhance_prompt(nsfw: bool = False) -> str:
    """Krea 2 (GonzaLomo fine-tune) is uncensored: the SFW/NSFW switch swaps
    between two DEDICATED system prompts instead of toggling #-marked safety
    lines — the keep-people-clothed steering (normal mode) and the
    explicit-vocabulary doctrine (nsfw mode) are whole sections, not one-liners."""
    return _load_prompt("krea2_enhance_nsfw" if nsfw else "krea2_enhance")


def get_agate_enhance_prompt(nsfw: bool = False) -> str:
    """Agate is a small uncensored model (MIT, no filter); the Ideogram safety-rule
    rewrite does not apply — the prompt is used verbatim."""
    return _load_prompt("agate_enhance")


def get_fibo_enhance_prompt(nsfw: bool = False) -> str:
    """System prompt do FIBO 2.0 - caption JSON estruturada (schema VGL da BRIA)."""
    content = _load_prompt("fibo_enhance")
    return _toggle_safety_rules(content, nsfw)


def get_moss_enhance_prompt(nsfw: bool = False) -> str:
    """MOSS-Image is uncensored by training doctrine ("annotate rather than
    filter", OpenMOSS tech report) — no safety-avoidance rewrite; blunt vocab
    and explicit content are in-distribution."""
    return _load_prompt("moss_enhance")


def get_edit_vision_prompt(nsfw: bool = False, multi: bool = False) -> str:
    if multi:
        return _toggle_safety_rules(_load_prompt("edit_vision_multi"), nsfw)
    return _toggle_safety_rules(_load_prompt("edit_vision"), nsfw)


def get_vision_analysis_prompt(nsfw: bool = False) -> str:
    return _toggle_safety_rules(_load_prompt("vision_analysis"), nsfw)