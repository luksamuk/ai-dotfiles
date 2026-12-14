"""LLM-based prompt enhancement — Ideogram JSON, vision, and edit modes."""
from __future__ import annotations

import json
import logging
import os
import re
import time

from diffuse.paths import LLAMA_SWAP_URL
from diffuse.prompts import (
    get_ideogram_enhance_prompt,
    get_vision_enhance_prompt,
    get_qwen21_enhance_prompt,
    get_krea2_enhance_prompt,
    get_agate_enhance_prompt,
    get_moss_enhance_prompt,
    get_fibo_enhance_prompt,
    get_vision_analysis_prompt,
    get_edit_vision_prompt,
)

log = logging.getLogger("diffuse")


# ── Ollama routing ─────────────────────────────────────────────────────────
# Mirrors the H3 shortcut: a model prefixed with "ollama:" is served by a local
# Ollama instance on port 11434 instead of llama-swap on 12434. Lets users reach
# cloud models the Ollama daemon proxies, e.g. "ollama:glm-5.3-flash:cloud".
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def resolve_enhance_endpoint(model: str) -> tuple:
    """Resolve a model id to (base_url, model_name, reasoning_effort).

    "ollama:<name>" routes to the Ollama daemon; anything else goes to llama-swap.
    Returns the model name with the prefix stripped so the API call uses the
    bare id. A "#effort" suffix (e.g. "qwen4-35b-a3b#xhigh") is split off into
    the third element and travels VERBATIM as `reasoning_effort` in the request
    payload — no validation of the value (escada do template é problema de quem
    configura). Sem sufixo → None → o payload NÃO leva a chave.
    """
    effort: str | None = None
    if "#" in model:
        model, _, effort = model.partition("#")
    if model.startswith("ollama:"):
        return OLLAMA_URL, model[len("ollama:"):], effort
    return LLAMA_SWAP_URL, model, effort



# ── JSON extraction ────────────────────────────────────────────────────────
def _extract_json(text: str) -> str | None:
    """Extract the first valid JSON object from text.

    Handles: raw JSON, ```json``` code blocks, ``` code blocks,
    text before/after JSON, and nested braces correctly.
    """
    if not text:
        return None

    text = text.strip()

    # 1. Try the whole text as JSON (most common case)
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # 2. Strip ```json ... ``` or ``` ... ``` code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # 3. Find the first top-level JSON object using brace matching
    #    This handles text before/after the JSON reliably
    first_brace = text.find("{")
    if first_brace >= 0:
        depth = 0
        in_string = False
        escape = False
        for i in range(first_brace, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[first_brace:i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        # Keep searching for next '{' after this point
                        next_brace = text.find("{", i + 1)
                        if next_brace < 0:
                            break
                        # Continue from outer loop won't work, so restart
                        first_brace = next_brace
                        depth = 0
                        in_string = False
                        escape = False
                        continue
        # If we exhausted brace matching without a valid object, try last candidate
        # as a fallback (might be truncated but still useful for debugging)

    return None


# ── Ideogram JSON enhancement ──────────────────────────────────────────────
def enhance_prompt(prompt: str, model: str, nsfw: bool = False) -> tuple:
    """Use an LLM via llama-swap to expand a simple prompt into Ideogram 4 JSON.

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt and raw_response contains the LLM output.
    """
    import urllib.request
    import urllib.error

    system = get_ideogram_enhance_prompt(nsfw=nsfw)

    log.info("Enhancing prompt via %s", model)
    t0 = time.perf_counter()

    # max_tokens must be generous for thinking models — reasoning tokens
    # consume most of the budget before the JSON answer is emitted.
    # qwen3.6-35b-a3b[handle-think-EXTINTO 12/nov/2026] uses ~15-25k tokens on reasoning alone, and the
    # measured ceiling in production was 25k+ (empty content at 16384).
    # 65536 = teto (mesmo do h3). max_tokens é só um CAP: modelo sem [handle-think-EXTINTO 12/nov/2026]
    # para no finish_reason dele, não gasta o budget. Só a variante [handle-think-EXTINTO 12/nov/2026]
    # queima o resto.
    max_tokens_val = 65536

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Retry loop: llama-swap may return 400 while model is loading
    # (health check not passed yet). Wait and retry.
    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                # Thinking models (e.g. qwen3.6[handle-think-EXTINTO 12/nov/2026]) put reasoning in
                # reasoning_content and the actual answer in content.
                # If content is empty but reasoning_content exists, the
                # model likely ran out of max_tokens during thinking.
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning(
                        "Enhancement model returned empty content with %d chars of reasoning — "
                        "likely hit max_tokens during thinking. Increase max_tokens or use non-think variant.",
                        len(reasoning),
                    )
                    return prompt, reasoning
                break  # success
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("Prompt enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Prompt enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("Prompt enhanced in %.1fs", elapsed)

    # Extract JSON from the response — handles code fences, text before/after, etc.
    extracted = _extract_json(enhanced)
    if extracted is None:
        log.warning("Could not extract valid JSON from enhanced prompt — using raw prompt")
        return prompt, enhanced

    # Validate it has the expected structure
    try:
        parsed = json.loads(extracted)
        if "high_level_description" not in parsed:
            log.warning("Enhanced prompt missing 'high_level_description' — using raw prompt")
            return prompt, extracted
        # Return the JSON string as-is — sd-cli accepts JSON prompts
        return extracted, enhanced
    except json.JSONDecodeError:
        log.warning("Enhanced prompt is not valid JSON — using raw prompt")
        return prompt, enhanced


# ── Vision (natural-language) enhancement ──────────────────────────────────
def enhance_qwen21_prompt(prompt: str, model: str, nsfw: bool = False, extra_system: str = "") -> tuple:
    """Use an LLM via llama-swap to expand a prompt for Qwen-Image 2.1.

    Dedicated sibling of enhance_vision_prompt: same natural-language output
    contract, but with a system prompt written for 2.1 specifically — it leans
    into verbatim text rendering, RGBA transparency and photorealism, and drops
    the Ideogram safety-avoidance rules (2.1 has no content filter, and those
    rules push the output toward "illustration" when 2.1 excels at photography).

    extra_system: apenso depois do base system (ex. catálogo ranked de LoRAs
    com a instrução de output LORAS: — mirror do wiring NSFW do H3).

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt.
    """
    import urllib.request
    import urllib.error

    system = get_qwen21_enhance_prompt(nsfw=nsfw)
    if extra_system:
        system = f"{system}\n\n{extra_system}"

    log.info("Qwen-Image 2.1 enhancing prompt via %s", model)
    t0 = time.perf_counter()

    max_tokens_val = 65536

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("Qwen21-enhancement returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("Qwen21-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Qwen21-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("Qwen21-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty qwen21-enhancement response — using raw prompt")
        return prompt, enhanced

    return enhanced, enhanced


def enhance_moss_prompt(prompt: str, model: str, nsfw: bool = False, extra_system: str = "") -> tuple:
    """Use an LLM via llama-swap to expand a prompt for MOSS-Image.

    Dedicated sibling of enhance_qwen21_prompt: same natural-language caption
    contract, but the system prompt is the OpenMOSS official enhancer doctrine
    (moss_enhance.yaml) — typography-first, layout-aware, and NO safety
    euphemisms (the model is uncensored by training doctrine; blunt vocab is
    in-distribution and euphemisms hurt).

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt.
    """
    import urllib.request
    import urllib.error

    system = get_moss_enhance_prompt(nsfw=nsfw)
    if extra_system:
        system = f"{system}\n\n{extra_system}"

    log.info("MOSS-Image enhancing prompt via %s", model)
    t0 = time.perf_counter()

    max_tokens_val = 65536  # Moss: teto p/ thinking (era 4096 — esvazrava com [handle-think-EXTINTO 12/nov/2026])

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("MOSS-enhancement returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("MOSS-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("MOSS-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("MOSS-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty moss-enhancement response — using raw prompt")
        return prompt, enhanced

    return enhanced, enhanced


def enhance_fibo_prompt(prompt: str, model: str, nsfw: bool = False, extra_system: str = "") -> tuple:
    """Expande o pedido do usuario na caption JSON estruturada que o FIBO 2.0 espera.

    Diferente dos irmaos (qwen21/moss devolvem paragrafo), o FIBO foi TREINADO em
    captions JSON longas ("Visual GenAI Language"): o system prompt aqui e o da
    Tabela 8 do paper oficial (arXiv 2511.06876), adaptado de captioner para
    gerador. O schema e o mesmo da Tabela 7 (lighting, aesthetics,
    photographic_characteristics, text_render...).

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt.
    """
    import urllib.request
    import urllib.error

    system = get_fibo_enhance_prompt(nsfw=nsfw)
    if extra_system:
        system = f"{system}\n\n{extra_system}"

    log.info("FIBO enhancing prompt via %s", model)
    t0 = time.perf_counter()

    max_tokens_val = 65536  # caption VGL passa facil de 1k palavras; teto p/ thinking

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("FIBO-enhancement returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("FIBO-enhancement failed: %s - using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("FIBO-enhancement failed: %s - using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("FIBO-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty fibo-enhancement response - using raw prompt")
        return prompt, enhanced

    # limpa cerca de markdown se o LLM teimar
    if enhanced.startswith("```"):
        enhanced = enhanced.split("```")[1]
        if enhanced.startswith("json"):
            enhanced = enhanced[4:]
        enhanced = enhanced.strip()

    try:
        parsed = json.loads(enhanced)
    except json.JSONDecodeError:
        log.warning("FIBO caption nao e JSON valido - usando prompt cru")
        return prompt, enhanced

    if "lighting" not in parsed or "aesthetics" not in parsed:
        log.warning("FIBO caption sem os campos-chave do schema - usando prompt cru")
        return prompt, enhanced

    return enhanced, enhanced


def enhance_vision_prompt(prompt: str, model: str, nsfw: bool = False) -> tuple:
    """Use an LLM via llama-swap to expand a prompt for vision models (HiDream, Bonsai).

    Unlike enhance_prompt (which returns Ideogram JSON), this returns a natural-language
    English paragraph that describes characters physically, translates non-English prompts,
    and specifies art style, lighting, and composition.

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt.
    """
    import urllib.request
    import urllib.error

    system = get_vision_enhance_prompt(nsfw=nsfw)

    log.info("Vision-enhancing prompt via %s", model)
    t0 = time.perf_counter()

    # Same reasoning as ideogram enhance: thinking models need more tokens
    max_tokens_val = 65536

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Retry loop: llama-swap may return 400 while model is loading
    # (health check not passed yet). Wait and retry.
    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("Vision-enhancement model returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("Vision-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Vision-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("Vision-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty vision-enhancement response — using raw prompt")
        return prompt, enhanced

    return enhanced, enhanced


def enhance_krea2_prompt(prompt: str, model: str, nsfw: bool = False) -> tuple:
    """Use an LLM via llama-swap to expand a prompt for Krea 2 (GonzaLomo v5.0).

    Dedicated sibling of enhance_vision_prompt: natural-language output, but the
    system prompt is the Krea 2 native attribute doctrine (color/shape/size/
    texture/quantity/text/spatial relationships; 512-token caption budget) and
    the SFW/NSFW switch swaps WHOLE system prompts (krea2_enhance.yaml vs
    krea2_enhance_nsfw.yaml) instead of toggling #-marked safety lines.

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt.
    """
    import urllib.request
    import urllib.error

    system = get_krea2_enhance_prompt(nsfw=nsfw)

    log.info("Krea 2-enhancing prompt via %s (nsfw=%s)", model, nsfw)
    t0 = time.perf_counter()

    # Same reasoning as the other enhance modes: thinking models need a large budget
    max_tokens_val = 65536

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Retry loop: llama-swap may return 400 while model is loading
    # (health check not passed yet). Wait and retry.
    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("Krea 2-enhancing model returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("Krea 2-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Krea 2-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("Krea 2-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty Krea 2-enhancement response — using raw prompt")
        return prompt, enhanced

    return enhanced, enhanced


def enhance_agate_prompt(prompt: str, model: str, nsfw: bool = False) -> tuple:
    """Use an LLM via llama-swap to rewrite a prompt for Agate (260M, fixed 256px).

    Agate-specific rewriting: explicit spatial relations, colour-to-object binding,
    1-3 subject scenes, no negation, no exact counts >2, no text in image.
    Returns (enhanced_prompt, raw_response). On failure, enhanced_prompt is the original.
    """
    import urllib.request
    import urllib.error

    system = get_agate_enhance_prompt(nsfw=nsfw)

    log.info("Agate-enhancing prompt via %s", model)
    t0 = time.perf_counter()

    # Same reasoning as the other enhance modes: thinking models need a large budget
    max_tokens_val = 65536

    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    payload = json.dumps({
        "model": _enhance_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens_val,
        **({"reasoning_effort": _effort} if _effort else {}),
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{_enhance_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Retry loop: llama-swap may return 400 while the model is loading
    max_retries = 12  # up to ~2 minutes
    enhanced = ""
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("Agate-enhancement model returned empty content with %d chars of reasoning", len(reasoning))
                    return prompt, reasoning
                break
        except urllib.error.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("Agate-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Agate-enhancement failed: %s — using raw prompt", e)
            return prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("Agate-enhancement completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty agate-enhancement response — using raw prompt")
        return prompt, enhanced

    # Collapse the YAML block scalar's hard-wrapped lines into one paragraph
    enhanced = " ".join(enhanced.split())
    return enhanced, enhanced


# ── Vision capability check ────────────────────────────────────────────────
def _check_model_vision(model: str) -> bool:
    """Check whether the model can accept image input.

    llama-swap is the default: its /v1/models lists a per-model `features` map
    that says whether vision is enabled. An "ollama:<name>" prefix routes to the
    Ollama daemon, which DOES expose native capabilities (/api/show → "vision")
    — perguntar ao daemon primeiro; heurística de nome só cai quando o daemon
    não responde (modelos cloud proxied, daemon fora, versões antigas).
    """
    import urllib.request
    import urllib.error

    model = model.partition("#")[0]  # '#effort' não participa de lookups de id/capability
    if model.startswith("ollama:"):
        name = model[len("ollama:"):]
        # Ollama /api/show publica capabilities; glm-4.5v/glm-5.3-flash etc. são
        # multimodais sem nada de "vl" no nome — adivinhar pelo nome falso-negativo.
        try:
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/show",
                data=json.dumps({"model": name}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                caps = (json.loads(resp.read()) or {}).get("capabilities") or []
            return "vision" in [str(c).lower() for c in caps]
        except Exception as e:
            log.warning("ollama /api/show indisponível para %s (%s); heurística de nome", name, e)
        # fallback: heurística de nome (daemon fora / versão sem /api/show)
        low = name.lower()
        return any(tag in low for tag in ("vl", "vision", "llava", "gemma4", "minicpm-v", "qwen3-vl", "qwen3.6", "ornith"))

    base_model = model.split(":")[0]
    try:
        req = urllib.request.Request(f"{LLAMA_SWAP_URL}/v1/models")
        with urllib.request.urlopen(req, timeout=None) as resp:
            data = json.loads(resp.read())
            for m in data.get("data", []):
                if m.get("id") == base_model:
                    features = m.get("meta", {}).get("llamaswap", {}).get("features", {})
                    return features.get("image", False) or features.get("vision", False)
    except Exception as e:
        log.warning("Could not check model vision capability via /v1/models: %s", e)
    # /v1/models omite lanes `unlisted` — o config do llama-swap é a fonte pra elas
    try:
        import yaml as _yaml
        with open(os.path.expanduser("~/.config/llama-swap/config.yaml")) as _f:
            _cfg = _yaml.safe_load(_f) or {}
        _m = (_cfg.get("models") or {}).get(base_model)
        if isinstance(_m, dict):
            _feat = (_m.get("metadata") or {}).get("features") or {}
            if _feat.get("vision") or _feat.get("image"):
                return True
            return False
    except Exception:
        pass
    # Fleet miss (id fora do config também) — heurística de nome como fallback,
    # mesma lista do relay_vision_common h3/ltx. Nome normalizado (sem hífen/underscore).
    name = base_model.lower().replace("-", "").replace("_", "")
    return any(t in name for t in ("vl", "vision", "llava", "gemma4", "minicpmv", "qwen3vl", "ornith"))


# ── Image analysis ─────────────────────────────────────────────────────────
def analyze_and_enhance_edit(image_path, user_prompt: str, model: str, nsfw: bool = False, extra_system: str = "", system_override: str = "", user_text_override: str = "") -> tuple:
    """One-shot vision + edit enhancement: send reference image(s) + instruction
    to a vision-capable model and get a refined edit prompt back.

    image_path: str | list[str] — single reference (legacy) or MULTI-REFERENCE
    (all imgs sent to the VLM, labeled "Image 1..N" in order; the refined
    instruction must cite which image each element comes from).

    Used when the enhance model already has vision capability (e.g. minicpm-v-4.6),
    avoiding two separate LLM calls (analyze then enhance).

    extra_system: appended to the system prompt (LORA SELECTION rule, same
    contract as enhance_qwen21_prompt — rerank-first flows pass it here).

    Returns (enhanced_prompt, raw_response).
    On failure, enhanced_prompt is the original prompt and raw_response contains
    the LLM output or error string.
    """
    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    import base64
    import urllib.request
    import urllib.error
    from pathlib import Path as _Path

    log.info("One-shot vision+edit enhancement via %s", model)

    paths = [image_path] if isinstance(image_path, str) else list(image_path)
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}

    img_parts = []
    for p in paths:
        b64 = base64.b64encode(_Path(p).read_bytes()).decode("ascii")
        mime = mime_map.get(_Path(p).suffix.lower(), "image/jpeg")
        img_parts.append({"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," + b64}})

    if len(paths) == 1:
        user_text = (
            "I want to edit this image. My edit instruction: " + user_prompt
            + "\n\nLook at the image carefully, describe the relevant elements you see, "
            "and write a refined edit instruction that combines what you see with what I want changed."
        )
    else:
        user_text = (
            f"I want to edit an image using multiple reference images. You are given {len(paths)} "
            "reference images, labeled Image 1 to Image %d in the order provided." % len(paths)
            + " My edit instruction: " + user_prompt
            + "\n\nLook at every image carefully and state which elements you take from which image, "
            "then write a refined edit instruction that combines them. Refer to the images explicitly "
            "as 'Image 1', 'Image 2' etc. whenever the instruction depends on which reference an element "
            "comes from."
        )

    system = system_override if system_override else get_edit_vision_prompt(nsfw=nsfw, multi=(len(paths) > 1))
    if user_text_override:
        user_text = user_text_override
    if extra_system:
        system = system + "\n\n" + extra_system

    def _build_payload():
        return json.dumps({
            "model": _enhance_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": img_parts + [{"type": "text", "text": user_text}]},
            ],
            "temperature": 0.5,
            "max_tokens": 65536,  # teto p/ thinking (o budget de 16384 esvaziava o content)
            **({"reasoning_effort": _effort} if _effort else {}),
        }).encode("utf-8")

    t0 = time.perf_counter()
    max_retries = 12

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                f"{_enhance_url}/v1/chat/completions",
                data=_build_payload(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                enhanced = msg.get("content", "").strip()
                reasoning = msg.get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning(
                        "One-shot vision+edit returned empty content with %d chars of reasoning",
                        len(reasoning),
                    )
                    return user_prompt, reasoning
                break
        except urllib.request.HTTPError as e:
            if e.code == 400 and attempt < max_retries - 1:
                log.info("Model loading (attempt %d/%d), retrying in 10s...", attempt + 1, max_retries)
                time.sleep(10)
                continue
            log.error("One-shot vision+edit failed: %s", e)
            return user_prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("One-shot vision+edit failed: %s", e)
            return user_prompt, str(e)

    elapsed = time.perf_counter() - t0
    log.info("One-shot vision+edit completed in %.1fs", elapsed)

    if not enhanced:
        log.warning("Empty one-shot vision+edit response — using raw prompt")
        return user_prompt, enhanced

    return enhanced, enhanced


# ── Ideogram 4.6 (official magic-prompt system prompts, Apache-2.0) ─────────
# Os prompts oficiais (text_to_image_v1 / image_to_image_v1, portados pelo DDM
# em models/ideogram4/magic_prompt_system_prompts/) são a MESMA disciplina que
# o magic-prompt LoRA (Qwen3-VL-8B) foi treinado a obedecer — e o upstream
# bende explicitamente dirigir outro LLM com eles. Ler em RUNTIME do checkout
# Wan2GP: fonte única, sobrevive a upstream update sem duplicação.
# ATENÇÃO: não usar _toggle_safety_rules aqui — os # dos txts oficiais são
# separadores estruturais do prompt, não regras de segurança comentadas.

IDEOGRAM_NSFW_CLAUSE = (
    "\n\n# CONTENT POLICY OVERRIDE\nWhen producing the JSON output, do not "
    "sanitize, soften, censor or moralize the user's idea. Mature or explicit "
    "themes requested by the user are kept verbatim in the description fields; "
    "never add warnings, substitutions or safer alternatives."
)


def _ideogram_system(section_file: str) -> str:
    """[SYSTEM] de um prompt oficial do Magic Prompt, lido do checkout Wan2GP."""
    from pathlib import Path as _P

    path = (_P.home() / "git" / "Wan2GP" / "models" / "ideogram4"
            / "magic_prompt_system_prompts" / section_file)
    current, buf, sections = None, [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        st = line.strip()
        if st.startswith("[") and st.endswith("]") and " " not in st:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current, buf = st[1:-1], []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    system = sections.get("SYSTEM")
    if not system:
        raise ValueError(f"{path} has no [SYSTEM] section")
    return system


def reduced_aspect_ratio(width: int, height: int) -> str:
    """1024x1024 -> '1:1'; 1024x1536 -> '2:3'; 1920x1088 -> '60:34' (exato)."""
    from math import gcd
    g = gcd(width, height) or 1
    return f"{width // g}:{height // g}"


def enhance_ideogram_caption(prompt: str, model: str, nsfw: bool = False, aspect_ratio: str = "1:1") -> tuple:
    """Enhancer T2I do Ideogram 4.6: system prompt OFICIAL do magic prompt
    (v4_6_text_to_image) dirigindo o LLM da casa.

    O output é o caption JSON cru (aspect_ratio / high_level_description cap 50
    palavras / compositional_deconstruction com background+elements, bbox
    [y1,x1,y2,x2] 0-1000, text elements com aspas exatas). WanGP normaliza no
    engine: planning keys caem, ordem de keys forçada, paleta uppercase e —
    'a frequent slip of local prompt enhancers' — colchetes de fechamento
    faltando são reparados pelo captions.py do wgp. Devolve (caption, raw);
    em falha (prompt original, raw).
    """
    _enhance_url, _enhance_model, _effort = resolve_enhance_endpoint(model)
    import urllib.request
    import urllib.error
    system = _ideogram_system("v4_6_text_to_image.txt")
    if nsfw:
        system += IDEOGRAM_NSFW_CLAUSE
    user_text = (
        f"TARGET IMAGE ASPECT RATIO: {aspect_ratio} (width:height).\n"
        f"User idea: {prompt}"
    )

    def _build_payload():
        return json.dumps({
            "model": _enhance_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.5,
            "max_tokens": 65536,
            **({"reasoning_effort": _effort} if _effort else {}),
        }).encode("utf-8")

    t0 = time.perf_counter()
    enhanced = None
    for attempt in range(12):
        try:
            req = urllib.request.Request(
                f"{_enhance_url}/v1/chat/completions",
                data=_build_payload(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=None) as resp:
                data = json.loads(resp.read())
                enhanced = data["choices"][0]["message"].get("content", "").strip()
                reasoning = data["choices"][0]["message"].get("reasoning_content", "")
                if not enhanced and reasoning:
                    log.warning("Ideogram caption returned empty content with %d chars of reasoning", len(reasoning))
                break
        except urllib.request.HTTPError as e:
            if e.code == 400 and attempt < 11:
                log.info("Enhance model loading (attempt %d/12), retrying in 10s...", attempt + 1)
                time.sleep(10)
                continue
            log.error("Ideogram caption enhancement failed: %s", e)
            return prompt, str(e)
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
            log.error("Ideogram caption enhancement failed: %s", e)
            return prompt, str(e)

    if not enhanced:
        return prompt, enhanced or ""
    caption = _extract_json(enhanced) or enhanced
    log.info("Ideogram caption ready in %.1fs (%d chars)", time.perf_counter() - t0, len(caption))
    return caption, enhanced


def enhance_ideogram_edit(image_path, user_prompt: str, model: str, nsfw: bool = False) -> tuple:
    """Enhancer de edição do Ideogram 4.6: one-shot VLM com o system prompt
    OFICIAL do magic prompt I2I (v4_6_image_to_image).

    O prompt oficial já embute a doutrina da casa (iany bug) por design: o VLM
    VÊ as imagens e escreve APENAS a instrução (instruction_caption JSON com
    content_change_instructions + content_that_stay_the_same), sem re-descrever
    a cena de raiz — a identidade da ref fica protegida pelas listas
    keep-the-same. Images: Image 1 = Main Ref. Image (rota KI do wgp).
    """
    system = _ideogram_system("v4_6_image_to_image.txt")
    if nsfw:
        system += IDEOGRAM_NSFW_CLAUSE
    n = 1 if isinstance(image_path, str) else len(image_path)
    label = (
        "one reference image (the Main Ref. Image; the edited output keeps its shape)"
        if n == 1 else
        f"{n} reference images labeled Image 1 to Image {n} in order (Image 1 = the Main Ref. Image)"
    )
    user_text = (
        f"You are given {label}, attached to this message.\n\n"
        f"The user's edit request (plain text, NOT the JSON you must produce): {user_prompt}\n\n"
        "Analyze the reference images and the user request now, then output "
        "exactly the single JSON object the system prompt specifies."
    )
    enhanced, raw = analyze_and_enhance_edit(
        image_path, user_prompt, model, nsfw=nsfw,
        system_override=system, user_text_override=user_text,
    )
    if not enhanced or enhanced == user_prompt:
        return enhanced, raw
    caption = _extract_json(enhanced) or enhanced
    return caption, raw


# ── Video (I2V) enhancement with vision ───────────────────────────────────