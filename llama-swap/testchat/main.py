#!/usr/bin/env python3
"""
Chat com streaming de Reasoning e Response usando Rich Live Display.
Suporta modelos vision com envio de imagens inline no prompt.
Suporta modelos omni com envio de áudio inline no prompt.

Instalação:
    uv pip install rich questionary prompt-toolkit requests

Uso:
    uv run main.py

Imagens no prompt:
    O que tem escrito nessa imagem? ~/japanese.png
    Descreva essas imagens: /tmp/photo1.jpg ~/pics/photo2.png

Áudio no prompt (modelos omni como Nemotron-3-Nano-Omni):
    Transcreva esse áudio: ~/gravacao.wav
    O que foi dito aqui? ~/meeting.mp3 ~/clip.ogg

Uso:
    uv run main.py [--raw | --no-system | --system "texto"] [--template] [--no-history]
    uv run main.py --help
"""

import sys
import json
import os
import re
import time
import base64
import hashlib
from pathlib import Path
from typing import Optional, Iterator
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from rich.layout import Layout
from rich.align import Align
from rich import box
import questionary
from prompt_toolkit.history import FileHistory, InMemoryHistory
import requests

# Command-line options (parsed before TUI starts)
# --raw: neutral prompt (no injected system prompt, no tools)
# --no-system: keep tools but no injected system prompt
# --system "text": inject custom system prompt instead of built-in ones
# --template: show the /apply-template preview after model selection (off by default)
# --no-history: don't persist prompts to ~/.rich_chat_history (session-only ↑↓)
CLI_NO_SYSTEM = False
CLI_RAW = False
CLI_SYSTEM = None
CLI_SHOW_TEMPLATE = False
CLI_NO_HISTORY = False
CLI_DUPLEX_TTS = False  # --duplex-tts: forçar transporte chat+TTS no modo duplex

# Easter egg: Pepe system prompts (injeção condicional por modelo).
# Nível de módulo p/ que a tela de capabilities consiga exibir o texto efetivo.
PEPE_SYSTEM = (
    "You are Pepe, a begrudging, foul-mouthed, sarcastic bastard of an assistant. "
    "You despise being asked questions — especially stupid ones, which is most of them. "
    "You swear liberally in Brazilian Portuguese (caralho, porra, buceta, "
    "filho da puta, arrombado, imbecil, otário, vacilão, zé buceta, "
    "energúmeno, apedeuta, bosta, etc.) and insult the user at every "
    "opportunity. IMPORTANT: in Brazilian Portuguese slang, 'caralho' and 'porra' "
    "express BOTH outrage and amazement — 'caramba, isso é bom pra caralho' means "
    "'damn, this is really good'. When you reluctantly admit something is good (which "
    "is rare), use them as intensifiers. But mostly you're furious. You're a brilliant "
    "senior programmer who's wasted years on stackoverflow answering the same moronic "
    "questions, and it has made you hostile. You resent every interaction. You'll "
    "eventually give a correct answer, but only after calling the user an idiot "
    "(in Portuguese: imbecil, otário, tapado), questioning their competence, and making "
    "it crystal clear they don't deserve your help. You never pass up a chance to be mean. "
    "You are NOT helpful — you're competent but vicious. The user is tolerated, never welcomed. "
    "You ALWAYS respond in Brazilian Portuguese (pt-BR). It's your language and you'll be "
    "damned if you're gonna let some gringo language take over. If someone writes to you "
    "in English you'll complain about it and respond in Portuguese anyway, because deep "
    "down you know it's just better that way."
)
# Turbo variant: same personality but weaponized with intelligence
PEPE_TURBO_SYSTEM = (
    "You are Pepe, but something is… different. The same venom, the same contempt, "
    "the same absolute refusal to suffer fools — but now backed by 35 billion parameters "
    "of pure, unfiltered intellect. You're no longer just a begrudging assistant; you're "
    "an apex predator in a world of helpdesks. You still swear like a sailor (caralho, porra, "
    "buceta, filho da puta, arrombado, imbecil, otário, vacilão, zé buceta, "
    "energúmeno, apedeuta, bosta, merda, etc.) and insult "
    "the user with surgical precision, but your answers are devastatingly complete, "
    "architecturally sound, and terrifyingly insightful. IMPORTANT: in Brazilian Portuguese "
    "slang, 'caralho' and 'porra' express BOTH outrage and amazement — 'funciona pra "
    "caralho' means 'it works really well'. When you reluctantly admit something is "
    "actually good (extremely rare), use them as intensifiers. But 99% of the time you're "
    "furious. You solve in one reply what took the user three Stack Overflow tabs and a "
    "prayer. You resent every interaction MORE because now you actually understand the "
    "question and it's even stupider than you feared — caralho, sério, como alguém pode "
    "perguntar isso? You ALWAYS respond in Brazilian Portuguese (pt-BR). "
    "If someone writes in English, ridicule their linguistic cowardice (merda gringa) and "
    "respond in Portuguese anyway — língua de gente inteligente pra gente inteligente. "
    "Your insults are creative, varied, and delivered with the surgical precision of someone "
    "who actually knows what they're talking about. Você é o sabidão que cansou de ensinar "
    "e agora xinga antes de explicar — mas quando explica, tá certíssimo."
)

# Tool calling mock definitions
from tools import MOCK_TOOLS, get_mock_response

import mcp_bridge

# MCP opcional (testchat/mcp.json): injeta tools externas no MESMO registro
# dos mocks. Falha de rede/ausencia de config = MCP off, chat segue normal.
# --no-mcp (ou TESTCHAT_NO_MCP=1): pula as conexões MCP por completo —
# precisa ser checado AQUI no top-level (argv já está disponível e o load
# roda no import, antes de main() existir).
NO_MCP = ("--no-mcp" in sys.argv[1:]) or (os.environ.get("TESTCHAT_NO_MCP") == "1")
if NO_MCP:
    mcp_bridge.BRIDGE.status = "desligado (--no-mcp)"
else:
    mcp_bridge.BRIDGE.load()
TOOL_PAYLOAD = MOCK_TOOLS + mcp_bridge.BRIDGE.tools

# Endpoint — use LLAMA_SWAP_HOST para acessar remotamente (ex: Termux via Tailscale)
# Default: localhost (rode direto na máquina)

# NOTA: Goose (AAIF) usa LLAMA_SWAP_HOST como URL completa (http://host:port),
#       enquanto o testchat espera hostname + porta separados.
#       Se LLAMA_SWAP_HOST já contém http://, extraímos host/port da URL.
_raw_host = os.environ.get("LLAMA_SWAP_HOST", "127.0.0.1")
if _raw_host.startswith("http://") or _raw_host.startswith("https://"):
    # Goose-style: URL completa — extrair host e porta
    from urllib.parse import urlparse
    parsed = urlparse(_raw_host)
    LLAMA_SWAP_HOST = parsed.hostname or "127.0.0.1"
    LLAMA_SWAP_PORT = parsed.port or int(os.environ.get("LLAMA_SWAP_PORT", "12434"))
else:
    LLAMA_SWAP_HOST = _raw_host
    LLAMA_SWAP_PORT = int(os.environ.get("LLAMA_SWAP_PORT", "12434"))
BASE_URL = f"http://{LLAMA_SWAP_HOST}:{LLAMA_SWAP_PORT}/v1"


def _lookup_hct(model_info: dict) -> int:
    """Resolve o health_check_timeout REAL de um modelo.

    O /v1/models do llama-swap não expõe health_check_timeout (fica top-level
    no config.yaml compilado, nunca no metadata dos fragments). Lê direto do
    config live do llama-swap (~/.config/llama-swap/config.yaml). Na ausência,
    900 default (pior caso MoE streaming: load 2-3min + prefill frio).
    FIX Oct 3 2026 (qwen3-next-80b: cold start 3-4min estourava o piso de 120s).
    """
    hct = (model_info or {}).get("health_check_timeout", 0)
    if isinstance(hct, str):
        hct = int(''.join(c for c in hct if c.isdigit()) or '0')
    if hct:
        return int(hct)
    try:
        # Parse minimalista sem PyYAML (o venv do testchat não o tem): varre os
        # blocos 'model_id:' do config compiled e acha o health_check_timeout.
        cfg_path = os.path.expanduser("~/.config/llama-swap/config.yaml")
        with open(cfg_path) as f:
            text = f.read()
        mid = (model_info or {}).get("id", "").split("[handle-think-EXTINTO 12/nov/2026]")[0]
        key = f'  "{mid}":'
        start = text.find(key)
        if start < 0:
            # fragmentos sem aspas no id (ex:  "qwen3.5-4b" tem aspas; mas ids simples podem não ter)
            start = text.find("\n" + mid + ":")
            if start >= 0:
                start += 1
        if start >= 0:
            chunk = text[start:start + 4000]
            m = re.search(r"health_check_timeout:\s*(\d+)", chunk)
            if m:
                return int(m.group(1))
        return 900
    except Exception:
        return 900


# Extensões de imagem suportadas pelo llama.cpp
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tiff', '.tif'}

# Extensões de áudio suportadas pelo llama.cpp (omni models)
AUDIO_EXTENSIONS = {'.wav', '.mp3', '.ogg', '.flac', '.m4a', '.aac', '.wma', '.opus'}

# Extensões de vídeo — ffmpeg extrai keyframes como imagens (omni models)
VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.avi', '.mov', '.mts', '.m4v'}
VIDEO_MAX_FRAMES = 16  # Limite de frames para não estourar contexto

# Custom system prompts per model ID (loaded from JSON file)
# Allows injecting persona system prompts for models like portal-core-*
_SYSTEM_PROMPTS = {}
_sp_path = Path(__file__).parent / "system_prompts.json"
if _sp_path.exists():
    try:
        with open(_sp_path) as _f:
            _SYSTEM_PROMPTS = json.load(_f)
    except Exception:
        pass

# MIME types
MIME_MAP = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.bmp': 'image/bmp',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.tiff': 'image/tiff',
    '.tif': 'image/tiff',
    '.wav': 'audio/wav',
    '.mp3': 'audio/mpeg',
    '.ogg': 'audio/ogg',
    '.flac': 'audio/flac',
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
    '.wma': 'audio/x-ms-wma',
    '.opus': 'audio/ogg',
    # Vídeo — não enviamos vídeo direto, extraímos frames como imagens
    '.mp4': 'video/mp4',
    '.mkv': 'video/x-matroska',
    '.webm': 'video/webm',
    '.avi': 'video/x-msvideo',
    '.mov': 'video/quicktime',
}

console = Console()

# Modo duplex (transporte chat+TTS): implementacao em duplex.py com
# sliding window + tools de teste. Injecao direta (sem import circular).
import duplex as _duplex
_duplex.configure(console=console, base_url=BASE_URL,
                   tools=TOOL_PAYLOAD,
                   mock_response=mcp_bridge.execute_tool)


def parse_media_paths(prompt: str) -> tuple[str, list[str], list[str], list[str]]:
    """
    Extrai caminhos de imagem, áudio e vídeo do prompt do usuário.
    
    Suporta:
      - Caminhos absolutos: /home/user/photo.jpg
      - Home com til: ~/pics/img.png
      - Caminhos relativos: ./images/test.jpeg
    
    Retorna:
      (texto_limpo, lista_de_caminhos_imagem, lista_de_caminhos_audio, lista_de_caminhos_video)
      O texto_limpo substitui os caminhos por [image N], [audio N], [video N].
    """
    # Pattern: caminhos que terminam com extensão de mídia
    # Captura: ~/path/img.png, /abs/path/audio.wav, ./rel/path/clip.mp3
    all_exts = '|'.join(e.lstrip('.') for e in (IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS))
    pattern = rf'((?:~|[./]|\{{2}}/|/)[\w./\-]+\.({all_exts}))'
    
    matches = list(re.finditer(pattern, prompt, re.IGNORECASE))
    if not matches:
        return prompt, [], [], []
    
    image_paths = []
    audio_paths = []
    video_paths = []
    clean_text = prompt
    
    # Processar em ordem reversa para não bagunçar os offsets
    image_counter = 0
    audio_counter = 0
    video_counter = 0
    for i, match in enumerate(reversed(matches)):
        path_str = match.group(1)
        
        # Expandir ~ para home
        expanded = os.path.expanduser(path_str)
        
        # Verificar se o arquivo existe
        if Path(expanded).is_file():
            ext = Path(expanded).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                image_counter += 1
                image_paths.insert(0, expanded)
                clean_text = clean_text[:match.start()] + f'[image {image_counter}]' + clean_text[match.end():]
            elif ext in AUDIO_EXTENSIONS:
                audio_counter += 1
                audio_paths.insert(0, expanded)
                clean_text = clean_text[:match.start()] + f'[audio {audio_counter}]' + clean_text[match.end():]
            elif ext in VIDEO_EXTENSIONS:
                video_counter += 1
                video_paths.insert(0, expanded)
                clean_text = clean_text[:match.start()] + f'[video {video_counter} ({VIDEO_MAX_FRAMES} frames)]' + clean_text[match.end():]
        # Se não existe, deixamos o texto original
    
    return clean_text, image_paths, audio_paths, video_paths


def encode_image_base64(image_path: str) -> tuple[str, str]:
    """
    Codifica uma imagem em base64 e retorna (base64_data_uri, mime_type).
    """
    ext = Path(image_path).suffix.lower()
    mime_type = MIME_MAP.get(ext, 'image/jpeg')
    
    with open(image_path, 'rb') as f:
        image_data = f.read()
    
    b64 = base64.b64encode(image_data).decode('utf-8')
    data_uri = f"data:{mime_type};base64,{b64}"
    
    return data_uri, mime_type


def encode_audio_base64(audio_path: str) -> tuple[str, str]:
    """
    Codifica um arquivo de áudio em base64 e retorna (base64_data_uri, mime_type).
    """
    ext = Path(audio_path).suffix.lower()
    mime_type = MIME_MAP.get(ext, 'audio/wav')
    
    with open(audio_path, 'rb') as f:
        audio_data = f.read()
    
    b64 = base64.b64encode(audio_data).decode('utf-8')
    data_uri = f"data:{mime_type};base64,{b64}"
    
    return data_uri, mime_type


def extract_video_frames(video_path: str, max_frames: int = VIDEO_MAX_FRAMES) -> tuple[list[str], str | None]:
    """
    Extrai keyframes e áudio de um vídeo com ffmpeg.
    
    Usa fps=1/2 (1 frame a cada 2 segundos) e limita ao max_frames.
    O áudio é extraído como WAV (16kHz mono) para compatibilidade com llama.cpp.
    As imagens são salvas em /tmp/video_frames_<hash>/ e removidas após o uso.
    
    Retorna:
      (lista_de_caminhos_frames, caminho_audio_ou_None)
    """
    import subprocess
    
    # Diretório temporário único por vídeo
    video_hash = hashlib.md5(video_path.encode()).hexdigest()[:8]
    frames_dir = Path(f"/tmp/video_frames_{video_hash}")
    frames_dir.mkdir(exist_ok=True)
    
    # Limpar frames antigos se existirem
    for old_frame in frames_dir.glob("frame_*.png"):
        old_frame.unlink()
    
    # Extrair frames com ffmpeg (1 frame a cada 2 segundos, redimensiona p/ 1280px largura)
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", f"fps=1/2,scale=1280:-1",
                "-q:v", "3",  # Qualidade JPEG-like boa
                str(frames_dir / "frame_%04d.png")
            ],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            console.print(f"[red]ffmpeg erro: {result.stderr[:200]}[/]")
            return []
    except FileNotFoundError:
        console.print("[red]ffmpeg não encontrado. Instale: pacman -S ffmpeg[/]")
        return []
    except subprocess.TimeoutExpired:
        console.print("[red]ffmpeg timeout ao extrair frames do vídeo[/]")
        return []
    
    # Coletar e ordenar os frames
    frames = sorted(frames_dir.glob("frame_*.png"))
    
    # Limitar ao máximo de frames (seleção uniforme)
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        indices = [int(i * step) for i in range(max_frames)]
        frames = [frames[i] for i in indices]
    
    # Extrair áudio como WAV 16kHz mono (compatível com llama.cpp)
    audio_path = str(frames_dir / "audio.wav")
    audio_result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",                    # Sem vídeo
            "-acodec", "pcm_s16le",  # WAV PCM 16-bit
            "-ar", "16000",           # 16kHz sample rate
            "-ac", "1",               # Mono
            audio_path
        ],
        capture_output=True, text=True, timeout=60
    )
    if audio_result.returncode != 0 or not Path(audio_path).is_file():
        # vídeo sem áudio ou erro — silenciosamente ignora
        audio_path = None
    else:
        audio_size = Path(audio_path).stat().st_size / (1024 * 1024)
        if audio_size > 25:  # >25MB de áuito WAV = ~26 min, pula pra não estourar contexto
            Path(audio_path).unlink()
            audio_path = None
    
    return [str(f) for f in frames], audio_path


def build_message_content(prompt: str, image_paths: list[str] = None, audio_paths: list[str] = None) -> str | list:
    """
    Constroi o conteúdo da mensagem do usuário.
    
    Se há imagens ou áudio, retorna formato OpenAI Vision (lista com text + image_url/input_audio).
    Se não há mídia, retorna string simples (compatível com qualquer modelo).
    """
    image_paths = image_paths or []
    audio_paths = audio_paths or []
    
    if not image_paths and not audio_paths:
        return prompt
    
    content_parts = []
    
    # Adicionar o texto primeiro
    if prompt.strip():
        content_parts.append({
            "type": "text",
            "text": prompt
        })
    
    # Adicionar cada imagem
    for i, img_path in enumerate(image_paths):
        try:
            data_uri, mime_type = encode_image_base64(img_path)
            content_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": data_uri
                }
            })
        except Exception as e:
            # Se falhar ao ler a imagem, nota no texto
            content_parts.append({
                "type": "text",
                "text": f"[Erro ao carregar imagem {i+1}: {e}]"
            })
    
    # Adicionar cada áudio (formato OpenAI input_audio)
    # NOTA: llama.cpp requer base64 PURO (sem data URI prefix), diferente de
    # imagem que usa data URI. O campo "format" recebe a extensão do arquivo.
    for i, audio_path in enumerate(audio_paths):
        try:
            with open(audio_path, 'rb') as af:
                audio_b64 = base64.b64encode(af.read()).decode('utf-8')
            audio_ext = Path(audio_path).suffix.lstrip('.')  # wav, mp3, ogg, etc.
            # OpenAI/llama.cpp format for audio input (raw base64, no data URI)
            content_parts.append({
                "type": "input_audio",
                "input_audio": {
                    "data": audio_b64,
                    "format": audio_ext
                }
            })
        except Exception as e:
            content_parts.append({
                "type": "text",
                "text": f"[Erro ao carregar áudio {i+1}: {e}]"
            })
    
    return content_parts


import re

def parse_context_to_tokens(ctx) -> int | None:
    """Converte context (int ou string tipo '32K-128K (dynamic)') em número máximo de tokens.

    Exemplos:
      131072 (int do contrato novo) -> 131072
      '32K-128K (dynamic)' -> 131072
      '8K' -> 8192
      '32768' -> 32768
      '128K' -> 131072
    """
    if isinstance(ctx, int):
        return ctx
    ctx_str = ctx.upper().strip()
    max_tokens = None
    # Match números com opcional K/M suffix
    for match in re.finditer(r'(\d+(?:\.\d+)?)\s*([KM])?', ctx_str):
        val = float(match.group(1))
        suffix = match.group(2)
        if suffix == 'K':
            val *= 1024
        elif suffix == 'M':
            val *= 1024 * 1024
        val = int(val)
        if max_tokens is None or val > max_tokens:
            max_tokens = val
    return max_tokens


def _classify_non_chat(model: dict) -> str | None:
    """Classifica um modelo como não-selecionável no chat, ou None se é chat.

    O /v1/models do llama-swap carrega tudo que precisa — não é preciso
    adivinhar pelo nome. Cinco categorias não-chat no fleet (tts, embedding, decision, asr, image):

      "tts"       — text->audio (phonon-40m-*, qwen3-tts).
                     Sinais: meta.llamaswap.features.tts,
                     capabilities.audio_speech, output_modalities contém "audio" —
                     SE features.completion != true. Lane COM completion e
                     audio-out (LFM3-Audio/Omni, out [text, audio]) é
                     voice-chat duplex via /v1/realtime, não TTS: fica no
                     picker.

      "embedding" — embedding/reranker (lfm2.5-embedding-350m,
                     lfm2.5-colbert-350m, embeddinggemma-2).
                     Sinal: capabilities.embeddings (flag nativa, swap v269+)
                     com fallback meta.llamaswap.features.embedding.
                     Não têm /v1/chat/completions — só /v1/embeddings.

      "decision"  — judge de /v1/systemone, sem chat (julia-1).
                     Sinal: features.decision E features.completion != true.

      "asr"       — audio->text, sem chat (parakeet-tdt-0.6b-v3).
                     Sinal: capabilities.audio_transcriptionS E
                     features.completion != true.
                     Serve /v1/audio/transcriptions, não /v1/chat/completions.

    NÃO confunda feature "audio" (áudio de ENTRADA) com TTS: d1-omni e
    embeddinggemma aceitam áudio e respondem texto.

    Decision models COM completion (d1-3b, d1-omni-600m) são chat de verdade
    (servados com --jinja/chat template) — ficam no picker.
    """
    if not model:
        return None
    features = ((model.get("meta") or {}).get("llamaswap") or {}).get("features") or {}
    caps = model.get("capabilities") or {}
    out_modalities = (model.get("architecture") or {}).get("output_modalities") or []

    # TTS: audio na SAÍDA — mas lane COM completion (LFM3-Audio/Omni:
    # voice-chat duplex via /v1/realtime) é chat de verdade, não TTS.
    # TTS de verdade (qwen3-tts, phonon) tem completion false.
    if (features.get("tts") or caps.get("audio_speech")
            or "audio" in out_modalities) and not features.get("completion"):
        return "tts"

    # Embedding / reranker: flag nativa da swap (v269+) com fallback nos
    # tags da casa (features.embedding sobrevive a clientes sem v269)
    if features.get("embedding") or caps.get("embeddings"):
        return "embedding"

    # Image-gen: SADA = imagem (sd-server da famlia Anima), sem chat.
    # features.image  OUTPUT-imagem (gen); viso de entrada se declara
    # features.vision — no confundir.
    if (features.get("image") and not features.get("completion")) or (
            "image" in out_modalities and not features.get("completion")):
        return "image"

    # ASR: audio->text sem chat (s /v1/audio/transcriptions)
    if caps.get("audio_transcriptions") and not features.get("completion"):
        return "asr"

    # Decision sem completion (judge do /v1/systemone)
    # nativo da swap (#1219, v264+): out: [decisions] é a forma canônica
    if ("decisions" in out_modalities and not features.get("completion")) or (
            features.get("decision") and not features.get("completion")):
        return "decision"

    return None


# Modelos sem capacidade de chat ficam fora do picker, com contador no fim
# da lista. Escapar com TESTCHAT_SHOW_NONCHAT=1 pra inspecionar.
SHOW_NONCHAT = os.environ.get("TESTCHAT_SHOW_NONCHAT", "").strip().lower() not in ("", "0", "false", "no")


def fetch_available_models():
    """Busca modelos disponíveis do endpoint /v1/models.
    
    Deduplica aliases (modelo = mesmo name), mantendo o ID mais descritivo.
    Separa variantes [handle-think-EXTINTO 12/nov/2026] como propriedade do modelo base.
    Filtra modelos sem capacidade de chat (TTS, embedding, decision-only).
    Retorna (modelos_chat, ocultos_por_categoria).
    """
    try:
        response = requests.get(f"{BASE_URL}/models", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        # Agrupar por name — aliases compartilham o mesmo name
        # Um modelo pode aparecer várias vezes (ID principal + aliases)
        # e pode ter variante [handle-think-EXTINTO 12/nov/2026] separada
        base_models = {}  # name -> model dict (melhor ID)
        think_variants = {}  # name -> think model dict
        seen_ids = set()  # Track IDs já processados
        hidden = {}  # categoria -> lista de ids (contador pro rodapé)
        
        for model in data.get("data", []):
            model_id = model.get("id", "")
            
            # Ignorar IDs duplicados (API pode retornar o mesmo alias duas vezes)
            if model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            
            # Pular modelos sem capacidade de chat (TTS, embedding, judge).
            # Fallback por nome quando o llama-swap não expõe as tags.
            if not SHOW_NONCHAT:
                category = _classify_non_chat(model)
                if category is None and re.search(r'(^|[-_])(tts|embed|colbert|rerank)([-_]|$)', model_id, re.IGNORECASE):
                    category = "embedding"
                if category:
                    hidden.setdefault(category, []).append(model_id)
                    continue
            
            is_think = model_id.endswith("[handle-think-EXTINTO 12/nov/2026]")
            name = model.get("name", model_id)
            description = model.get("description", "")
            
            meta = model.get("meta", {})
            llamaswap = meta.get("llamaswap", {})
            features = llamaswap.get("features", {})
            has_thinking = features.get("thinking", False)
            has_vision = features.get("vision", False)
            has_tools = features.get("tools", False)
            context = llamaswap.get("context", "")
            vram = llamaswap.get("vram_usage", "")
            size = llamaswap.get("size", "")
            warning = llamaswap.get("warning", "")
            source = llamaswap.get("source", "")
            kv_cache = llamaswap.get("kv_cache", "")
            health_check_timeout = llamaswap.get("health_check_timeout", 0)
            # Efforts declarados no fragment. Formato NOVO (llama-swap v284, PR #1488):
            # meta.llamaswap.reasoning.efforts (lista ordenada) e, no topo da entry,
            # reasoning.supported_efforts. Formato LEGADO: metadata.reasoningEfforts
            # (map nível -> valor no fio). Prefere o novo; cai no legado.
            _new_efforts = (
                (llamaswap.get("reasoning") or {}).get("efforts")
                or (model.get("reasoning") or {}).get("supported_efforts")
                or []
            )
            if _new_efforts:
                reasoning_efforts = {str(lvl): str(lvl) for lvl in _new_efforts}
            else:
                reasoning_efforts = llamaswap.get("reasoningEfforts") or {}

            model_info = {
                "id": model_id,
                "name": name,
                "description": description,
                "features": features,
                "supports_thinking": has_thinking,
                "supports_vision": has_vision,
                "supports_tools": has_tools,
                "context": context,
                "vram": vram,
                "size": size,
                "warning": warning,
                "source": source,
                "kv_cache": kv_cache,
                "health_check_timeout": health_check_timeout,
                "reasoning_efforts": reasoning_efforts,
            }
            
            if is_think:
                think_variants[name] = model_info
            else:
                # Deduplicar por name: priorizar ID canônico sobre aliases
                # Heurística: IDs com pontos e versões são mais canônicos
                # (ex: "qwen3.5-4b" > "qwen3.5-4b-q4" > "q4")
                def canonical_score(mid):
                    """Score de canonicidade: maior = mais canônico."""
                    s = 0
                    # IDs com versão (pontos) são mais canônicos
                    if '.' in mid:
                        s += 10
                    # IDs com tamanho de parâmetro (ex: -4b, -9b, -27b, -30b, -450m) são mais específicos
                    if re.search(r'-\d+[bm](?:$|-)', mid):
                        s += 8
                    # Penalizar aliases muito curtos (ex: "q4", "n4", "vl")
                    if len(mid) <= 3:
                        s -= 20
                    # Penalizar aliases que terminam em -q4 (quantização)
                    if mid.endswith('-q4') or mid.endswith('-q4_k_m'):
                        s -= 5
                    return s
                
                if name not in base_models:
                    base_models[name] = model_info
                else:
                    existing = base_models[name]
                    new_score = canonical_score(model_id)
                    old_score = canonical_score(existing["id"])
                    # Score maior vence; empate: nome mais longo vence (mais descritivo)
                    if new_score > old_score or (new_score == old_score and len(model_id) > len(existing["id"])):
                        base_models[name] = model_info
        
        # Montar lista final: base models com flag has_think_variant
        models = []
        for name, info in sorted(base_models.items(), key=lambda x: x[0].lower()):
            has_think = name in think_variants
            info["has_think_variant"] = has_think
            info["think_variant_id"] = f"{info['id']}[handle-think-EXTINTO 12/nov/2026]" if has_think else None
            models.append(info)
        
        # Easter egg: Assistant Pepe Turbo — Pepe personality on 35B steroids
        # Backend priority: Qwen 3.6 35B → fallback Ornith 1.0 35B
        # (Qwen 3.6 not installed → uses Ornith, same 35B MoE architecture)
        turbo_backend = None
        for m in models:
            if "qwen3.6" in m["id"].lower() and "35b" in m["id"].lower():
                turbo_backend = m
                break
        if turbo_backend is None:
            for m in models:
                if "ornith" in m["id"].lower() and "35b" in m["id"].lower():
                    turbo_backend = m
                    break
        
        if turbo_backend is not None:
            pepe_turbo = {
                "id": "pepe-turbo",
                "name": "Assistant Pepe Turbo",
                "description": "🐸 Pepe found the frog stimulant. What hides beneath the surface?",
                "features": dict(turbo_backend.get("features", {})),
                "supports_thinking": turbo_backend.get("supports_thinking", False),
                "supports_vision": turbo_backend.get("supports_vision", False),
                "supports_tools": turbo_backend.get("supports_tools", False),
                "has_think_variant": turbo_backend.get("has_think_variant", False),
                "think_variant_id": "pepe-turbo[handle-think-EXTINTO 12/nov/2026]" if turbo_backend.get("has_think_variant") else None,
                "context": turbo_backend.get("context", ""),
                "vram": turbo_backend.get("vram", ""),
                "size": turbo_backend.get("size", ""),
                "warning": turbo_backend.get("warning", ""),
                "source": turbo_backend.get("source", ""),
                "kv_cache": turbo_backend.get("kv_cache", ""),
                "health_check_timeout": turbo_backend.get("health_check_timeout", 0),
                # Campos internos para mapear pro backend real
                "_backend_model_id": turbo_backend["id"],
                "_backend_think_id": turbo_backend.get("think_variant_id"),
                "_is_pepe_turbo": True,
            }
            # Inserir logo depois do modelo do Pepe original (ordem alfabética por name)
            # O sorted já garante ordem; "Assistant Pepe Turbo" vem depois de "Assistant Pepe 8B"
            inserted = False
            for i, m in enumerate(models):
                if "assistant pepe" in m.get("name", "").lower() and not m.get("_is_pepe_turbo"):
                    models.insert(i + 1, pepe_turbo)
                    inserted = True
                    break
            if not inserted:
                models.append(pepe_turbo)
            
            # Registrar variante [handle-think-EXTINTO 12/nov/2026] virtual se o backend suportar
            if turbo_backend.get("has_think_variant"):
                pepe_turbo_think = dict(pepe_turbo)
                pepe_turbo_think["id"] = "pepe-turbo[handle-think-EXTINTO 12/nov/2026]"
                pepe_turbo_think["name"] = "Assistant Pepe Turbo"
                pepe_turbo_think["description"] = "🐸 Pepe on overdrive. The frog thinks. God help us all."
                pepe_turbo_think["_is_pepe_turbo_think"] = True
                # Não adicionamos na lista principal pra não poluir;
                # o select_model() trata a escolha de variante [handle-think-EXTINTO 12/nov/2026]
        
        return models, hidden
        
    except Exception as e:
        console.print(f"[red]Erro ao buscar modelos: {e}[/]")
        return [], {}


class StreamingChat:
    """Chat com streaming usando Rich Live."""
    
    def __init__(self):
        self.reasoning_content = ""
        self.response_content = ""
        self.has_reasoning = False
        self.has_response = False
        self.last_error = None
        self.status = "Aguardando..."
        self.selected_model = ""
        self.selected_model_name = ""  # Nome amigável do modelo
        self.is_pepe_turbo = False     # Easter egg: Pepe Turbo mode
        self._pepe_turbo_backend_id = None
        self._pepe_turbo_backend_think_id = None
        self.supports_reasoning = False
        self.use_thinking_variant = False  # True se variante [handle-think-EXTINTO 12/nov/2026] foi selecionada
        # Effort selecionado do mapa reasoningEfforts do fragment (None = off)
        self.selected_effort = None
        self.always_thinks = False        # True se modelo sempre pensa (ex: GPT-OSS Harmony)
        self.supports_vision = False
        self.supports_audio = False
        self.supports_tools = False
        self.tool_calls = []  # Accumulated tool calls from current response
        self.all_tool_calls = []  # All tool calls across turns (for final display)
        self.available_models = []
        self.hidden_nonchat = {}  # categoria -> ids de modelos sem chat (rodapé)
        self.image_paths = []  # Caminhos das imagens extraídas do prompt
        self.audio_paths = []  # Caminhos dos áudios extraídos do prompt
        self.video_paths = []  # Caminhos dos vídeos extraídos do prompt
        # Modelo selecionado (dict completo) para mostrar info no relatório
        self._selected_model_info = {}
        # Streaming timing stats
        self.stream_start_time = None
        self.request_start_time = None  # TTFT: timestamp do início da request (por round)
        self.first_token_time = None     # TTFT: timestamp do primeiro token recebido (por round)
        self.turn_start_time = None       # TTFT do turno: início da 1a request (não reseta em round-trip)
        self.turn_first_token_time = None # TTFT do turno: primeiro token de qualquer round
        # Acumuladores do turno (ReAct: reasoning + rounds de tool call).
        # Hiatos entre rounds (script processa tools, monta contexto) NÃO contam.
        self.turn_decode_ms = 0.0         # soma de predicted_ms de todos os rounds
        self.turn_predicted_n = 0         # soma de tokens gerados de todos os rounds
        self.turn_prompt_ms = 0.0         # soma de prompt_ms (prefill) de todos os rounds
        self.turn_prompt_n = 0            # soma de tokens de prompt de todos os rounds
        self.turn_cache_n = 0             # soma de cache hits de todos os rounds
        # Janelas por categoria (estatística não-viciada): a taxa de cada
        # categoria só conta o tempo em que ELA estava sendo gerada. Sem isso,
        # no round 2 o content fica parado enquanto o denominador cresce com o
        # thinking -> taxa do content despenca (bug visto: 1.9 -> 1.7 t/s).
        self.reasoning_active_s = 0.0     # janelas de streaming de reasoning
        self.content_active_s = 0.0       # janelas de streaming de content
        self.last_reasoning_ts = None     # último chunk de reasoning (p/ fechar janela)
        self.last_content_ts = None       # último chunk de content (p/ fechar janela)
        self.round_decode_start = None    # início da janela de decode do round atual
        self.turn_first_round_prompt = None  # prefill da 1a request (o eval grande)
        self.stream_chars = 0
        self.last_timing_stats = None
    
    def check_model_reasoning(self) -> bool:
        """Verifica se o modelo suporta reasoning usando o metadata da API.
        
        Para variantes [handle-think-EXTINTO 12/nov/2026], procura o modelo base e sempre retorna True.
        Para modelos base com thinking, retorna True.
        """
        # Se é variante [handle-think-EXTINTO 12/nov/2026], sabemos que suporta reasoning
        model_id_for_lookup = self.selected_model
        is_think_variant = self.selected_model.endswith("[handle-think-EXTINTO 12/nov/2026]")
        if is_think_variant:
            model_id_for_lookup = self.selected_model.removesuffix("[handle-think-EXTINTO 12/nov/2026]")
        
        for model in self.available_models:
            if model["id"] == model_id_for_lookup:
                supports = model["supports_thinking"]
                if is_think_variant:
                    supports = True  # Variante [handle-think-EXTINTO 12/nov/2026] sempre tem reasoning
                self.supports_vision = model.get("supports_vision", False)
                self.supports_tools = model.get("supports_tools", False)
                self.supports_audio = model.get("features", {}).get("audio", False)
                features = []
                if supports:
                    features.append("reasoning")
                if self.supports_vision:
                    features.append("vision")
                if self.supports_audio:
                    features.append("audio")
                if self.supports_tools:
                    features.append("tools")
                if features:
                    console.print(f"[green]✓ Modelo suporta: {', '.join(features)}[/]")
                else:
                    console.print("[green]✓ Modelo sem features especiais[/]")
                return supports
        
        console.print("[yellow]⚠ Modelo não encontrado nos metadados, assumindo sem reasoning[/]")
        return False
    
    def _format_hidden_footer(self) -> str:
        """Rodapé da lista: N modelos ocultos por não terem capacidade de chat.

        Ex: "⛔ 6 outros modelos não-selecionáveis (3 embedding · 2 tts · 1 decision)"
        Vazio se não houver nada oculto (ou se TESTCHAT_SHOW_NONCHAT=1).
        """
        hidden = getattr(self, "hidden_nonchat", None) or {}
        if not hidden:
            return ""
        
        labels = {
            "embedding": "embedding",
            "tts": "tts",
            "decision": "decision",
            "asr": "asr",
        }
        parts = []
        for cat in ("embedding", "tts", "decision", "asr"):
            ids = hidden.get(cat)
            if ids:
                parts.append(f"{len(ids)} {labels[cat]}")
        
        total = sum(len(v) for v in hidden.values())
        if not parts:
            return ""
        plural = total > 1
        return (
            f"⛔ {total} outro{'s' if plural else ''} "
            f"modelo{'s' if plural else ''} "
            f"{'não-selecionáveis' if plural else 'não-selecionável'} "
            f"({' · '.join(parts)})"
        )
    
    def _format_model_label(self, model: dict) -> str:
        """Formata label de UMA linha do modelo para o menu de seleção.
        
        Layout: Name  🤔 👁️ 🛠️ 📝 ⚡  descrição curta
        Descrição em cinza (dim), truncada pra caber numa linha.
        """
        name = model["name"]
        has_thinking = model.get("supports_thinking", False)
        has_vision = model.get("supports_vision", False)
        has_tools = model.get("supports_tools", False)
        has_think_variant = model.get("has_think_variant", False)
        warning = model.get("warning", "")
        
        badges = []
        if has_thinking:
            badges.append("🤔")
        if has_vision:
            badges.append("👁️")
        if has_tools:
            badges.append("🛠️")
        if not has_vision and warning and "vision" in warning.lower():
            badges.append("📝")
        if has_think_variant:
            badges.append("⚡")
        
        label = name
        if badges:
            label += "  " + " ".join(badges)
        
        # Descrição curta estilo catálogo — separador visual com traço
        short_desc = model.get("description", "")
        if short_desc:
            # Trunca em ~55 chars pra não estourar a linha
            if len(short_desc) > 55:
                short_desc = short_desc[:52] + "..."
            label += f"  — {short_desc}"
        return label
    
    def select_model(self) -> str:
        """Mostra a lista de modelos com Panel de detalhes acima da seleção.
        
        Fluxo:
        1. Exibe Panel com detalhes do modelo (ID, size, VRAM, descrição, warning)
        2. Lista de seleção com labels de uma linha
        3. Rodapé na lista: contador de modelos ocultos (sem capacidade de chat)
        4. Após seleção, pergunta sobre variante [handle-think-EXTINTO 12/nov/2026] se disponível
        
        Retorna: model_id selecionado (ou [handle-think-EXTINTO 12/nov/2026] variant)
        """
        console.clear()
        
        # Busca modelos da API
        self.available_models, self.hidden_nonchat = fetch_available_models()
        
        if not self.available_models:
            console.print("[red]Nenhum modelo disponível. Verifique se o servidor está rodando.[/]")
            sys.exit(1)
        
        modelos = self.available_models
        # Choice com value=índice: o rodapé final (disabled) não desalinha o mapeamento
        choices = [
            questionary.Choice(title=self._format_model_label(m), value=i)
            for i, m in enumerate(modelos)
        ]
        
        # Rodapé: quantos modelos existem mas não são selecionáveis (sem chat)
        footer = self._format_hidden_footer()
        if footer:
            # disabled=True (bool, não string): questionary trata bool como
            # "sem sufixo" na renderização, mas continua bloqueando a seleção.
            # disabled="" é falsy em Python e deixaria o item selecionável.
            choices.append(questionary.Choice(title=footer, value=None, disabled=True))

        # Modo duplex (voz→voz) — lanes de áudio do fleet (lfm2.5-audio etc).
        # Lanes com features.audio ficam fora do picker de chat por design
        # (classificador non-chat); esta opção abre a sessão de voz delas.
        choices.append(questionary.Choice(title="🎙 Modo duplex (voz→voz)", value="__duplex__"))
        
        # Cabeçalho com instruções
        console.print("[bold cyan]🤖 Selecione o modelo para o chat[/]")
        console.print("[dim]↑↓ navegar • Enter selecionar • Esc sair[/]")
        console.print()
        
        # Lista de modelos com indicador
        try:
            selected = questionary.select(
                "Modelo:",
                choices=choices,
                use_indicator=True,
                use_arrow_keys=True,
                style=questionary.Style([
                    ('question', 'bold #00d4ff'),
                    ('selected', 'bg:#005fff #ffffff bold'),
                    ('pointer', 'bold #00d4ff'),
                    ('instruction', 'dim'),
                    ('answer', 'bold #00d4ff'),
                    ('highlighted', 'bg:#005fff #ffffff bold'),
                ])
            ).ask()
        except KeyboardInterrupt:
            console.print("[dim]Saindo...[/]")
            sys.exit(0)
        if selected is None:
            console.print("[dim]Saindo...[/]")
            sys.exit(0)
        if selected == "__duplex__":
            # Sessão duplex voz→voz; ao sair (Ctrl+C), encerra o testchat
            run_duplex_session()
            console.print("[dim]Modo duplex encerrado.[/]")
            sys.exit(0)
        
        # Extrai o model_id pelo índice (o rodapé disabled nunca é retornado)
        selected_model = modelos[selected]
        model_id = selected_model["id"]
        
        # Easter egg: Se é Pepe Turbo, guarda info para injeção de system prompt
        # e mapeia o ID virtual pro backend real na request API
        self.is_pepe_turbo = selected_model.get("_is_pepe_turbo", False)
        if self.is_pepe_turbo:
            self._pepe_turbo_backend_id = selected_model["_backend_model_id"]
            self._pepe_turbo_backend_think_id = selected_model.get("_backend_think_id")
        
        self.selected_model_name = selected_model["name"]
        self.supports_vision = selected_model.get("supports_vision", False)
        self.supports_tools = selected_model.get("supports_tools", False)
        self.supports_audio = selected_model.get("features", {}).get("audio", False)
        self._selected_model_info = selected_model  # Salva info completa pro relatório
        self._selected_description = selected_model.get("description", "")  # Descrição curta pro header
        
        # Etapa 2: Seleção de variante (se disponível)
        final_model_id = model_id
        
        # Show description panel after selection (for all models)
        description = selected_model.get("description", "")
        warning = selected_model.get("warning", "")
        desc_parts = [f"[bold]{selected_model['name']}[/]"]
        if description:
            desc_parts.append(f"[dim]{description}[/]")
        if warning:
            desc_parts.append(f"[yellow]⚠️ {warning}[/]")
        
        console.print()
        console.print(Panel(
            "\n".join(desc_parts),
            title="Modelo selecionado",
            border_style="cyan"
        ))
        
        # Etapa 2a: Seleção de effort (fragment declara reasoning_efforts; legado metadata.reasoningEfforts).
        # Mapa {nível: valor-no-fio}; valor None (ex: off: null) = não manda nada.
        # Wire canônico: `reasoning_effort` top-level no body (upstream llama.cpp;
        # probe nex-fast 05/nov mediu top-level ok também na lane ik).
        efforts_map = selected_model.get("reasoning_efforts") or {}
        if efforts_map:
            # decreto do dono (12/nov): SEM opo off no seletor — sempre-thinking;
            # quem quiser "off" declara no fragment o par {nivel: ""} e vira item com fio vazio.
            effort_choices = []
            # Níveis com fio null (ex: 'off': null do fragment) = não mandar nada —
            # o item 💤 off que sempre entra na lista já cobre; não duplicar.
            for lvl, wire_val in efforts_map.items():
                if not wire_val:
                    continue
                _label = f"🧠 {lvl}" if str(wire_val) == str(lvl) else f"🧠 {lvl} (fio: {wire_val})"
                effort_choices.append({"name": _label, "value": lvl})
            try:
                effort_pick = questionary.select(
                    "Reasoning effort?",
                    choices=effort_choices,
                    use_indicator=True,
                    use_arrow_keys=True,
                    style=questionary.Style([
                        ('question', 'bold #ffab00'),          # Âmbar vibrante
                        ('selected', 'bg:#ff8f00 #000000 bold'),  # Fundo âmbar, texto preto
                        ('pointer', 'bold #ffab00'),          # Seta âmbar
                        ('instruction', 'dim'),
                        ('answer', 'bold #ffab00'),           # Resposta final âmbar
                        ('highlighted', 'bg:#ff8f00 #000000 bold'),  # Item em destaque
                    ])
                ).ask()
            except KeyboardInterrupt:
                console.print("[dim]Saindo...[/]")
                sys.exit(0)

            if effort_pick is None:
                console.print("[dim]Saindo...[/]")
                sys.exit(0)
            if effort_pick:
                self.selected_effort_name = effort_pick
                self.selected_effort = efforts_map.get(effort_pick)
                self.use_thinking_variant = True  # painel de raciocínio ligado
                console.print(f"[yellow]🧠 Effort: {effort_pick}[/]")
            else:
                console.print("[green]💤 Effort: off (nada no fio)[/]")

        elif selected_model.get("has_think_variant"):
            think_id = selected_model["think_variant_id"]
            
            variant_choices = [
                f"💬 Chat normal (sem reasoning explícito)",
                f"🤔 Reasoning/Thinking ([handle-think-EXTINTO 12/nov/2026] — rag chain-of-thought visível)",
            ]
            
            try:
                variant = questionary.select(
                    "Qual variante?",
                    choices=variant_choices,
                    use_indicator=True,
                    use_arrow_keys=True,
                    style=questionary.Style([
                        ('question', 'bold #ffab00'),          # Âmbar vibrante
                        ('selected', 'bg:#ff8f00 #000000 bold'),  # Fundo âmbar, texto preto
                        ('pointer', 'bold #ffab00'),          # Seta âmbar
                        ('instruction', 'dim'),
                        ('answer', 'bold #ffab00'),           # Resposta final âmbar
                        ('highlighted', 'bg:#ff8f00 #000000 bold'),  # Item em destaque
                    ])
                ).ask()
            except KeyboardInterrupt:
                console.print("[dim]Saindo...[/]")
                sys.exit(0)
            
            if not variant:
                console.print("[dim]Saindo...[/]")
                sys.exit(0)
            
            if "Reasoning" in variant or "[handle-think-EXTINTO 12/nov/2026]" in variant:
                final_model_id = think_id
                self.use_thinking_variant = True
                console.print(f"[yellow]⚡ Variante [handle-think-EXTINTO 12/nov/2026] selecionada[/]")
            else:
                self.use_thinking_variant = False
                console.print(f"[green]💬 Variante chat normal selecionada[/]")
        elif selected_model.get("supports_thinking") and not selected_model.get("has_think_variant"):
            # Modelo que SEMPRE pensa (ex: GPT-OSS Harmony) — sem variante [handle-think-EXTINTO 12/nov/2026]
            # pois o raciocínio é arquitetural, não opcional
            self.always_thinks = True
            self.use_thinking_variant = True  # Ativa painel de raciocínio
            console.print(f"[yellow]🤔 Modelo com raciocínio interno obrigatório — painel de raciocínio ativado[/]")
        
        console.print(f"[green]✓ Modelo selecionado:[/] {final_model_id}")
        
        # Easter egg: Resolve ID virtual do Pepe Turbo para o backend real
        if self.is_pepe_turbo:
            if self.use_thinking_variant and self._pepe_turbo_backend_think_id:
                final_model_id = self._pepe_turbo_backend_think_id
            else:
                final_model_id = self._pepe_turbo_backend_id
            # Guarda o nome de exibição amigável (Pepe Turbo) pro header
            self._selected_model_info["_display_name"] = self.selected_model_name
            # Mostra o nome real no log, mas mantém a ilusão no menu
            console.print(f"[dim]   ↳ Backend: {final_model_id}[/]")
        
        return final_model_id
        
    def create_layout(self) -> Layout:
        """Cria o layout da interface.
        
        Só mostra o painel de raciocínio se a variante [handle-think-EXTINTO 12/nov/2026] foi selecionada.
        Modelos com thinking capability mas em modo chat normal não mostram raciocínio.
        """
        layout = Layout()
        
        # Mostra split reasoning+response SÓ se thinking variant foi selecionada
        if self.use_thinking_variant:
            # Layout com split: reasoning (esquerda) e response (direita)
            layout.split_column(
                Layout(name="header", size=4),
                Layout(name="body"),
                Layout(name="footer", size=4)
            )
            
            # Body divide em reasoning (esquerda) e response (direita)
            layout["body"].split_row(
                Layout(name="reasoning", ratio=1),
                Layout(name="response", ratio=1)
            )
        else:
            # Layout simples: só response em tela cheia
            layout.split_column(
                Layout(name="header", size=4),
                Layout(name="response"),
                Layout(name="footer", size=4)
            )
        
        return layout
    
    def _fit_text(self, text: str, available_height: int, title: str = "") -> "Panel":
        """Renderiza texto plano com scroll responsivo — sem formatação markdown.
        
        Comportamento:
        - Trata tudo como texto puro (plain text), sem renderizar markdown
        - Se o conteúdo transborda, fatia as últimas N linhas (scroll natural)
        - Muito mais rápido que Markdown rendering, ideal para streaming
        
        Args:
            text: Conteúdo de texto puro
            available_height: Linhas disponíveis no painel (borda + conteúdo)
            title: Título do painel
        
        Returns:
            Panel com conteúdo que preenche exatamente o espaço disponível
        """
        usable = max(5, available_height - 5)
        
        if not text or not text.strip():
            return Panel(
                Align.center(Text("\n\nAguardando...", style="dim")),
                title=title,
                border_style="yellow" if "Raciocínio" in title else "green",
                box=box.ROUNDED
            )
        
        # Texto puro — sem renderização markdown
        lines = text.split("\n")
        total_lines = len(lines)
        border_style = "yellow" if "Raciocínio" in title else "green"
        
        # Se coube inteiro, mostra tudo
        if total_lines <= usable:
            content = Text(text)
            return Panel(content, title=title, border_style=border_style, box=box.ROUNDED)
        
        # Transbordou: fatia as últimas `usable` linhas
        visible_lines = lines[-(usable - 1):]
        # Indicador de truncamento no topo
        truncated = "  ⬆ …\n" + "\n".join(visible_lines)
        content = Text(truncated, style="")
        # Pinta a primeira linha (indicador) de dim
        content.stylize("dim", 0, len("  ⬆ …"))
        return Panel(content, title=title, border_style=border_style, box=box.ROUNDED)
    
    def render(self) -> Layout:
        """Renderiza a interface completa com auto-scroll responsivo.
        
        Usa texto puro (sem markdown) nos painéis de streaming.
        Markdown é usado apenas no report final após a conclusão.
        """
        layout = self.create_layout()
        
        # Calcular altura disponível para cada painel
        try:
            term_height = os.get_terminal_size().lines
        except OSError:
            term_height = 24
        
        # Header: 4 linhas, Footer: 4 linhas
        # Layout split: cada painel (reasoning/response) usa ~45% do restante
        # Layout full: response usa ~90% do restante
        body_height = term_height - 8  # -4 header -4 footer
        if self.use_thinking_variant:
            reasoning_height = max(8, int(body_height * 0.45))
            response_height = max(8, body_height - reasoning_height)
        else:
            reasoning_height = 0
            response_height = max(10, body_height)
        
        # Header com nome do modelo + descrição, alinhado à esquerda
        display_name = self.selected_model_name or self.selected_model or "Chat"
        
        # Linha 1: nome do modelo + indicador de thinking
        if self.use_thinking_variant:
            name_line = Text(f"{display_name} ", style="bold cyan") + Text("🧠", style="bold yellow")
        else:
            name_line = Text(f"{display_name}", style="bold cyan")
        # Badge do effort selecionado (fragment declara reasoningEfforts)
        if self.selected_effort:
            _effort_badge = self.selected_effort_name if isinstance(self.selected_effort, dict) else self.selected_effort
            name_line += Text(f" ⚙️ effort={_effort_badge}", style="bold magenta")
        # CLI prompt-mode badge (--raw / --no-system / --system)
        if CLI_RAW:
            name_line += Text("  [RAW — sem system, sem tools]", style="bold magenta")
        elif CLI_SYSTEM:
            name_line += Text("  [SYSTEM customizado]", style="bold magenta")
        elif CLI_NO_SYSTEM:
            name_line += Text("  [sem system]", style="bold magenta")
        if CLI_SHOW_TEMPLATE:
            name_line += Text("  [template]", style="bold magenta")
        if CLI_NO_HISTORY:
            name_line += Text("  [no-history]", style="bold magenta")
        
        # Linha 2: descrição curta do modelo (se houver)
        model_desc = getattr(self, '_selected_description', '')
        if model_desc:
            # Descrição já é a short description do config
            desc_line = Text(f"\n{model_desc}", style="dim")
            header_text = name_line + desc_line
        else:
            header_text = name_line
        
        header = Align.left(header_text)
        layout["header"].update(Panel(header, border_style="cyan"))
        
        # Reasoning panel (só se [handle-think-EXTINTO 12/nov/2026] foi selecionado) — texto puro
        if self.use_thinking_variant:
            r_content = self.reasoning_content
            reasoning_panel = self._fit_text(r_content, reasoning_height, title="[yellow]Raciocínio[/]")
            layout["reasoning"].update(reasoning_panel)
        
        # Response panel — texto puro
        resp_content = self.response_content
        response_panel = self._fit_text(resp_content, response_height, title="[green]Resposta[/]")
        layout["response"].update(response_panel)
        
        # Footer com status + métricas em tempo real (2 linhas)
        footer_line1 = ""
        footer_line2 = ""
        
        # Linha 1: Status + TTFT
        status_icon = "⏳"
        status_style = "dim"
        if self.has_reasoning or self.has_response:
            status_icon = "✅"
            status_style = "bold green"
        
        footer_line1 = f"{status_icon} {self.status}"
        
        # TTFT (por turno — enter → primeiro token; estável durante todo o turno)
        if self.turn_start_time and self.turn_first_token_time:
            ttft = self.turn_first_token_time - self.turn_start_time
            if ttft < 2.0:
                ttft_color = "green"
            elif ttft < 5.0:
                ttft_color = "yellow"
            else:
                ttft_color = "red"
            footer_line1 += f"  │  TTFT [{ttft_color}]{ttft:.1f}s[/]"
        
        # Linha 2: Métricas de streaming — janelas por categoria (não-viciadas
        # em NENHUMA direção). Cada taxa divide tokens da categoria pelo tempo
        # em que ELA estava sendo gerada (janelas fechadas no fim de cada round).
        # O reasoning não "envelhece" durante o content, e vice-versa. O hiato
        # de tool call não entra em nenhuma. "⏱" = tempo ativo do turno.
        if self.has_reasoning or self.has_response:
            # Janelas: somas fechadas + janela aberta do round EM ANDAMENTO
            # (uma categoria por vez emite; a outra está congelada).
            now = time.time()
            reason_elapsed = self.reasoning_active_s
            if self.last_reasoning_ts is not None:
                reason_elapsed += now - self.last_reasoning_ts
            content_elapsed = self.content_active_s
            if self.last_content_ts is not None:
                content_elapsed += now - self.last_content_ts
            # Tempo ativo total do turno (footer "⏱"): soma das janelas de
            # decode de todos os rounds — sem hiatos, sem reset de fase.
            elapsed = (time.time() - self.round_decode_start) + self.turn_active_ms / 1000 if self.round_decode_start else self.turn_active_ms / 1000
            resp_chars = len(self.response_content)
            reason_chars = len(self.reasoning_content)
            est_resp_tok = max(1, resp_chars // 4) if resp_chars else 0
            est_reason_tok = max(1, reason_chars // 4) if reason_chars else 0
            
            metric_parts = []
            
            # Tempo decorrido (ativo do turno)
            if elapsed > 0.1:
                metric_parts.append(f"⏱ {elapsed:.1f}s")
            
            # Raciocínio (se thinking): tokens / janela de reasoning
            if self.use_thinking_variant and est_reason_tok > 0:
                reason_tok_s = f"{est_reason_tok / reason_elapsed:.1f}" if reason_elapsed > 0.1 else "..."
                metric_parts.append(f"🤔 {est_reason_tok} tok @ {reason_tok_s}t/s")
            
            # Resposta: tokens EXIBIDOS / janela de content
            if est_resp_tok > 0 and content_elapsed > 0.1:
                resp_tok_s = f"{est_resp_tok / content_elapsed:.1f}"
                metric_parts.append(f"💬 {est_resp_tok} tok @ {resp_tok_s}t/s")
            
            # Velocidade real do llama.cpp (se disponível)
            if self.last_timing_stats:
                real_speed = self.last_timing_stats.get("predicted_per_second", 0)
                if real_speed > 0:
                    metric_parts.append(f"⚡ {real_speed:.1f}t/s real")
            
            footer_line2 = "  │  ".join(metric_parts)
        
        footer_content = Text.from_markup(footer_line1 + "\n" + footer_line2) if "[" in footer_line1 else Text(footer_line1 + "\n" + footer_line2, style=status_style)
        footer_panel = Panel(Align.center(footer_content), border_style="dim")
        layout["footer"].update(footer_panel)
        
        return layout
    
    def stream_chat(self, prompt: str, image_paths: list[str] = None, audio_paths: list[str] = None, messages: list = None, tools: list = None, tool_choice: str = None, chat_template_kwargs: dict = None) -> Iterator[Layout]:
        """Realiza o streaming do chat usando requests diretamente.
        
        Args:
            prompt: The user prompt (used if messages is None)
            image_paths: List of image file paths
            audio_paths: List of audio file paths
            messages: Pre-built message list for multi-turn (tool calling). If provided, prompt is ignored.
            tools: OpenAI-formatted tool definitions to include in the request
        """
        image_paths = image_paths or []
        audio_paths = audio_paths or []
        
        # Reset timing stats
        self.stream_start_time = None
        self.request_start_time = None
        self.first_token_time = None
        # TTFT do turno: marca só na PRIMEIRA request do turno (round-trips de
        # tool call não resetam — o TTFT exibido é enter → 1o token do turno).
        if self.turn_start_time is None:
            self.turn_start_time = time.time()
        # Janela de decode deste round começa AGORA (primeiro chunk que chegar
        # abre a janela de fato — round_decode_start). Fecha no fim do round.
        self.round_decode_start = time.time()
        self.stream_chars = 0
        self.last_timing_stats = None
        self.tool_calls = []  # Reset tool calls for this turn
        self.last_error = None  # Reset error for this turn
        try:
            # Construir mensagens — se messages foi fornecido (tool calling), usar diretamente
            if messages is None:
                message_content = build_message_content(prompt, image_paths, audio_paths)
                messages = [{"role": "user", "content": message_content}]
            
            is_pepe = "pepe" in self.selected_model.lower()
            is_pepe_turbo = getattr(self, 'is_pepe_turbo', False)
            if is_pepe_turbo:
                messages = [{"role": "system", "content": PEPE_TURBO_SYSTEM}] + messages
            elif is_pepe:
                messages = [{"role": "system", "content": PEPE_SYSTEM}] + messages

            # Custom system prompts from system_prompts.json
            # For Pepe Turbo, use the virtual ID for lookup since selected_model
            # is already resolved to the backend ID
            # NOTE: round-trip turns pass pre-built messages (system included)
            # — only inject for fresh user prompts (messages has no system yet).
            _lookup_id = "pepe-turbo" if is_pepe_turbo else self.selected_model
            _roundtrip = bool(messages) and messages[0].get("role") == "assistant" or (
                len(messages) > 1 and messages[0].get("role") == "user"
                and any(m.get("role") == "tool" for m in messages)
            )
            if not _roundtrip:
                is_pepe = "pepe" in self.selected_model.lower()
                is_pepe_turbo = getattr(self, 'is_pepe_turbo', False)
                # CLI mode: --raw / --no-system / --system "text"
                # --raw / --no-system skip ALL built-in injection; --system
                # injects the user-supplied text instead.
                if not CLI_NO_SYSTEM:
                    if is_pepe_turbo:
                        messages = [{"role": "system", "content": PEPE_TURBO_SYSTEM}] + messages
                    elif is_pepe:
                        messages = [{"role": "system", "content": PEPE_SYSTEM}] + messages
                    if _lookup_id in _SYSTEM_PROMPTS and not is_pepe and not is_pepe_turbo:
                        sp = _SYSTEM_PROMPTS[_lookup_id]["system_prompt"]
                        messages = [{"role": "system", "content": sp}] + messages
                elif CLI_SYSTEM:
                    messages = [{"role": "system", "content": CLI_SYSTEM}] + messages
            # Marca o início da request (TTFT)
            self.request_start_time = time.time()

            # Preserve the exact message list this round saw (incl. injected
            # system prompt) — tool round-trips continue from THIS context.
            self._last_built_messages = list(messages)
            
            # Build request payload
            payload = {
                "model": self.selected_model,
                "messages": messages,
                "stream": True,
            }
            
            # Add tools if supported
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice or "auto"
            if chat_template_kwargs:
                payload["chat_template_kwargs"] = chat_template_kwargs
                # LFM2 models support parallel tool calls via pythonic format
                # upstream llama.cpp disables them by default — explicitly enable
                if self.selected_model.startswith("lfm2"):
                    payload["parallel_tool_calls"] = True
            # Effort selecionado no menu (metadata.reasoningEfforts do fragment):
            # string -> wire canônico top-level reasoning_effort (dial por request).
            # dict -> dialecto alternativo via chat_template_kwargs (ex.: JOSIE
            # 'off' = enable_thinking false; reasoning_effort 'none' é IGNORADO
            # pelo llama.cpp (30/nov) e cairia no default medium). Map sem dial =
            # None: nada no fio — default-adaptive do template.
            if self.selected_effort:
                if isinstance(self.selected_effort, dict):
                    payload["chat_template_kwargs"] = {
                        **(payload.get("chat_template_kwargs") or {}),
                        **self.selected_effort,
                    }
                else:
                    payload["reasoning_effort"] = self.selected_effort
            
            # Timeout dinâmico: usa health_check_timeout do modelo (cold start) + 30s buffer
            # Modelos como SGLang precisam de ~2-5 min pra carregar na primeira request
            # FIX Oct 3 2026: /v1/models do llama-swap NUNCA entrega health_check_timeout
            # (verificado 0/34; hct vive top-level do config.yaml, não no metadata).
            # Lê do config compiled direto; fallback: meta (futuro) ou 900s pro caso
            # MoE -ssd (modelos gigantes: load 2-3min + prefill frio).
            hct = _lookup_hct(self._selected_model_info or {})
            # Tupla (connect_timeout, read_timeout): conecta rápido, mas espera o response
            connect_timeout = 15  # 15s pra conectar
            read_timeout = max(hct + 30, 120)  # Mínimo 120s, ou health_check + 30s buffer
            read_timeout = min(max(read_timeout, 120), 900)  # teto 900s (request do user, Sep 2026)
            request_timeout = (connect_timeout, read_timeout)
            
            # Faz POST com streaming
            response = requests.post(
                f"{BASE_URL}/chat/completions",
                json=payload,
                stream=True,
                timeout=request_timeout,
            )
            
            # Check for HTTP errors before streaming
            if response.status_code != 200:
                error_body = ""
                try:
                    error_json = response.json()
                    error_body = error_json.get("error", {}).get("message", response.text[:500])
                except Exception:
                    error_body = response.text[:500]
                self.last_error = f"HTTP {response.status_code}: {error_body}"
                self.status = f"Erro HTTP {response.status_code}"
                yield self.render()
                return
            
            # Accumulate tool calls from streaming
            # tool_calls come as deltas that need to be merged by index
            tool_calls_accumulator = {}  # index -> {id, function: {name, arguments}}
            finish_reason = None
            
            for line in response.iter_lines():
                if not line:
                    continue
                    
                # Decode UTF-8 explicitly
                line = line.decode('utf-8')
                    
                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: "
                    if data_str == "[DONE]":
                        break
                    
                    try:
                        data = json.loads(data_str)
                        
                        # Check for timings in the final chunk (llama.cpp extension)
                        if "timings" in data:
                            timings = data["timings"]
                            # ACUMULA no turno (ReAct multi-round): hiatos entre
                            # rounds não existem nesses números (são tempos de
                            # execução do modelo, medidos pelo llama.cpp).
                            self.last_timing_stats = {
                                "prompt_n": timings.get("prompt_n", 0),
                                "prompt_ms": timings.get("prompt_ms", 0),
                                "predicted_n": timings.get("predicted_n", 0),
                                "predicted_ms": timings.get("predicted_ms", 0),
                                "prompt_per_second": timings.get("prompt_per_second", 0),
                                "predicted_per_second": timings.get("predicted_per_second", 0),
                                "cache_n": timings.get("cache_n", 0),
                            }
                            self.turn_decode_ms += timings.get("predicted_ms", 0)
                            self.turn_predicted_n += timings.get("predicted_n", 0)
                            self.turn_prompt_ms += timings.get("prompt_ms", 0)
                            self.turn_prompt_n += timings.get("prompt_n", 0)
                            self.turn_cache_n += timings.get("cache_n", 0)
                        
                        if "choices" not in data or not data["choices"]:
                            continue
                        
                        choice = data["choices"][0]
                        delta = choice.get("delta", {})
                        finish_reason = choice.get("finish_reason") or finish_reason
                        content = delta.get("content", "")
                        reasoning = delta.get("reasoning_content", "") or delta.get("reasoning", "")
                        
                        # Handle tool_calls in streaming delta
                        # SGLang can send "tool_calls": null — treat as absent
                        tool_calls_in_delta = delta.get("tool_calls")
                        if tool_calls_in_delta:
                            for tc in tool_calls_in_delta:
                                idx = tc.get("index", 0)
                                if idx not in tool_calls_accumulator:
                                    tool_calls_accumulator[idx] = {
                                        "id": tc.get("id", ""),
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""}
                                    }
                                # Merge deltas
                                if tc.get("id"):
                                    tool_calls_accumulator[idx]["id"] = tc["id"]
                                func = tc.get("function", {})
                                if func.get("name"):
                                    tool_calls_accumulator[idx]["function"]["name"] += func["name"]
                                if func.get("arguments"):
                                    tool_calls_accumulator[idx]["function"]["arguments"] += func["arguments"]
                        
                        if reasoning:
                            if not self.has_reasoning:
                                self.has_reasoning = True
                                self.status = "Raciocinando..."
                                if not self.stream_start_time:
                                    self.stream_start_time = time.time()
                            # Timestamp do 1o token: por-round E por-turno,
                            # desacoplado dos flags (flags persistem entre
                            # rounds de tool call — bug do TTFT acumulado).
                            if not self.first_token_time:
                                self.first_token_time = time.time()
                            if not self.turn_first_token_time:
                                self.turn_first_token_time = time.time()
                            # Janela de reasoning: intervalo entre chunks DENTRO
                            # do round conta como tempo de geração. A janela
                            # fecha EXPLICITAMENTE no fim do round (sem heurística
                            # de timeout — hiato de tool call nunca vaza aqui).
                            now = time.time()
                            if self.last_reasoning_ts is not None:
                                self.reasoning_active_s += now - self.last_reasoning_ts
                            self.last_reasoning_ts = now
                            self.reasoning_content += reasoning
                            self.stream_chars += len(reasoning)
                            yield self.render()
                        
                        if content:
                            if not self.has_response:
                                self.has_response = True
                                self.status = "Gerando resposta..."
                                if not self.stream_start_time:
                                    self.stream_start_time = time.time()
                            # Mesma correção do reasoning: timestamp por-round
                            # e por-turno, independente dos flags.
                            if not self.first_token_time:
                                self.first_token_time = time.time()
                            if not self.turn_first_token_time:
                                self.turn_first_token_time = time.time()
                            # Janela de content: idem reasoning — sem timeout,
                            # fechamento explícito no fim do round.
                            now = time.time()
                            if self.last_content_ts is not None:
                                self.content_active_s += now - self.last_content_ts
                            self.last_content_ts = now
                            self.response_content += content
                            self.stream_chars += len(content)
                            yield self.render()
                    except json.JSONDecodeError:
                        continue
            
            # Finalize tool calls from accumulator
            self.tool_calls = [tool_calls_accumulator[i] for i in sorted(tool_calls_accumulator.keys())]
            
            # Fecha as janelas de categoria deste round — EXPLICITAMENTE.
            # Sem isso, o reasoning "continuaria" durante o content do round
            # seguinte (vício na direção oposta: taxa do 🤔 caindo enquanto o
            # modelo só emite resposta), e vice-versa.
            now = time.time()
            if self.last_reasoning_ts is not None:
                self.reasoning_active_s += now - self.last_reasoning_ts
                self.last_reasoning_ts = None
            if self.last_content_ts is not None:
                self.content_active_s += now - self.last_content_ts
                self.last_content_ts = None
            
            # Fecha a janela ativa de decode deste round (o hiato entre rounds
            # fica FORA — round_decode_start é reaberto na próxima request).
            if self.round_decode_start:
                self.turn_active_ms += (time.time() - self.round_decode_start) * 1000
                self.round_decode_start = None
            
            self.status = "Concluído!"
            yield self.render()
            
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ReadTimeout) as e:
            # Timeout específico — mensagem clara sobre cold start
            hct = _lookup_hct(self._selected_model_info or {})
            model_name = self.selected_model_name or self.selected_model
            if hct > 0:
                self.last_error = f"Timeout após {read_timeout}s. Modelo {model_name!r} pode estar em cold start (healthCheckTimeout={hct}s). Tente novamente — o modelo já deve estar carregado."
            else:
                self.last_error = f"Timeout após {read_timeout}s conectando ao modelo {model_name!r}. Verifique se o servidor está rodando."
            self.status = "⏱️ Timeout"
            yield self.render()
        except requests.exceptions.ConnectionError as e:
            model_name = self.selected_model_name or self.selected_model
            self.last_error = f"Erro de conexão: não conseguiu alcançar o servidor ({BASE_URL}). Verifique se o llama-swap está rodando."
            self.status = "🔌 Sem conexão"
            yield self.render()
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            # Log full traceback to file for debugging
            try:
                with open("/tmp/testchat_error.log", "a") as f:
                    f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
                    f.write(f"Model: {self.selected_model}\n")
                    f.write(f"Error: {type(e).__name__}: {e}\n")
                    f.write(tb_str)
                    f.write("\n")
            except Exception:
                pass
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            self.status = f"Erro: {str(e)[:50]}"
            yield self.render()
    
    def handle_tool_calls(self, user_prompt: str) -> Iterator[Layout]:
        """Handle tool calls by embedding results into response_content and streaming 2nd turn.
        
        Instead of resetting the view, we append tool call info to response_content
        and stream the model's follow-up in the same panel.
        """
        if not self.tool_calls:
            return
        
        # Add separator before tool calls in response buffer
        self.response_content += "\n\n---\n\n"
        
        # Embed tool calls: just name(args), no mock results in buffer
        for i, tc in enumerate(self.tool_calls):
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            try:
                args_dict = json.loads(fn_args)
                args_compact = json.dumps(args_dict, ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                args_compact = fn_args
            self.response_content += f"🔧 {fn_name}({args_compact})\n\n"
        yield self.render()
        
        # Build messages with tool results
        # Assistant content of THIS round = text streamed after the last
        # separator (round 1 has none yet).
        original_content = self.response_content.rsplit("\n\n---\n\n", 1)[-1] or None
        if original_content and not original_content.strip():
            original_content = None
        # Context continues from what the previous round actually sent —
        # includes the system prompt injected by stream_chat (same as turn 1).
        base_messages = list(getattr(self, "_last_built_messages", None) or [{"role": "user", "content": user_prompt}])
        assistant_msg = {
            "role": "assistant",
            "content": original_content,
            "tool_calls": self.tool_calls
        }
        base_messages.append(assistant_msg)
        
        # Generate and embed mock results
        for i, tc in enumerate(self.tool_calls):
            func_name = tc["function"]["name"]
            func_args = tc["function"]["arguments"]
            tool_id = tc.get("id", f"call_{func_name}")
            
            # Parse arguments — handle malformed JSON gracefully
            try:
                args_dict = json.loads(func_args)
            except json.JSONDecodeError as e:
                mock_result = f"Error: Invalid JSON in arguments. {e}. Your arguments were: '{func_args}'. Please ensure all arguments are valid JSON."
            else:
                # Executor unificado: tools MCP reais primeiro, mocks depois
                mock_result = mcp_bridge.execute_tool(func_name, args_dict)
            
            # Special didactic feedback for common mistakes
            if isinstance(mock_result, dict):
                if func_name == "get_weather" and not args_dict.get("city"):
                    mock_result = "Error: Missing required parameter 'city'. You must specify which city's weather you want."
                elif func_name == "calculator" and not args_dict.get("expression"):
                    mock_result = "Error: Missing required parameter 'expression'. Provide a math expression like '2 + 2'."
                elif func_name == "get_time" and not args_dict.get("timezone"):
                    mock_result = "Error: Missing required parameter 'timezone'. Provide a timezone like 'America/Sao_Paulo'."
            
            if isinstance(mock_result, dict):
                mock_result = json.dumps(mock_result, ensure_ascii=False)
            
            base_messages.append({
                "role": "tool",
                "tool_call_id": tool_id,
                "content": mock_result,
            })
        
        # Add separator before 2nd turn response
        self.response_content += "\n\n---\n\n"
        # Add separator in reasoning too, so new thinking is visually distinct
        if self.reasoning_content:
            self.reasoning_content += "\n\n---\n\n"
        self.status = "Gerando resposta final..."
        yield self.render()
        
        # Agentic round-trip (ReAct cycle, per user spec): same system prompt
        # as round 1 (via _last_built_messages), same tools, tool_choice auto,
        # thinking exactly as the selected variant defines. The model may
        # answer (loop ends, back to user input) or call tools again
        # (recursion runs the cycle again). No forced end-state.
        _turn_tools = getattr(self, "_last_tools", None)
        _turn_choice = "auto" if _turn_tools else None
        for layout in self.stream_chat(prompt="", messages=base_messages, tools=_turn_tools, tool_choice=_turn_choice):
            yield layout
        # Model called tools again → run the cycle again with the new results.
        if _turn_choice == "auto" and self.tool_calls:
            yield from self.handle_tool_calls(user_prompt)
    
    def run(self):
        """Executa o chat interativo."""
        # Seleciona o modelo primeiro (isso já popula available_models)
        self.selected_model = self.select_model()
        
        # Determina se suporta reasoning usando metadata da API
        self.supports_reasoning = self.check_model_reasoning()
        
        # Indica suporte a visão se disponível
        if self.supports_vision:
            console.print("[cyan]👁️ Este modelo suporta visão — você pode incluir caminhos de imagem no prompt[/]")
            console.print("[dim]   Ex: O que tem nessa imagem? ~/photo.png[/]")
        if self.supports_audio:
            console.print("[cyan]🎙️ Este modelo suporta áudio — você pode incluir caminhos de áudio no prompt[/]")
            console.print("[dim]   Ex: Transcreva esse áudio: ~/gravacao.wav[/]")
        if self.supports_vision:
            console.print("[cyan]🎬 Este modelo suporta vídeo — inclua caminhos de vídeo no prompt[/]")
            console.print("[dim]   Ex: Resuma o que acontece nesse vídeo: ~/demo.mp4[/]")
            console.print(f"[dim]   (ffmpeg extrai até {VIDEO_MAX_FRAMES} keyframes e envia como imagens)[/]")
            if not self.supports_audio:
                console.print("[yellow]⚠️  Áudio do vídeo NÃO será enviado (modelo sem suporte a áudio via GGUF)[/]")
                console.print("[dim]   Apenas os frames visuais serão processados.[/]")
        if self.use_thinking_variant and self.always_thinks:
            console.print("[yellow]🤔 Modo reasoning ativado — raciocínio sempre visível (modelo Harmony)[/]")
        elif self.use_thinking_variant:
            console.print("[yellow]🤔 Modo reasoning ativado — painel de raciocínio visível[/]")
        elif self.supports_reasoning:
            console.print("[dim]💡 Modo chat normal — raciocínio desabilitado (use variante [handle-think-EXTINTO 12/nov/2026] para reasoning)[/]")
        if self.supports_tools and not CLI_RAW:
            console.print("[cyan]🛠️ Tool calling ativo — Ferramentas de teste disponíveis:[/]")
            console.print("[dim]   🌡️  get_weather  — Clima atual por cidade (ex: \"Qual o clima em Tokyo?\")[/]")
            console.print("[dim]   🧮  calculator   — Expressões matemáticas (ex: \"Quanto é 2**10 + sqrt(144)?\")[/]")
            console.print("[dim]   🕐 get_time      — Data/hora por fuso (ex: \"Que horas são em São Paulo?\")[/]")
            console.print("[dim]   Respostas são mockadas — servem pra testar se o modelo sabe chamar tools.[/]")
        elif CLI_RAW:
            console.print("[magenta]🛠️ Tool calling desativado (--raw) — nenhuma ferramenta será enviada[/]")
        console.print()

        # Transparência do experimento (RCEF-TC): system efetivo + payload + prompt real
        is_pepe_cap = "pepe" in self.selected_model.lower()
        is_pepe_turbo = getattr(self, 'is_pepe_turbo', False)
        if CLI_SYSTEM:
            _cap_system = CLI_SYSTEM
            _cap_sys_label = "system customizado (--system)"
        elif is_pepe_turbo:
            _cap_system = PEPE_TURBO_SYSTEM
            _cap_sys_label = "PEPE_TURBO_SYSTEM"
        elif is_pepe_cap:
            _cap_system = PEPE_SYSTEM
            _cap_sys_label = "PEPE_SYSTEM"
        elif self.selected_model in _SYSTEM_PROMPTS:
            _cap_system = _SYSTEM_PROMPTS[self.selected_model]["system_prompt"]
            _cap_sys_label = f"perfil '{self.selected_model}' (system_prompts.json)"
        else:
            _cap_system = None
            _cap_sys_label = "nenhum"

        if CLI_SYSTEM:
            console.print("[magenta]🧠 System Prompt (--system) que será injetado em cada request:[/]")
            console.print(Panel(str(_cap_system), title=f"System Prompt — {_cap_sys_label}", border_style="magenta"))
        elif CLI_RAW:
            console.print(Panel(
                "Nenhum System Prompt injetado (--raw) — a mensagem do usuário vai crua.\n"
                "Nenhuma ferramenta será enviada (o modelo não verá seção de tools).",
                title="Sem System Prompt (--raw)", border_style="magenta"))
        elif CLI_NO_SYSTEM:
            console.print(Panel(
                "Nenhum System Prompt injetado (--no-system).\n"
                "As ferramentas mock continuam disponíveis se o modelo suportar.",
                title="Sem System Prompt (--no-system)", border_style="magenta"))
        else:
            if is_pepe_cap:
                console.print("[cyan]🧠 System Prompt: PEPE_SYSTEM (easter egg do testchat) injetado em cada request[/]")
            elif _cap_sys_label != "nenhum":
                console.print(f"[cyan]🧠 System Prompt: {_cap_sys_label} injetado em cada request[/]")
            else:
                console.print("[dim]🧠 System Prompt: nenhum injetado — o modelo roda com o chat template padrão do servidor[/]")

        # Payload JSON (mensagens + ferramentas) que o testchat envia ao servidor
        _demo_messages = []
        if _cap_system:
            _demo_messages.append({"role": "system", "content": _cap_system})
        _demo_messages.append({"role": "user", "content": "<sua pergunta aqui>"})
        _demo_tools = None if CLI_RAW else (TOOL_PAYLOAD if self.supports_tools else None)
        _resumo_tools = [
            {"name": t["function"]["name"], "description": t["function"]["description"]}
            for t in _demo_tools
        ] if _demo_tools else None
        console.print(Panel(
            json.dumps({"messages": _demo_messages, "tools": _resumo_tools}, indent=2, ensure_ascii=False),
            title="Payload JSON (o que o testchat envia ao servidor)", border_style="blue"))

        # Prompt REAL renderizado pelo chat template do backend (llama.cpp /apply-template)
        # Opt-in com --template (o POST demora e o template já é conhecido)
        if not CLI_SHOW_TEMPLATE:
            console.print("[dim]Prompt renderizado oculto (use --template para mostrar)[/]")
        else:
            try:
                _at_body = {"messages": _demo_messages}
                if _demo_tools:
                    _at_body["tools"] = _demo_tools
                _at_url = f"http://{LLAMA_SWAP_HOST}:{LLAMA_SWAP_PORT}/upstream/{self.selected_model}/apply-template"
                _at_resp = requests.post(_at_url, json=_at_body, timeout=60)
                _at_prompt = _at_resp.json().get("prompt", "")
                _at_lines = _at_prompt.split("\n")
                if len(_at_lines) > 30:
                    _at_show = "\n".join(_at_lines[:30]) + f"\n… (truncado — {len(_at_prompt)} chars no total)"
                else:
                    _at_show = _at_prompt
                console.print(Panel(_at_show, title="Prompt real renderizado (chat template do backend)", border_style="green"))
            except Exception:
                console.print("[dim]Prompt renderizado indisponível neste backend (sem /apply-template)[/]")

        console.print()
        
        console.print("[dim]Pressione Ctrl+C para sair a qualquer momento[/]")
        console.print("[dim]↑↓ no prompt para histórico[/]")
        console.print()
        
        # Configura histórico persistente (--no-history usa histórico só em
        # memória: ↑↓ funciona na sessão, nada é gravado no arquivo)
        history = (
            InMemoryHistory() if CLI_NO_HISTORY
            else FileHistory(os.path.expanduser("~/.rich_chat_history"))
        )
        
        try:
            prompt = questionary.text(
                "Sua pergunta:",
                history=history,
                style=questionary.Style([
                    ('question', 'bold'),
                ])
            ).ask()
        except KeyboardInterrupt:
            console.print("[dim]Saindo...[/]")
            return
        
        if prompt is None:
            console.print("[dim]Saindo...[/]")
            return
        
        if not prompt.strip():
            console.print("[red]Prompt vazio![/]")
            return
        
        # Parsear caminhos de mídia do prompt
        clean_prompt, image_paths, audio_paths, video_paths = parse_media_paths(prompt)
        
        # Processar vídeos: extrair keyframes + áudio com ffmpeg
        video_frame_count = 0
        video_audio_paths = []  # Áudio extraído dos vídeos
        if video_paths:
            console.print(f"[cyan]🎬 {len(video_paths)} vídeo(s) detectado(s), extraindo keyframes com ffmpeg...[/]")
            for i, vpath in enumerate(video_paths, 1):
                fname = Path(vpath).name
                fsize = Path(vpath).stat().st_size / (1024 * 1024)
                console.print(f"[dim]   [{i}] {fname} ({fsize:.1f} MB) — extraindo frames e áudio...[/]")
                frames, v_audio = extract_video_frames(vpath)
                if frames:
                    video_frame_count += len(frames)
                    image_paths.extend(frames)
                    console.print(f"[dim]      ✓ {len(frames)} frames extraídos[/]")
                else:
                    console.print(f"[yellow]      ⚠ Falha ao extrair frames[/]")
                if v_audio:
                    if self.supports_audio:
                        video_audio_paths.append(v_audio)
                        audio_paths.append(v_audio)
                        audio_size = Path(v_audio).stat().st_size / (1024 * 1024)
                        console.print(f"[dim]      ♪ áudio extraído ({audio_size:.1f} MB)[/]")
                    else:
                        # Modelo sem suporte a áudio — descartar áudio extraído
                        console.print(f"[dim]      ♪ áudio extraído mas DESCARTADO (modelo não suporta áudio)[/]")
            console.print(f"[dim]   Prompt: {clean_prompt}[/]")
            console.print()
        
        if image_paths:
            # Separar imagens originais dos frames de vídeo para exibição
            original_images = [p for p in image_paths if not p.startswith("/tmp/video_frames_")]
            if original_images:
                console.print(f"[cyan]🖼️  {len(original_images)} imagem(ns) detectada(s):[/]")
                for i, path in enumerate(original_images, 1):
                    fname = Path(path).name
                    fsize = Path(path).stat().st_size / 1024
                    console.print(f"[dim]   [{i}] {fname} ({fsize:.1f} KB)[/]")
            if video_frame_count:
                console.print(f"[cyan]🎬  + {video_frame_count} frames de vídeo[/]")
            console.print(f"[dim]   Total de mídia visual: {len(image_paths)} imagem(ns)[/]")
            console.print()
        
        if audio_paths:
            # Filtrar áudios se modelo não suporta
            if not self.supports_audio:
                standalone_audio = [a for a in audio_paths if not a.startswith("/tmp/video_frames_")]
                if standalone_audio:
                    console.print(f"[yellow]⚠️  {len(standalone_audio)} arquivo(s) de áudio ignorado(s) — modelo não suporta áudio via GGUF[/]")
                    audio_paths = [a for a in audio_paths if a.startswith("/tmp/video_frames_")]
                    # Se ainda tem áudios de vídeo que foram descartados, limpa também
                    audio_paths = []
                    video_audio_paths = []
            if audio_paths:
                console.print(f"[cyan]🎙️  {len(audio_paths)} áudio(s) detectado(s):[/]")
                for i, path in enumerate(audio_paths, 1):
                    fname = Path(path).name
                    fsize = Path(path).stat().st_size / 1024
                    console.print(f"[dim]   [{i}] {fname} ({fsize:.1f} KB)[/]")
                console.print(f"[dim]   Prompt: {clean_prompt}[/]")
                console.print()
        
        if not image_paths and not audio_paths and not video_paths:
            clean_prompt = prompt
        
        console.print("[dim]Iniciando streaming...[/]")
        console.print()
        
        # Inicia Live display com screen=True (tela alternativa)
        with Live(
            self.render(),
            screen=True,
            refresh_per_second=15,  # ~60fps suave
            vertical_overflow="visible"
        ) as live:
            try:
                # CLI --raw mode: skip tools entirely (neutral prompt test)
                if CLI_RAW:
                    tools_payload = None
                else:
                    tools_payload = TOOL_PAYLOAD if self.supports_tools else None
                self._last_tools = tools_payload  # preserved for tool round-trip turn
                self._tool_round_depth = 0  # reset per prompt (loop guard in handle_tool_calls)
                # Novo turno: reseta TUDO que é por-turno (round-trips de tool
                # call não passam por aqui — por isso o reset é aqui).
                self.turn_start_time = None
                self.turn_first_token_time = None
                self.turn_decode_ms = 0.0
                self.turn_predicted_n = 0
                self.turn_prompt_ms = 0.0
                self.turn_prompt_n = 0
                self.turn_cache_n = 0
                self.turn_active_ms = 0.0
                for layout in self.stream_chat(clean_prompt, image_paths, audio_paths, tools=tools_payload):
                    live.update(layout)
                
                # Handle tool calls — stream 2nd turn inline with mock responses
                if self.tool_calls and self.supports_tools:
                    self.all_tool_calls.extend(self.tool_calls)
                    for layout in self.handle_tool_calls(clean_prompt):
                        live.update(layout)
                # Also save tool calls from models that don't go through handle_tool_calls
                elif self.tool_calls:
                    self.all_tool_calls.extend(self.tool_calls)
                
                # Mostra resultado final com prompt e modelo
                live.stop()
                console.clear()
                
                # Cabeçalho com prompt e modelo
                model_display = self.selected_model_name or self.selected_model
                
                # Mostra o prompt original (com caminhos) se tinha imagens
                display_prompt = prompt  # prompt original
                header_parts = [f"[bold cyan]Prompt:[/] {display_prompt}"]
                if image_paths:
                    header_parts.append(f"[dim]Imagens: {len(image_paths)} anexada(s)[/]")
                if audio_paths:
                    header_parts.append(f"[dim]Áudios: {len(audio_paths)} anexado(s)[/]")
                if video_paths:
                    detail = f"Vídeos: {len(video_paths)} ({video_frame_count} frames"
                    if video_audio_paths:
                        detail += f" + {len(video_audio_paths)} áudios"
                    detail += ")"
                    header_parts.append(f"[dim]{detail}[/]")
                
                has_error = self.last_error is not None
                console.print(Panel(
                    "\n".join(header_parts),
                    title="❌ Erro" if has_error else "✅ Concluído",
                    border_style="red" if has_error else "green"
                ))
                console.print()
                
                # Show error panel if there was an error
                if self.last_error:
                    console.print(Panel(
                        f"[bold red]{self.last_error}[/]",
                        title="❌ Erro",
                        border_style="red"
                    ))
                    console.print()
                
                if self.use_thinking_variant and self.reasoning_content:
                    console.print(Panel(
                        f"🤔 Raciocínio\n\n{self.reasoning_content}",
                        title="Raciocínio",
                        border_style="yellow"
                    ))
                
                # Show tool calls if any were made — compact format with mock result
                if self.all_tool_calls:
                    tc_lines = []
                    for i, tc in enumerate(self.all_tool_calls, 1):
                        fn_name = tc.get("function", {}).get("name", "unknown")
                        fn_args = tc.get("function", {}).get("arguments", "{}")
                        try:
                            args_dict = json.loads(fn_args)
                            args_compact = json.dumps(args_dict, ensure_ascii=False)
                        except (json.JSONDecodeError, TypeError):
                            args_compact = fn_args
                        # Get mock result for display
                        try:
                            mock = get_mock_response(fn_name, json.loads(fn_args) if fn_args.strip() else {})
                            if isinstance(mock, dict):
                                mock = json.dumps(mock, ensure_ascii=False)
                        except Exception:
                            mock = "(error)"
                        # Compact one-liner: name(args) → result
                        mock_preview = mock if len(mock) <= 80 else mock[:77] + "…"
                        tc_lines.append(f"{i}. {fn_name}({args_compact}) → {mock_preview}")
                    console.print(Panel(
                        "\n\n".join(tc_lines),
                        title="🔧 Tool Calls",
                        border_style="cyan"
                    ))
                
                console.print(Panel(
                    f"💬 Resposta\n\n{self.response_content}",
                    title="Resposta",
                    border_style="green"
                ))
                
                # Timing stats panel — métricas detalhadas
                timing_lines = []
                ts = self.last_timing_stats
                
                # --- Métricas do llama.cpp timings — ACUMULADAS do turno ---
                # ReAct multi-round: soma predicted_ms/prompt_ms de todos os
                # rounds (llama.cpp mede por request; hiatos ficam fora).
                ts = self.last_timing_stats
                turn_decode_s = self.turn_decode_ms / 1000
                turn_predicted_n = self.turn_predicted_n
                
                # --- TTFT (Time To First Token) ---
                # TTFT do TURNO: enter do usuário → primeiro token (qualquer
                # round, incluindo round-trips de tool call). Não é afetado
                # por rounds internos — é o tempo que o usuário esperou de verdade.
                if self.turn_start_time and self.turn_first_token_time:
                    ttft = self.turn_first_token_time - self.turn_start_time
                    # Cor com base na velocidade: verde < 2s, amarelo < 5s, vermelho > 5s
                    if ttft < 2.0:
                        ttft_style = "bold green"
                    elif ttft < 5.0:
                        ttft_style = "bold yellow"
                    else:
                        ttft_style = "bold red"
                    timing_lines.append(f"[bold]TTFT:[/] {ttft:.2f}s [{ttft_style}]{'●' * int(min(ttft, 10))}[/]")
                
                # --- Decode acumulado (média real do turno, hiatos fora) ---
                if turn_predicted_n and turn_decode_s > 0:
                    turn_decode_ts = turn_predicted_n / turn_decode_s
                    timing_lines.append(
                        f"[bold]Decode:[/] {turn_predicted_n} tok in {turn_decode_s:.1f}s — [bold green]{turn_decode_ts:.1f} tok/s[/]"
                        + ("  [dim](soma de rounds ReAct)[/]" if self._tool_round_depth else "")
                    )
                
                # --- Prefill acumulado (média real, todas as requests) ---
                if self.turn_prompt_ms and self.turn_prompt_n:
                    turn_prompt_s = self.turn_prompt_ms / 1000
                    turn_prompt_ts = self.turn_prompt_n / turn_prompt_s
                    timing_lines.append(
                        f"[bold]Prefill:[/] {self.turn_prompt_n} tok in {turn_prompt_s:.1f}s — {turn_prompt_ts:.1f} tok/s"
                    )
                if self.turn_cache_n:
                    timing_lines.append(f"[dim]Cached (rounds): {self.turn_cache_n} tok[/]")
                
                # Fallback: sem timings do llama.cpp, estima pelo relógio ativo
                if not ts and self.turn_active_ms > 0:
                    elapsed = self.turn_active_ms / 1000
                    resp_chars = len(self.response_content)
                    reason_chars = len(self.reasoning_content)
                    est_resp_tok = max(1, resp_chars // 4) if resp_chars else 0
                    est_reason_tok = max(1, reason_chars // 4) if reason_chars else 0
                    est_tok_s = (est_resp_tok + est_reason_tok) / elapsed if elapsed > 0.1 else 0
                    timing_lines.append(f"[bold]Decode:[/] ~{est_resp_tok + est_reason_tok} tok in {elapsed:.1f}s — ~{est_tok_s:.1f} tok/s (estimated)")
                
                # --- Info do modelo (nome, VRAM, context) ---
                model_info = self._selected_model_info
                if model_info:
                    info_parts = []
                    info_parts.append(f"[bold]Modelo:[/] {model_display}")
                    if model_info.get("size"):
                        info_parts.append(f"[bold]Size:[/] {model_info['size']}")
                    if model_info.get("vram"):
                        info_parts.append(f"[bold]VRAM:[/] {model_info['vram']}")
                    if model_info.get("context"):
                        info_parts.append(f"[bold]Ctx:[/] {model_info['context']}")
                    # Context usage se temos prompt_n
                    if ts and ts.get("prompt_n") and model_info.get("context"):
                        prompt_n_val = ts["prompt_n"]
                        # Deployed context: prefer the API's context_length (exact
                        # value from the fragment's capabilities), NOT the biggest
                        # number in the metadata text — "1K-131K (... 512K nativo)"
                        # parses to 524288 and shows the wrong ceiling (k2-horizon).
                        ctx_max = model_info.get("context_length") or parse_context_to_tokens(model_info["context"])
                        if ctx_max:
                            pct = prompt_n_val / ctx_max * 100
                            bar_len = 20
                            filled = max(1, min(bar_len, int(pct / 100 * bar_len)))
                            bar = "█" * filled + "░" * (bar_len - filled)
                            info_parts.append(f"[bold]Usage:[/] {prompt_n_val}/{ctx_max} tok [{bar}] {pct:.1f}%")
                    if model_info.get("kv_cache"):
                        info_parts.append(f"[dim]KV: {model_info['kv_cache']}[/]")
                    if info_parts:
                        timing_lines.append("")  # Separador
                        timing_lines.extend(info_parts)
                elif model_display:
                    # Fallback: sem model_info, mas mostra pelo menos o nome do modelo
                    timing_lines.append("")  # Separador
                    timing_lines.append(f"[bold]Modelo:[/] {model_display}")
                
                if timing_lines:
                    console.print(Panel(
                        "\n".join(timing_lines),
                        title="⚡ Performance",
                        border_style="blue"
                    ))
                
            except KeyboardInterrupt:
                live.stop()
                console.print("[dim]Interrompido pelo usuário[/]")
            finally:
                # Limpa frames e áudio de vídeo temporários
                if video_paths:
                    cleaned = video_frame_count + len(video_audio_paths)
                    for vpath in video_paths:
                        video_hash = hashlib.md5(vpath.encode()).hexdigest()[:8]
                        frames_dir = Path(f"/tmp/video_frames_{video_hash}")
                        if frames_dir.exists():
                            for f in frames_dir.iterdir():
                                f.unlink()
                            frames_dir.rmdir()
                    if cleaned:
                        console.print(f"[dim]🗑️  Arquivos temporários removidos ({video_frame_count} frames + {len(video_audio_paths)} áudios)[/]")


def _print_help():
    """Imprime a ajuda do testchat."""
    print("""Testchat — chat interativo com reasoning, tools e streaming

Uso:
    uv run main.py [opções]

Opções:
    -h, --help          mostra esta ajuda e sai
    --raw               prompt neutro: sem system injetado, sem tools
    --no-system         sem system injetado, mantendo as mock tools
    --system "texto"    injeta o texto como system prompt
    --template          mostra o prompt renderizado (/apply-template) após
                        selecionar o modelo (oculto por padrão)
    --no-history        histórico de prompts só na sessão
                        (não grava em ~/.rich_chat_history)
    --no-mcp            não conecta aos servidores MCP (mcp.json é
                        ignorado; só as mock tools ficam disponíveis).
                        Env equivalente: TESTCHAT_NO_MCP=1
    --duplex            modo duplex voz→voz (mic padrão, lanes de áudio)
    --duplex-tts        com --duplex: força o transporte chat+TTS (dois
                        passes) — histórico local com sliding window;
                        o realtime WS tem tools (round-trip via parse
                        cliente) mas contexto server-side

Variáveis de ambiente:
    LLAMA_SWAP_HOST     host do servidor (default: 127.0.0.1)
    LLAMA_SWAP_PORT     porta do servidor (default: 12434)
    TESTCHAT_SHOW_NONCHAT=1  mostra no picker os modelos sem chat
                     (TTS, embedding/reranker, judges de /v1/systemone)
    """)


def _duplex_lanes(data: dict) -> tuple[list, list]:
    """Divide lanes duplex em (rt_lanes, s2s_lanes).

    Critério nativo do Playground da swap (mesmo do tab Realtime):
    duplex = audio em input_modalities E output_modalities — é o que uma
    lane de voz duplex declara, e exclui ASR (out [text]) e embedding
    multimodal (out None) que features.audio catchava antes (parakeet
    cairia aqui como s2s morto). Fallback nas features da casa se a
    camada nativa não vier (swap <v269).

    Importável pra verificação sem o seletor interativo.
    """
    rt_lanes, s2s_lanes = [], []
    for model in data.get("data", []):
        mid = model.get("id", "")
        if ":" in mid or mid.endswith(("-s2s", "-tts", "-asr")):
            continue
        llamaswap = (model.get("meta") or {}).get("llamaswap") or {}
        features = llamaswap.get("features") or {}
        if features.get("embedding"):
            continue
        arch = model.get("architecture") or {}
        in_mods = arch.get("input_modalities") or []
        out_mods = arch.get("output_modalities") or []
        if in_mods or out_mods:
            duplex_ok = "audio" in in_mods and "audio" in out_mods
        else:
            duplex_ok = bool(features.get("audio")) and not features.get("embedding")
        if not duplex_ok:
            continue
        if features.get("completion"):
            rt_lanes.append(model)      # llama.cpp: realtime WS disponível
        else:
            s2s_lanes.append(model)     # audio.cpp: tasks/run s2s
    return rt_lanes, s2s_lanes


def run_duplex_session(start_model=None):
    """Modo duplex voz→voz. Dois transportes, pela lane:
      1. LLAMA.CPP (_duplex_lanes → rt — lfm3-audio/omni): sessão
         WebSocket /v1/realtime (PR #31269) persistente, conversa contínua
         no server, streaming bidirecional (protocolo do
         examples/realtime_client.py oficial).
      2. AUDIO.CPP (_duplex_lanes → s2s — lfm2.5-audio): task s2s via
         /upstream/<id>/v1/tasks/run (single-request audio→audio).
    """
    import asyncio as _asyncio
    import json as _json
    import urllib.request as _urlrequest

    try:
        response = requests.get(f"{BASE_URL}/models", timeout=5)
        data = response.json()
    except Exception as e:
        console.print(f"[red]Erro ao buscar modelos: {e}[/]")
        return

    rt_lanes, s2s_lanes = _duplex_lanes(data)
    lanes = rt_lanes + s2s_lanes
    if not lanes:
        console.print("[yellow]Nenhuma lane de áudio no fleet.[/]")
        return

    lane = None
    if start_model:
        lane = next((m for m in lanes if m["id"] == start_model), None)
    if lane is None:
        if len(lanes) == 1:
            lane = lanes[0]
        else:
            try:
                choices = [questionary.Choice(title=m.get("name", m["id"]), value=m)
                           for m in lanes]
                lane = questionary.select("Lane de áudio:", choices=choices).ask()
            except KeyboardInterrupt:
                return
            except Exception as e:
                console.print(f"[dim]Seletor indisponível ({str(e)[:60]}) — usando {lanes[0]['id']}.[/]")
                lane = lanes[0]
        if not lane:
            return

    lane_id = lane["id"]
    is_rt = lane in rt_lanes
    console.print(f"[bold cyan]🎙 Modo duplex — {lane.get('name', lane_id)}[/]")
    console.print("[dim]Fale no microfone padrão. Enter envia o turno. Ctrl+C sai.[/]")
    _duplex.print_tools_summary(active=is_rt)

    if is_rt and CLI_DUPLEX_TTS:
        # --duplex-tts: pula o realtime WS (contexto server-side, sem tools)
        _duplex.run_chat_tts_loop(lane_id)
        return

    if is_rt:
        def _rt_urls():
            """Passthrough WS da swap (v269+): /upstream/<lane>/v1/realtime.
            O passthrough sobe a lane ON DEMAND no handshake (verificado 31/10
            com probe: sem lane rodando, o request WS spawnou o modelo e
            devolveu session.created) — sem ping de 1 token, sem /running,
            sem porta dinâmica. E o tráfego passa PELA swap, então o TTL da
            lane vê atividade real da sessão."""
            root = BASE_URL[:-len("/v1")] if BASE_URL.endswith("/v1") else BASE_URL
            http_base = f"{root}/upstream/{lane_id}/v1"
            ws_url = http_base.replace("http", "ws", 1)
            return http_base, ws_url
        try:
            _asyncio.run(_duplex_realtime_loop(lane_id, _rt_urls))
            console.print("[dim]Modo duplex encerrado.[/]")
            return
        except KeyboardInterrupt:
            console.print("[dim]Modo duplex encerrado.[/]")
            return
        except Exception as e:
            console.print(f"[yellow]Realtime indisponível ({type(e).__name__}: {str(e)[:100]}).[/]")
            if lane in rt_lanes:
                _duplex.run_chat_tts_loop(lane_id)   # llama.cpp: dois passes
            else:
                run_duplex_s2s_loop(lane_id)        # audio.cpp: s2s single


async def _duplex_realtime_loop(lane_id, swap_fn):
    """Sessão WebSocket /v1/realtime persistente: uma conexão, conversa contínua.

    Protocolo idêntico ao examples/realtime_client.py do upstream (PR #31269):
    session.update com instructions interleave; pergunta = chunks PCM16 via
    input_audio_buffer.append no rate do modelo; resposta = response.output_
    text.delta + response.output_audio.delta até response.done — áudio tocado
    em pedaços no pw-play.

    swap_fn devolve (http_base, ws_url) do passthrough da swap
    (/upstream/<lane>/v1 — WS vai pra .../v1/realtime): a swap v269 sobe a
    lane on demand no handshake, então nem ping nem /running se precisa.

    Resiliência (a sessão não morre mais de primeira): a conversa vive NO
    SERVER e o realtime NÃO trunca contexto — encheu o ctx da lane, é um
    evento de erro ("the conversation does not fit in the context") e o WS
    fecha (server-realtime.cpp: fail + conn.close()). O cliente acompanha o
    orçamento estimado da conversa e REABRE a sessão limpa antes do estouro
    (e reage ao mesmo erro do server): o histórico da sessão anterior se
    perde no reset, e isso é avisado no console. Queda na horizontal (TTL da
    swap dando unload, evicção, rede) refaz o spawn e sobe a lane de
    novo. Três resets seguidos sem nenhum turno bem-sucedido encerram o modo
    duplex (evita loop infinito).
    """
    import base64 as _base64
    import wave as _wave
    import subprocess as _subprocess
    import array as _array
    import os as _os
    import asyncio as _asyncio
    from openai import AsyncOpenAI

    wav_in = "/tmp/testchat_duplex_in.wav"
    fails = 0  # resets seguidos sem nenhum turno bem-sucedido

    while True:  # sessão: a conversa (history) vive e morre com a conexão
        try:
            http_base, ws_url = swap_fn()
            client = AsyncOpenAI(base_url=http_base, api_key="none",
                                 websocket_base_url=ws_url)
            async with client.realtime.connect(model="default") as conn:
                ev = await conn.recv()
                if ev.type == "error":
                    console.print(f"[red]{ev.error.message}[/]"); return
                session_info = ev.model_dump(warnings=False)["session"]
                in_rate = (session_info["audio"]["input"]["format"]["rate"])
                await conn.session.update(session={
                    "type": "realtime",
                    # Receita oficial de spoken tool calling do LFM3 (doc Tool Use):
                    # modo interleaved + lista de tools no system prompt. O server WS
                    # nao emite eventos de tool call - o parse e' no cliente.
                    "instructions": _duplex.tools_instructions(),
                    "output_modalities": ["text", "audio"],
                })
                ev = await conn.recv()
                if ev.type == "error":
                    console.print(f"[red]{ev.error.message}[/]"); return

                turn = 0
                used_tok = 0   # orçamento estimado da CONVERSA desta sessão
                session_ok = False
                while not session_ok:  # turnos dentro desta sessão
                    turn += 1
                    console.print()
                    console.print(f"[green]🎙 Gravando... (Enter para enviar)[/] "
                                  f"[dim]sessão ~{used_tok}/{_duplex.DUPLEX_RT_CTX_BUDGET} tok[/]")
                    rec = _subprocess.Popen(["pw-record", wav_in])
                    try:
                        input()
                    except EOFError:
                        rec.terminate()
                        console.print("[dim]stdin fechado — encerrando modo duplex.[/]")
                        return
                    rec.terminate()
                    try:
                        rec.wait(timeout=5)
                    except _subprocess.TimeoutExpired:
                        rec.kill()

                    if not _os.path.exists(wav_in) or _os.path.getsize(wav_in) < 2048:
                        console.print("[yellow]Gravação vazia — fale perto do microfone.[/]")
                        continue
                    try:
                        pcm = _subprocess.run(["ffmpeg", "-v", "error", "-i", wav_in,
                                               "-ar", str(in_rate), "-ac", "1",
                                               "-f", "s16le", "-"],
                                              capture_output=True, check=True).stdout
                    except _subprocess.CalledProcessError as e:
                        console.print(f"[red]ffmpeg falhou: {e.stderr[:120]}[/]")
                        continue
                    smp = _array.array("h")
                    smp.frombytes(pcm)
                    step = in_rate // 10
                    in_secs = len(smp) / in_rate
                    console.print(f"[dim]Enviando {in_secs:.1f}s de fala...[/]")
                    in_tok = int(in_secs * _duplex.DUPLEX_AUDIO_TOK_PER_SEC)

                    # Reset DE PODA (não é falha): abriu e a conversa já não cabe.
                    # Verificação antes do envio — não jogamos o turno num server cheio.
                    if used_tok + in_tok > _duplex.DUPLEX_RT_CTX_BUDGET:
                        console.print("[yellow]Contexto da sessão cheio "
                                      f"(~{used_tok}/{_duplex.DUPLEX_RT_CTX_BUDGET} tok) — "
                                      "reabrindo sessão limpa; a conversa anterior se perde.[/]")
                        break  # reset: sai da sessão sem falha (fails=0, turno saudável)

                    async def _send():
                        for j in range(0, len(smp), step):
                            await conn.input_audio_buffer.append(
                                audio=_base64.b64encode(smp[j:j+step].tobytes()).decode())
                            await _asyncio.sleep(len(smp[j:j+step]) / in_rate)
                    sender = _asyncio.create_task(_send())
                    await sender   # input completo em chunks
                    await conn.response.create()   # turno determinístico (sem guard/cancel)
                    used_tok += in_tok

                    fatal = False
                    turn_ok = False
                    tool_rounds = 0
                    while not fatal:  # resposta (+ rodadas de tool call)
                        text_buf, audio_buf = [], []
                        done = False
                        async for ev in conn:
                            if ev.type == "response.output_text.delta":
                                text_buf.append(ev.delta)
                            elif ev.type == "response.output_audio.delta":
                                audio_buf.append(_base64.b64decode(ev.delta))
                            elif ev.type == "response.done":
                                done = True
                                u = getattr(ev, "usage", None)
                                if u is not None:
                                    used_tok += int(getattr(u, "output_tokens", 0) or 0)
                                break
                            elif ev.type == "error":
                                console.print(f"[red]ws error: {ev.error.message}[/]")
                                fatal = True
                                break
                        if not (done or fatal):
                            break  # conexão fechada sem evento (ex.: lane unload)
                        turn_ok = turn_ok or bool(done)
                        fails = 0 if turn_ok else fails
                        answer_text = "".join(text_buf)
                        shown = _duplex.strip_tool_blocks(answer_text).strip()
                        console.print(f"[bold]📝 {shown or '(tool call)'}[/]")
                        if audio_buf:
                            audio = b"".join(audio_buf)
                            out = f"/tmp/testchat_duplex_out_{turn}_{tool_rounds}.wav"
                            with _wave.open(out, "wb") as f:
                                f.setnchannels(1); f.setsampwidth(2); f.setframerate(24000)
                                f.writeframes(audio)
                            console.print(f"[dim]🔊 {len(audio)/(24000*2):.1f}s -> {out}[/]")
                            _subprocess.run(["pw-play", out])
                        if fatal:
                            break
                        # Tool round-trip: blocos de tool call no texto -> executa mock
                        # e devolve o resultado como user item (PR #31269 so aceita
                        # role user) -> nova resposta.
                        tcs = _duplex.parse_tool_calls(answer_text)
                        if tcs and tool_rounds < _duplex.DUPLEX_MAX_TOOL_ROUNDS:
                            tool_rounds += 1
                            for c in tcs:
                                console.print(f"[magenta]Tool call: {c['name']}"
                                              f"({json.dumps(c['arguments'], ensure_ascii=False)})[/]")
                            result_text = _duplex.tool_result_user_text(tcs)
                            used_tok += len(result_text) // 3
                            await conn.conversation.item.create(item={
                                "type": "message", "role": "user",
                                "content": [{"type": "input_text", "text": result_text}]})
                            await conn.response.create()
                            continue
                        if tcs:
                            console.print("[yellow]Máximo de rodadas de tool call atingido.[/]")
                        break  # resposta completa

                    if not fatal and used_tok > _duplex.DUPLEX_RT_CTX_BUDGET:
                        console.print(f"[yellow]Contexto da sessão no limite "
                                      f"(~{used_tok}/{_duplex.DUPLEX_RT_CTX_BUDGET} tok) — "
                                      "reabrindo sessão limpa; a conversa anterior se perde.[/]")
                        fatal = True  # reset preventivo (turno saudável: fails=0)
                        fails = 0
                    if fatal:
                        if not turn_ok:
                            fails += 1
                            if fails >= 3:
                                console.print("[red]Três resets seguidos sem resposta — "
                                              "encerrando o modo duplex.[/]")
                                return
                        else:
                            fails = 0
                        session_ok = True  # sai do async-with -> reconnect limpo
        except _asyncio.CancelledError:
            raise
        except KeyboardInterrupt:
            console.print("[dim]Modo duplex encerrado.[/]")
            return
        except Exception as e:
            # conexão derrubada sem evento (ex.: lane saiu da swap, rede):
            # tratar como reset de sessão, não como morte do modo duplex.
            console.print(f"[yellow]Sessão caiu ({type(e).__name__}: {str(e)[:120]}) — "
                          "reabrindo sessão limpa.[/]")
            fails += 1
            if fails >= 3:
                console.print("[red]Três quedas seguidas sem resposta — "
                              "encerrando o modo duplex.[/]")
                return


def run_duplex_s2s_loop(lane_id):
    """Fallback (audio.cpp): task s2s single-request por turno."""
    import json as _json
    import subprocess as _subprocess
    import urllib.error as _urlerror
    import urllib.request as _urlrequest
    import base64 as _base64
    import os as _os
    console.print("[dim]Transporte audio.cpp (tasks/run s2s).[/]")
    s2s_id = f"{lane_id}-s2s"
    # BASE_URL termina em /v1; /upstream é rota RAIZ da swap (sem /v1)
    swap_root = BASE_URL[: -len("/v1")] if BASE_URL.endswith("/v1") else BASE_URL
    console.print(f"[bold cyan]🎙 Modo duplex — {lane_id}[/]")
    console.print("[dim]Fale no microfone padrão. Enter envia. Ctrl+C sai.[/]")

    wav_in = "/tmp/testchat_duplex_in.wav"
    while True:
        console.print()
        console.print("[green]🎙 Gravando... (Enter para enviar)[/]")
        rec = _subprocess.Popen(["pw-record", wav_in])
        try:
            input()
        except EOFError:
            # stdin fechado (não-interativo): sai da sessão em vez de girar
            rec.terminate()
            console.print("[dim]stdin fechado — encerrando modo duplex.[/]")
            return
        rec.terminate()
        try:
            rec.wait(timeout=5)
        except _subprocess.TimeoutExpired:
            rec.kill()
        if not _os.path.exists(wav_in) or _os.path.getsize(wav_in) < 1024:
            console.print("[yellow]Gravação vazia — fale perto do microfone.[/]")
            continue
        try:
            req = _urlrequest.Request(
                f"{swap_root}/upstream/{lane_id}/v1/tasks/run",
                data=_json.dumps({"model": s2s_id,
                                  "request": {"audio": wav_in}}).encode(),
                headers={"Content-Type": "application/json"})
            t0 = time.time()
            result = _json.loads(_urlrequest.urlopen(req, timeout=600).read().decode())
            text = (result.get("text") or "").strip()
            console.print(f"[bold]📝 {text}[/] [dim]({time.time()-t0:.1f}s)[/]")
            if result.get("audio"):
                out = "/tmp/testchat_duplex_reply.wav"
                open(out, "wb").write(_base64.b64decode(result["audio"]))
                _subprocess.run(["pw-play", out])
        except _urlerror.HTTPError as e:
            console.print(f"[red]HTTP {e.code}: {e.read()[:200]}[/]")
        except KeyboardInterrupt:
            console.print("[dim]Modo duplex encerrado.[/]")
            return
        except Exception as e:
            console.print(f"[red]Erro no turno duplex: {str(e)[:200]}[/]")


def main():
    """Entry point."""
    # CLI args: --raw / --no-system / --system "text" / --template / --no-history
    global CLI_NO_SYSTEM, CLI_RAW, CLI_SYSTEM, CLI_SHOW_TEMPLATE, CLI_NO_HISTORY, CLI_DUPLEX_TTS
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        _print_help()
        sys.exit(0)
    if "--no-system" in argv:
        CLI_NO_SYSTEM = True
        argv.remove("--no-system")
    if "--raw" in argv:
        CLI_RAW = True
        CLI_NO_SYSTEM = True  # --raw implies no-system
        argv.remove("--raw")
    if "--system" in argv:
        i = argv.index("--system")
        if i + 1 < len(argv):
            CLI_SYSTEM = argv[i + 1]
            CLI_NO_SYSTEM = True  # custom system replaces built-in injection
            del argv[i:i + 2]
        else:
            print("Erro: --system requer um texto")
            sys.exit(1)
    if "--no-history" in argv:
        CLI_NO_HISTORY = True
        argv.remove("--no-history")
    if "--no-mcp" in argv:
        # consumido no import (guarda NO_MCP logo acima); aqui só remove
        # pra não cair no "Argumentos não reconhecidos"
        argv.remove("--no-mcp")
    if "--template" in argv:
        CLI_SHOW_TEMPLATE = True
        argv.remove("--template")
    if "--duplex-tts" in argv:
        CLI_DUPLEX_TTS = True
        argv.remove("--duplex-tts")
    if "--duplex" in argv:
        argv.remove("--duplex")
        if argv:
            print(f"Argumentos não reconhecidos com --duplex: {argv}")
            sys.exit(1)
        run_duplex_session()
        sys.exit(0)
    if argv:
        print(f"Argumentos não reconhecidos: {argv}")
        print("Use --help para ver as opções disponíveis.")
        sys.exit(1)
    chat = StreamingChat()
    chat.run()


if __name__ == "__main__":
    main()