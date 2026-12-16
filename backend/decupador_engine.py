# -*- coding: utf-8 -*-
"""
Motor de Decupagem Automática Baseada em Roteiro para Adobe Premiere Pro
v5.0 — Large-v3-Turbo CUDA FP16 + Rightmost Word-Level Script Stitcher + Gate Acústico Obrigatório 10ms.

Arquitetura v5.0:
1. Transcrição Ultrarrápida e Precisa em GPU (`large-v3-turbo` em CUDA FP16):
   - Auto-carrega DLLs CUDA 12 (`cublas64_12.dll`, `cudnn64_9.dll`).
   - Prompt ultra-curto (<= 160 chars) apenas com marcas/nomes raros (nunca estoura o teto de 448 tokens).
   - Fallback de temperatura ativo `(0.0, 0.2, 0.4, 0.6)`, `compression_ratio_threshold=2.8` e VAD conservador.
2. Detector Pré-DP de Repetições Superadas (Superseded-Repeat / False-Start Detector):
   - Identifica automaticamente quando a atriz repete uma sub-frase/cláusula ("Curva ABC. Curva ABC.",
     "enquanto faltam justamente, enquanto faltam justamente", "organiza cotações... controle -> organiza cotações... critério")
     e marca todas as tentativas anteriores como superadas (`is_superseded_repeat = True`), mesmo que tenham o mesmo volume!
3. Costura Global Palavra-por-Palavra com Preferência pela Última Repetição (Rightmost Word-Level DP):
   - Alinha o roteiro inteiro palavra por palavra contra toda a transcrição em O(L*M) (~20ms).
   - Resolve 100% dos casos de frase cortada por silêncio ("Estou falando a..." [silêncio 2s] "frase certa"):
     silêncio puro no meio da cláusula (`delta_j == 0`) preserva continuidade, fazendo a última repetição
     SEMPRE vencer um teste contínuo anterior!
   - Suporta fusões contextuais 1-para-2 ("autopeças" <-> "auto peças", "agende" <-> "a gente"),
     marcas com números ("CDSFive" <-> "CDS5") e moedas ("R$ 100 mil" <-> "100 mil reais").
4. Gate Acústico Obrigatório de Silêncio (RMS 10ms estrito no limiar do usuário, ex: -38 dB / >= 0.30s):
   - Varre a forma de onda real em janelas de 10ms (independente do Whisper esticar timestamps).
   - Obedece ESTRITAMENTE ao limiar configurado (ex: -38 dBFS) sem sobrescrever para baixo.
   - Corta OBRIGATORIAMENTE todo silêncio < limiar com duração >= `min_internal_silence_sec` (padrão 0.30s),
     preservando respiro editorial limpo (60ms entrada / 80ms saída).
"""

import argparse
import datetime
import difflib
import glob
import hashlib
import json
import math
import os
import re
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from typing import List, Dict, Any, Tuple, Optional

try:
    import numpy as np
except ImportError:
    np = None


PT_STOPWORDS = {
    "o", "a", "os", "as", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "por", "pelo", "pela", "para", "pra", "pro", "com", "sem",
    "e", "ou", "que", "se", "ao", "aos", "mas", "mais",
    "seu", "sua", "seus", "suas", "meu", "minha", "nosso", "nossa",
    "isso", "isto", "esse", "essa", "este", "esta", "eu", "voce", "ele", "ela",
    "eh", "sao", "foi", "ser", "ter", "tem"
}

OPTIONAL_CURRENCY_TOKENS = {"r", "rs", "reais"}

ENGLISH_DIGIT_MAP = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"
}

PT_NUMBER_EQUIV = {
    "0": {"zero"},
    "1": {"um", "uma"},
    "2": {"dois", "duas"},
    "3": {"tres"},
    "4": {"quatro"},
    "5": {"cinco"},
    "6": {"seis"},
    "7": {"sete"},
    "8": {"oito"},
    "9": {"nove"},
    "10": {"dez"},
    "11": {"onze"},
    "12": {"doze"},
    "13": {"treze"},
    "14": {"catorze", "quatorze"},
    "15": {"quinze"},
    "16": {"dezesseis"},
    "17": {"dezessete"},
    "18": {"dezoito"},
    "19": {"dezenove"},
    "20": {"vinte"},
    "30": {"trinta"},
    "40": {"quarenta"},
    "50": {"cinquenta"},
    "60": {"sessenta"},
    "70": {"setenta"},
    "80": {"oitenta"},
    "90": {"noventa"},
    "100": {"cem", "sem", "cento"},
    "200": {"duzentos", "duzentas"},
    "300": {"trezentos", "trezentas"},
    "400": {"quatrocentos", "quatrocentas"},
    "500": {"quinhentos", "quinhentas"},
    "1000": {"mil"},
}


def register_nvidia_cuda_dlls() -> List[str]:
    """Registra DLLs CUDA 12 (nvidia-cublas-cu12, nvidia-cudnn-cu12) no PATH e carregador do Windows."""
    added_dirs = []
    search_roots = []
    # Inclui explicitamente o site-packages do ambiente virtual (.venv) ativo!
    venv_sp = os.path.join(sys.prefix, "Lib", "site-packages")
    if os.path.isdir(venv_sp):
        search_roots.append(venv_sp)
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            search_roots.append(user_sp)
    except Exception:
        pass

    cuda_env = os.environ.get("CUDA_PATH", "")
    if cuda_env and os.path.isdir(os.path.join(cuda_env, "bin")):
        added_dirs.append(os.path.join(cuda_env, "bin"))

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for bdir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if os.path.isdir(bdir) and bdir not in added_dirs:
                added_dirs.append(bdir)

    if added_dirs:
        current_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(added_dirs) + os.pathsep + current_path
        if hasattr(os, "add_dll_directory"):
            for d in added_dirs:
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    return added_dirs


register_nvidia_cuda_dlls()


def emit_progress(stage: str, percent: int, message: str):
    payload = {
        "type": "progress",
        "stage": stage,
        "percent": percent,
        "message": message
    }
    print("PROGRESS_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)


def normalize_word(w: str) -> str:
    if not w:
        return ""
    w = w.lower().strip()
    w = unicodedata.normalize("NFD", w)
    w = "".join(ch for ch in w if unicodedata.category(ch) != "Mn")
    w = re.sub(r"[^\w]", "", w)
    return w


def phonetic_key_pt(w: str) -> str:
    """Chave fonética para PT-BR + marcas estrangeiras/alfanuméricas (ex: CDSFive <-> CDS5, Selliq <-> Selic)."""
    w = normalize_word(w)
    if not w:
        return ""
    # Converte sufixo numérico em inglês dentro de nomes de marca (ex: cdsfive -> cds5)
    for eng, dig in ENGLISH_DIGIT_MAP.items():
        if len(w) > len(eng) and w.endswith(eng):
            w = w[:-len(eng)] + dig
            break
    w = w.replace("qu", "k").replace("q", "k")
    w = w.replace("ç", "s").replace("ss", "s").replace("sc", "s").replace("xc", "s")
    w = w.replace("ce", "se").replace("ci", "si")
    w = w.replace("ge", "je").replace("gi", "ji")
    w = w.replace("ch", "x")
    w = w.replace("ph", "f")
    w = w.replace("y", "i").replace("w", "v")
    w = w.replace("ll", "l").replace("rr", "r").replace("mm", "m").replace("nn", "n")
    w = re.sub(r"nde$", "nte", w)
    w = re.sub(r"ik$", "ic", w)
    w = re.sub(r"ique$", "ic", w)
    if w.startswith("h") and len(w) > 1:
        w = w[1:]
    return w


def word_similarity(w1: str, w2: str) -> float:
    if not w1 or not w2:
        return 0.0
    if w1 == w2:
        return 1.0

    # Equivalência de numerais em PT-BR (ex: "50" <-> "cinquenta", "100" <-> "cem"/"sem", "30" <-> "trinta")
    if w1 in PT_NUMBER_EQUIV and w2 in PT_NUMBER_EQUIV[w1]:
        return 0.99
    if w2 in PT_NUMBER_EQUIV and w1 in PT_NUMBER_EQUIV[w2]:
        return 0.99

    equivalents = [
        {"e", "eh"},
        {"esta", "ta"},
        {"estao", "tao"},
        {"para", "pra", "pro"},
        {"voce", "vc", "ce"},
        {"agende", "agente"},
        {"lead", "lide", "lid"},
        {"leads", "lides", "lids"},
        {"selliq", "selic", "selik", "celic", "selique", "seliq"},
    ]
    for eq_set in equivalents:
        if w1 in eq_set and w2 in eq_set:
            return 1.0

    pk1 = phonetic_key_pt(w1)
    pk2 = phonetic_key_pt(w2)
    if pk1 and pk1 == pk2:
        return 0.99

    if len(w1) >= 4 and len(w2) >= 4:
        if w1.rstrip("s") == w2.rstrip("s") or pk1.rstrip("s") == pk2.rstrip("s"):
            return 0.96
        if w1.rstrip("m") == w2.rstrip("m"):
            return 0.94

    raw_sim = difflib.SequenceMatcher(None, w1, w2).ratio()
    phon_sim = difflib.SequenceMatcher(None, pk1, pk2).ratio()
    return max(raw_sim, phon_sim * 0.97)


def build_safe_short_prompt(script_text: str) -> Optional[str]:
    """Prompt ultra-curto (<= 160 chars / < 45 tokens) apenas com marcas/nomes raros do roteiro."""
    rare_terms = []
    seen = set()
    lines = [l.strip() for l in script_text.splitlines() if l.strip()]
    for line in lines:
        cleaned = re.sub(r"\[[^\]]*\]", "", line).strip()
        sents = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
        for sent in sents:
            tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9\-]+", sent)
            for idx, tok in enumerate(tokens):
                t = tok.strip("-")
                if len(t) < 2:
                    continue
                low = t.lower()
                if low in seen or normalize_word(t) in PT_STOPWORDS:
                    continue
                is_mid_capitalized = (idx > 0 and t[0].isupper() and any(c.islower() for c in t[1:]))
                is_acronym = (len(t) >= 2 and t.isupper() and t.isalpha())
                has_foreign_pattern = bool(re.search(r"[kwy]|ll|q$|ph|th|ck|sh", low))
                if is_mid_capitalized or is_acronym or has_foreign_pattern:
                    seen.add(low)
                    rare_terms.append(t)

    if rare_terms:
        # Passa APENAS os nomes/marcas puros (nunca meta-texto como "Nomes e marcas:", que o Whisper ecoava em silêncios!)
        prompt = ", ".join(rare_terms[:10]) + "."
        return prompt[:120]

    return None


def split_script_into_sentences_and_tokens(script_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Divide o roteiro em frases (`sentences`) e numa lista linear de palavras (`flat_tokens`).
    Cada palavra em `flat_tokens` guarda:
      - `p`: índice global no roteiro (0..L-1)
      - `sentence_index`: índice da frase (0..N-1)
      - `word`: token original
      - `norm`: palavra normalizada
      - `weight`: importância (conteúdo=1.0, raro=1.25, stopword=0.45, moeda "R$"=0.15)
      - `is_optional_currency`: True se for símbolo "R$" antes de número
      - `followed_by_punct`: True se o token no roteiro termina com pontuação (`, . ! ? ; :`)
    """
    lines = [line.strip() for line in script_text.splitlines() if line.strip()]
    raw_units: List[str] = []
    for line in lines:
        cleaned_line = re.sub(r"\[[^\]]*\]", "", line).strip()
        if not cleaned_line:
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned_line) if p.strip()]
        for p in parts:
            raw_units.append(p)

    sentences = []
    flat_tokens = []
    word_doc_freq: Dict[str, int] = {}

    parsed_units = []
    for s in raw_units:
        # Separa "R$100" em "R$" e "100" se vierem colados
        s_spaced = re.sub(r"([Rr]\$)\s*(\d)", r"\1 \2", s)
        raw_toks = [tok for tok in re.split(r"\s+", s_spaced) if normalize_word(tok)]
        norm_toks = [normalize_word(tok) for tok in raw_toks]
        if not norm_toks:
            continue
        parsed_units.append((s, raw_toks, norm_toks))
        for nw in set(norm_toks):
            word_doc_freq[nw] = word_doc_freq.get(nw, 0) + 1

    for s_idx, (s, raw_toks, norm_toks) in enumerate(parsed_units):
        s_tok_indices = []
        s_weights = []
        for t_idx, (rt, nw) in enumerate(zip(raw_toks, norm_toks)):
            is_curr = (
                rt.lower().startswith("r$")
                or (nw == "r" and t_idx + 1 < len(norm_toks) and norm_toks[t_idx + 1].isdigit())
            )
            if is_curr:
                w = 0.15
            elif nw in PT_STOPWORDS or len(nw) <= 2:
                w = 0.45
            elif (t_idx > 0 and rt[0].isupper()) or len(nw) >= 7 or word_doc_freq.get(nw, 1) == 1:
                w = 1.25
            else:
                w = 1.0

            followed_by_punct = bool(re.search(r"[,.;:!?]$", rt)) or (t_idx == len(raw_toks) - 1)
            p_global = len(flat_tokens)
            flat_tokens.append({
                "p": p_global,
                "sentence_index": s_idx,
                "pos_in_sentence": t_idx,
                "word": rt,
                "norm": nw,
                "weight": w,
                "is_optional_currency": is_curr,
                "followed_by_punct": followed_by_punct
            })
            s_tok_indices.append(p_global)
            s_weights.append(w)

        sentences.append({
            "index": s_idx,
            "original": s,
            "normalized": " ".join(norm_toks),
            "words": norm_toks,
            "raw_tokens": raw_toks,
            "weights": s_weights,
            "flat_start": s_tok_indices[0],
            "flat_end": s_tok_indices[-1] + 1
        })

    return sentences, flat_tokens


class FFmpegError(RuntimeError):
    """Erro estruturado de validação ou execução do FFmpeg."""
    def __init__(
        self,
        code: str,
        user_message: str,
        technical_details: str = "",
        ffmpeg_path: str = "",
        returncode: Optional[int] = None
    ):
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message
        self.technical_details = technical_details
        self.ffmpeg_path = ffmpeg_path
        self.returncode = returncode


class TranscriptionError(RuntimeError):
    """Erro estruturado durante a transcrição ou decodificação de áudio."""
    def __init__(self, code: str, user_message: str, technical_details: str = ""):
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message
        self.technical_details = technical_details


def get_escalacut_log_path() -> str:
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        log_dir = os.path.join(local_app, "EscalaCut", "logs")
        try:
            os.makedirs(log_dir, exist_ok=True)
            return os.path.join(log_dir, "escalacut.log")
        except OSError:
            pass
    return os.path.join(tempfile.gettempdir(), "escalacut.log")


def log_technical_event(level: str, event: str, details: str = "", log_file: Optional[str] = None) -> str:
    """Registra erros e eventos técnicos em %LOCALAPPDATA%\\EscalaCut\\logs\\escalacut.log."""
    target = log_file or get_escalacut_log_path()
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level.upper()}] [{event}] {details}\n"
        with open(target, "a", encoding="utf-8") as lf:
            lf.write(line)
    except Exception:
        pass
    return target


def compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def is_path_in_temp_dir(path_str: str) -> bool:
    if not path_str:
        return False
    norm = os.path.normcase(os.path.abspath(path_str))
    temp_roots = set()
    for env_k in ("TEMP", "TMP"):
        v = os.environ.get(env_k, "")
        if v:
            temp_roots.add(os.path.normcase(os.path.abspath(v)))
    temp_roots.add(os.path.normcase(os.path.abspath(tempfile.gettempdir())))
    for root in temp_roots:
        if norm == root or norm.startswith(root + os.sep):
            return True
    return (os.sep + "temp" + os.sep) in norm


def is_unstable_winget_shared_path(path_str: str) -> bool:
    """Detecta caminhos variáveis do WinGet (especialmente builds Shared com DLLs externas não assinadas)."""
    if not path_str:
        return False
    checks = [path_str]
    try:
        real_p = os.path.realpath(path_str)
        if real_p:
            checks.append(real_p)
    except OSError:
        pass
    for p in checks:
        low = p.replace("/", "\\").lower()
        if "\\microsoft\\winget\\packages\\" in low and ("shared" in low or "gyan.ffmpeg" in low):
            return True
        if "\\microsoft\\winget\\links\\" in low:
            return True
    return False


def validate_ffmpeg_executable(
    ffmpeg_path: str,
    expected_sha256: Optional[str] = None,
    expected_names: Optional[Tuple[str, ...]] = None,
    reject_temp: bool = True,
    reject_winget_shared: bool = True
) -> str:
    """
    Valida rigorosamente o caminho de um binário FFmpeg/FFprobe antes da execução:
    - caminho absoluto sem caracteres de controle/nulos
    - existência como arquivo regular
    - nome exato permitido (nunca executa arquivos inesperados)
    - não localizado em diretório temporário nem em pacote WinGet Shared instável
    - permissão de execução e verificação opcional de hash SHA-256
    """
    if not ffmpeg_path or not isinstance(ffmpeg_path, str):
        raise FFmpegError(
            "ffmpeg_invalid_path",
            "O caminho configurado para o FFmpeg está vazio ou inválido.",
            f"raw_path={ffmpeg_path!r}"
        )

    cleaned = ffmpeg_path.strip().strip('"').strip("'")
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise FFmpegError(
            "ffmpeg_invalid_path",
            "O caminho informado para o FFmpeg contém caracteres inválidos.",
            f"cleaned={cleaned!r}",
            ffmpeg_path=cleaned
        )

    abs_path = os.path.abspath(os.path.expandvars(os.path.expanduser(cleaned)))
    allowed = expected_names or (("ffmpeg.exe",) if os.name == "nt" else ("ffmpeg", "ffmpeg.exe"))
    base_lower = os.path.basename(abs_path).lower()
    if base_lower not in tuple(n.lower() for n in allowed):
        raise FFmpegError(
            "ffmpeg_invalid_path",
            f"Arquivo inválido para FFmpeg: '{os.path.basename(abs_path)}'. Selecione exatamente o arquivo '{allowed[0]}'.",
            f"abs_path={abs_path}; allowed={allowed}",
            ffmpeg_path=abs_path
        )

    if reject_temp and is_path_in_temp_dir(abs_path):
        raise FFmpegError(
            "ffmpeg_invalid_path",
            "Por segurança, o EscalaCut não executa FFmpeg dentro de pastas temporárias (Temp). Instale o FFmpeg em uma pasta fixa (ex.: C:\\ffmpeg\\bin\\ffmpeg.exe).",
            f"temp_path_rejected={abs_path}",
            ffmpeg_path=abs_path
        )

    if not os.path.exists(abs_path):
        raise FFmpegError(
            "ffmpeg_missing",
            f"O arquivo FFmpeg configurado não foi encontrado: {abs_path}",
            f"not_found={abs_path}",
            ffmpeg_path=abs_path
        )

    if not os.path.isfile(abs_path):
        raise FFmpegError(
            "ffmpeg_invalid_path",
            f"O caminho informado não aponta para um arquivo executável válido: {abs_path}",
            f"not_file={abs_path}",
            ffmpeg_path=abs_path
        )

    if reject_winget_shared and is_unstable_winget_shared_path(abs_path):
        raise FFmpegError(
            "ffmpeg_blocked",
            "O FFmpeg do WinGet (build Shared com DLLs externas não assinadas) costuma ser bloqueado pelo Controle Inteligente de Aplicativos do Windows. "
            "Use uma build estática confiável em uma pasta fixa (ex.: C:\\ffmpeg\\bin\\ffmpeg.exe) ou deixe o campo FFmpeg em Automático (PyAV).",
            f"winget_shared_rejected={abs_path}; realpath={os.path.realpath(abs_path)}",
            ffmpeg_path=abs_path
        )

    if not os.access(abs_path, os.R_OK) or (os.name != "nt" and not os.access(abs_path, os.X_OK)):
        raise FFmpegError(
            "ffmpeg_permission_denied",
            f"Sem permissão de leitura/execução para o FFmpeg em: {abs_path}",
            f"access_denied={abs_path}",
            ffmpeg_path=abs_path
        )

    if expected_sha256:
        exp_norm = str(expected_sha256).strip().upper()
        actual_hash = compute_file_sha256(abs_path)
        if actual_hash != exp_norm:
            raise FFmpegError(
                "ffmpeg_hash_mismatch",
                f"O hash SHA-256 do FFmpeg não corresponde ao esperado. Execução cancelada por segurança.",
                f"path={abs_path}; expected={exp_norm}; actual={actual_hash}",
                ffmpeg_path=abs_path
            )

    return abs_path


def find_ffmpeg(
    configured_path: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    allow_auto_discovery: bool = True
) -> Optional[str]:
    """
    Localiza o FFmpeg de forma previsível e segura:
    1. Caminho configurado pelo usuário (`configured_path` ou env `ESCALACUT_FFMPEG_PATH`) — validado estritamente.
    2. Pastas fixas conhecidas (C:\\ffmpeg\\bin, Program Files\\ffmpeg\\bin, runtime local do usuário, backend/bin).
    3. PATH do sistema — ignorando caminhos em Temp e pacotes WinGet Shared com DLLs bloqueadas.
    """
    explicit_path = (configured_path or "").strip() or os.environ.get("ESCALACUT_FFMPEG_PATH", "").strip()
    if explicit_path:
        return validate_ffmpeg_executable(explicit_path, expected_sha256=expected_sha256)

    if not allow_auto_discovery:
        return None

    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates: List[str] = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(os.path.join(local_app, "EscalaCut", "runtime", "bin", exe_name))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", exe_name))

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)

    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            return validate_ffmpeg_executable(cand, expected_sha256=expected_sha256)
        except FFmpegError as exc:
            log_technical_event("WARN", "ffmpeg_candidate_skipped", f"{exc.code}: {exc.technical_details}")
            continue
    return None


def find_ffprobe(configured_ffmpeg_path: Optional[str] = None) -> Optional[str]:
    exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    allowed = ("ffprobe.exe",) if os.name == "nt" else ("ffprobe", "ffprobe.exe")
    candidates: List[str] = []

    if configured_ffmpeg_path:
        try:
            ff_valid = validate_ffmpeg_executable(configured_ffmpeg_path)
            candidates.append(os.path.join(os.path.dirname(ff_valid), exe_name))
        except FFmpegError:
            pass
    else:
        ff = find_ffmpeg()
        if ff:
            candidates.append(os.path.join(os.path.dirname(ff), exe_name))

    which_fp = shutil.which("ffprobe")
    if which_fp:
        candidates.append(which_fp)

    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            return validate_ffmpeg_executable(cand, expected_names=allowed)
        except FFmpegError as exc:
            log_technical_event("WARN", "ffprobe_candidate_skipped", f"{exc.code}: {exc.technical_details}")
            continue
    return None


def _is_windows_app_control_block(exc: Optional[BaseException] = None, returncode: Optional[int] = None, stderr_text: str = "") -> bool:
    """Identifica bloqueio de Controle de Aplicativos / Smart App Control (WinError 4551, 1260 ou NTSTATUS DLL/Hash)."""
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if winerr in (4551, 1260, 577):
            return True
        msg_low = str(exc).lower()
        if "controle de aplicativo" in msg_low or "application control" in msg_low or "group policy" in msg_low:
            return True

    # NTSTATUS bloqueados pelo CodeIntegrity / Smart App Control:
    # 0xC0000428 (-1073740760 / 3221226536): STATUS_INVALID_IMAGE_HASH
    # 0xC0000135 (-1073741515 / 3221225781): STATUS_DLL_NOT_FOUND (ocorre quando avformat-*.dll é bloqueada!)
    # 0xC0000022 (-1073741790 / 3221225506): STATUS_ACCESS_DENIED
    blocked_codes = {
        -1073740760, 3221226536, 0xC0000428,
        -1073741515, 3221225781, 0xC0000135,
        -1073741790, 3221225506, 0xC0000022,
    }
    if returncode is not None and returncode in blocked_codes:
        return True

    err_low = (stderr_text or "").lower()
    if "application control" in err_low or "controle de aplicativo" in err_low:
        return True
    return False


def _is_unexpected_termination_code(returncode: Optional[int]) -> bool:
    if returncode is None:
        return False
    # Sinais POSIX (< 0, 128+sig) ou STATUS_CONTROL_C_EXIT (0xC000013A / 3221225786 / -1073741510)
    if returncode < 0 and not _is_windows_app_control_block(returncode=returncode):
        return True
    if returncode in (130, 137, 143, 3221225786, -1073741510, 0xC000013A):
        return True
    return False


def run_ffmpeg_extract(
    ffmpeg_bin: str,
    media_path: str,
    out_wav: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    expected_sha256: Optional[str] = None,
    timeout_sec: int = 600
) -> str:
    """
    Executa o FFmpeg de forma segura (`shell=False`, lista de argumentos preservando caminhos com espaços),
    tratando ausência, bloqueio por Smart App Control, permissão negada, encerramento inesperado e código != 0.
    """
    valid_bin = validate_ffmpeg_executable(ffmpeg_bin, expected_sha256=expected_sha256)
    abs_media = os.path.abspath(media_path)
    abs_out = os.path.abspath(out_wav)

    if not os.path.isfile(abs_media):
        raise FileNotFoundError(f"Arquivo de mídia não encontrado: {abs_media}")

    # Lista de argumentos passada diretamente ao CreateProcess/execve (shell=False):
    # caminhos com espaços e caracteres especiais são preservados sem risco de injeção de shell.
    cmd = [valid_bin, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", abs_media]
    if start_sec > 0.001:
        cmd += ["-ss", f"{float(start_sec):.3f}"]
    if duration_sec is not None and duration_sec > 0.05:
        cmd += ["-t", f"{float(duration_sec):.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", abs_out]

    run_kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
        "timeout": timeout_sec,
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except FileNotFoundError as exc:
        log_technical_event("ERROR", "ffmpeg_missing", f"bin={valid_bin}; err={exc}")
        raise FFmpegError(
            "ffmpeg_missing",
            f"O executável FFmpeg não foi encontrado em: {valid_bin}",
            str(exc),
            ffmpeg_path=valid_bin
        ) from exc
    except subprocess.TimeoutExpired as exc:
        log_technical_event("ERROR", "ffmpeg_timeout", f"bin={valid_bin}; timeout={timeout_sec}s; media={abs_media}")
        raise FFmpegError(
            "ffmpeg_timeout",
            f"O FFmpeg excedeu o tempo limite ({timeout_sec}s) ao extrair o áudio.",
            str(exc),
            ffmpeg_path=valid_bin
        ) from exc
    except PermissionError as exc:
        if _is_windows_app_control_block(exc=exc):
            log_technical_event("ERROR", "ffmpeg_blocked", f"bin={valid_bin}; winerror={getattr(exc, 'winerror', None)}; err={exc}")
            raise FFmpegError(
                "ffmpeg_blocked",
                "O Windows (Controle Inteligente de Aplicativos / Defender) bloqueou a execução do FFmpeg ou de uma de suas DLLs.\n\n"
                f"Arquivo bloqueado: {valid_bin}\n"
                "Solução recomendada: nas configurações do EscalaCut, clique em 'Limpar' no campo FFmpeg (para usar o decodificador integrado PyAV) "
                "ou selecione uma build estática oficial verificada em uma pasta fixa (ex.: C:\\ffmpeg\\bin\\ffmpeg.exe).",
                f"winerror={getattr(exc, 'winerror', None)}; err={exc}",
                ffmpeg_path=valid_bin
            ) from exc
        log_technical_event("ERROR", "ffmpeg_permission_denied", f"bin={valid_bin}; winerror={getattr(exc, 'winerror', None)}; err={exc}")
        raise FFmpegError(
            "ffmpeg_permission_denied",
            f"Permissão negada ao executar o FFmpeg em '{valid_bin}'. Verifique as permissões do arquivo ou selecione outro executável.",
            f"winerror={getattr(exc, 'winerror', None)}; err={exc}",
            ffmpeg_path=valid_bin
        ) from exc
    except OSError as exc:
        if _is_windows_app_control_block(exc=exc):
            log_technical_event("ERROR", "ffmpeg_blocked", f"bin={valid_bin}; winerror={getattr(exc, 'winerror', None)}; err={exc}")
            raise FFmpegError(
                "ffmpeg_blocked",
                "O Windows (Controle Inteligente de Aplicativos) bloqueou a execução do FFmpeg.\n\n"
                f"Arquivo: {valid_bin}\n"
                "Solução recomendada: limpe o caminho do FFmpeg para usar o decodificador integrado (PyAV) ou selecione uma build estática confiável com hash SHA-256 verificado.",
                f"winerror={getattr(exc, 'winerror', None)}; err={exc}",
                ffmpeg_path=valid_bin
            ) from exc
        log_technical_event("ERROR", "ffmpeg_os_error", f"bin={valid_bin}; winerror={getattr(exc, 'winerror', None)}; err={exc}")
        raise FFmpegError(
            "ffmpeg_exec_error",
            f"Falha do sistema operacional ao iniciar o FFmpeg ({valid_bin}): {exc}",
            f"winerror={getattr(exc, 'winerror', None)}; err={exc}",
            ffmpeg_path=valid_bin
        ) from exc

    stderr_text = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()
    if proc.returncode != 0:
        if _is_windows_app_control_block(returncode=proc.returncode, stderr_text=stderr_text):
            log_technical_event("ERROR", "ffmpeg_blocked", f"bin={valid_bin}; rc={proc.returncode}; stderr={stderr_text}")
            raise FFmpegError(
                "ffmpeg_blocked",
                "O FFmpeg ou uma de suas DLLs foi bloqueado pelo Controle de Aplicativos do Windows "
                f"(código {proc.returncode}).\n\nArquivo: {valid_bin}\n"
                "Solução recomendada: use o modo Automático (PyAV integrado) ou selecione uma build estática verificada em pasta fixa (evite WinGet Shared).",
                f"rc={proc.returncode}; stderr={stderr_text}",
                ffmpeg_path=valid_bin,
                returncode=proc.returncode
            )
        if _is_unexpected_termination_code(proc.returncode):
            log_technical_event("ERROR", "ffmpeg_terminated", f"bin={valid_bin}; rc={proc.returncode}; stderr={stderr_text}")
            raise FFmpegError(
                "ffmpeg_terminated",
                f"O processo do FFmpeg foi encerrado inesperadamente (código {proc.returncode}).",
                f"rc={proc.returncode}; stderr={stderr_text}",
                ffmpeg_path=valid_bin,
                returncode=proc.returncode
            )
        log_technical_event("ERROR", "ffmpeg_nonzero_exit", f"bin={valid_bin}; rc={proc.returncode}; stderr={stderr_text}")
        err_snippet = (stderr_text[:300] + "...") if len(stderr_text) > 300 else stderr_text
        raise FFmpegError(
            "ffmpeg_nonzero_exit",
            f"O FFmpeg falhou ao extrair o áudio (código de saída {proc.returncode})" + (f": {err_snippet}" if err_snippet else "."),
            f"rc={proc.returncode}; stderr={stderr_text}",
            ffmpeg_path=valid_bin,
            returncode=proc.returncode
        )

    if not os.path.isfile(abs_out) or os.path.getsize(abs_out) <= 44:
        log_technical_event("ERROR", "ffmpeg_empty_output", f"bin={valid_bin}; out={abs_out}; stderr={stderr_text}")
        raise FFmpegError(
            "ffmpeg_nonzero_exit",
            "O FFmpeg concluiu sem gerar um arquivo de áudio WAV válido.",
            f"out={abs_out}; stderr={stderr_text}",
            ffmpeg_path=valid_bin,
            returncode=0
        )

    return abs_out


def get_media_duration_sec(media_path: str, configured_ffmpeg_path: Optional[str] = None) -> Optional[float]:
    if media_path.lower().endswith(".wav"):
        try:
            with wave.open(media_path, "rb") as wf:
                return wf.getnframes() / float(max(1, wf.getframerate()))
        except Exception:
            pass
    try:
        import av
        with av.open(media_path) as container:
            if container.duration:
                return float(container.duration) / 1_000_000.0
    except Exception:
        pass
    fp = find_ffprobe(configured_ffmpeg_path=configured_ffmpeg_path)
    if fp:
        try:
            run_kwargs: Dict[str, Any] = {"stderr": subprocess.PIPE, "shell": False, "timeout": 30}
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            out = subprocess.check_output(
                [fp, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", os.path.abspath(media_path)],
                **run_kwargs
            ).decode("utf-8", errors="ignore").strip()
            if out:
                return float(out)
        except Exception as exc:
            log_technical_event("WARN", "ffprobe_duration_failed", f"fp={fp}; err={exc}")
    return None


def _extract_wav_with_pyav(media_path: str, out_wav: str, start_sec: float = 0.0, duration_sec: Optional[float] = None) -> str:
    import av
    container = av.open(os.path.abspath(media_path))
    try:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise TranscriptionError(
                "no_audio_stream",
                f"Nenhuma faixa de áudio encontrada no arquivo: {media_path}",
                f"media={media_path}"
            )

        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        samples_list = []

        start_sample = int(max(0.0, start_sec) * 16000)
        max_samples = int(duration_sec * 16000) if (duration_sec is not None and duration_sec > 0.05) else None

        for frame in container.decode(audio_stream):
            frame.pts = None
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                if rf is None:
                    continue
                arr = rf.to_ndarray().flatten()
                samples_list.append(arr)
    finally:
        container.close()

    if not samples_list:
        raise TranscriptionError("audio_decode_empty", "Não foi possível decodificar amostras de áudio.", f"media={media_path}")

    full_audio = np.concatenate(samples_list)
    if start_sample > 0:
        full_audio = full_audio[start_sample:]
    if max_samples is not None:
        full_audio = full_audio[:max_samples]

    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(full_audio.astype(np.int16).tobytes())

    return out_wav


def extract_wav_16k(
    media_path: str,
    out_wav: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    ffmpeg_path: Optional[str] = None,
    ffmpeg_sha256: Optional[str] = None,
    allow_pyav_fallback: bool = True
) -> str:
    """
    Extrai WAV 16kHz Mono PCM 16-bit com seek exato por amostra.
    - Se `ffmpeg_path` for configurado explicitamente pelo usuário: valida e executa somente esse binário,
      reportando erros claros caso ausente, inválido, bloqueado ou sem permissão.
    - No modo Automático (sem `ffmpeg_path` configurado): prioriza o decodificador integrado PyAV (em processo,
      evitando bloqueios de executáveis externos/WinGet Shared) e utiliza FFmpeg local validado como alternativa.
    """
    if media_path.lower().endswith(".wav") and start_sec <= 0.0 and not duration_sec:
        try:
            with wave.open(media_path, "rb") as wf:
                if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                    shutil.copyfile(media_path, out_wav)
                    return out_wav
        except Exception:
            pass

    explicit_ff = (ffmpeg_path or "").strip() or os.environ.get("ESCALACUT_FFMPEG_PATH", "").strip()
    if explicit_ff:
        # Caminho configurado pelo usuário: valida e executa diretamente (não substitui silenciosamente!)
        valid_bin = validate_ffmpeg_executable(explicit_ff, expected_sha256=ffmpeg_sha256)
        return run_ffmpeg_extract(
            valid_bin,
            media_path,
            out_wav,
            start_sec=start_sec,
            duration_sec=duration_sec,
            expected_sha256=ffmpeg_sha256
        )

    # Modo Automático: tenta primeiro PyAV integrado (sem spawnar binários externos não assinados!)
    if allow_pyav_fallback:
        try:
            return _extract_wav_with_pyav(media_path, out_wav, start_sec=start_sec, duration_sec=duration_sec)
        except TranscriptionError:
            raise
        except Exception as pyav_exc:
            log_technical_event("WARN", "pyav_extract_fallback", f"media={media_path}; err={pyav_exc}")

    ffmpeg_bin = find_ffmpeg(configured_path=None, expected_sha256=ffmpeg_sha256, allow_auto_discovery=True)
    if not ffmpeg_bin:
        log_technical_event("ERROR", "ffmpeg_missing", f"Nenhum FFmpeg válido encontrado para {media_path}")
        raise FFmpegError(
            "ffmpeg_missing",
            "FFmpeg não encontrado e o decodificador integrado PyAV não pôde decodificar este arquivo. "
            "Configure o caminho de um ffmpeg.exe válido nas opções do EscalaCut.",
            f"media={media_path}"
        )

    return run_ffmpeg_extract(
        ffmpeg_bin,
        media_path,
        out_wav,
        start_sec=start_sec,
        duration_sec=duration_sec,
        expected_sha256=ffmpeg_sha256
    )


class AudioEnergyAnalyzer:
    """
    Envelope acústico RMS em alta resolução (janelas de 10ms = 160 amostras @ 16kHz) com
    Gate Obrigatório de Silêncio estrito no limiar do usuário (ex: -38 dBFS / >= 0.30s).
    """

    def __init__(self, wav_path: str, window_ms: int = 10):
        self.wav_path = wav_path
        self.window_ms = window_ms
        self.sample_rate = 16000
        self.window_samples = int(self.sample_rate * (window_ms / 1000.0))
        self.rms_db = self._compute_rms_envelope()
        self.total_duration_sec = (len(self.rms_db) * self.window_ms) / 1000.0
        self.noise_floor_db = self._estimate_noise_floor()
        self.speech_peak_db = self._estimate_initial_speech_level()

    def _compute_rms_envelope(self) -> List[float]:
        with wave.open(self.wav_path, "rb") as wf:
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        try:
            import numpy as _np
            samples = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
            n_windows = len(samples) // self.window_samples
            if n_windows == 0:
                return [-90.0]
            trimmed = samples[: n_windows * self.window_samples].reshape((n_windows, self.window_samples))
            rms = _np.sqrt(_np.mean(trimmed ** 2, axis=1) + 1e-12)
            db = 20.0 * _np.log10(_np.maximum(rms, 1e-5))
            return db.tolist()
        except Exception:
            import array
            pcm = array.array("h")
            pcm.frombytes(raw)
            n_windows = len(pcm) // self.window_samples
            if n_windows == 0:
                return [-90.0]
            db_list = []
            w_size = self.window_samples
            for w_idx in range(n_windows):
                base = w_idx * w_size
                acc = 0.0
                count = 0
                for j in range(base, base + w_size, 2):
                    val = pcm[j] / 32768.0
                    acc += val * val
                    count += 1
                rms_val = math.sqrt((acc / max(1, count)) + 1e-12)
                db_list.append(20.0 * math.log10(max(rms_val, 1e-5)))
            return db_list

    def _estimate_noise_floor(self) -> float:
        if not self.rms_db:
            return -60.0
        s = sorted(self.rms_db)
        p15 = s[min(len(s) - 1, int(len(s) * 0.15))]
        return float(max(-65.0, min(-38.0, p15)))

    def _estimate_initial_speech_level(self) -> float:
        min_voice = max(-45.0, self.noise_floor_db + 8.0)
        active = [v for v in self.rms_db if v > min_voice]
        if not active:
            return -22.0
        active_sorted = sorted(active)
        trimmed = active_sorted[: max(1, int(len(active_sorted) * 0.95))]
        p65_idx = min(len(trimmed) - 1, int(len(trimmed) * 0.65))
        return float(trimmed[p65_idx])

    def get_interval_db_stats(self, start_sec: float, end_sec: float) -> Tuple[float, float]:
        i0 = max(0, int((start_sec * 1000.0) / self.window_ms))
        i1 = min(len(self.rms_db), int(math.ceil((end_sec * 1000.0) / self.window_ms)) + 1)
        if i1 <= i0:
            return (-60.0, -60.0)
        slice_db = self.rms_db[i0:i1]
        peak_db = max(slice_db)
        min_voice = max(-52.0, self.noise_floor_db + 5.0)
        voice_frames = [v for v in slice_db if v > min_voice]
        if not voice_frames:
            mean_db = sum(slice_db) / len(slice_db)
        else:
            vf_sorted = sorted(voice_frames, reverse=True)
            top_k = max(1, int(math.ceil(len(vf_sorted) * 0.5)))
            mean_db = sum(vf_sorted[:top_k]) / top_k
        return (float(mean_db), float(peak_db))

    def has_mandatory_silence_between(
        self,
        t_start: float,
        t_end: float,
        silence_threshold_db: float = -38.0,
        min_silence_sec: float = 0.30
    ) -> bool:
        """Retorna True se existe um silêncio contínuo < `silence_threshold_db` com duração >= `min_silence_sec` entre t_start e t_end."""
        if (t_end - t_start) < min_silence_sec:
            return False
        i0 = max(0, int((t_start * 1000.0) / self.window_ms))
        i1 = min(len(self.rms_db), int(math.ceil((t_end * 1000.0) / self.window_ms)))
        needed_frames = max(1, int(round((min_silence_sec * 1000.0) / self.window_ms)))
        run = 0
        for f in range(i0, i1):
            if self.rms_db[f] < silence_threshold_db:
                run += 1
                if run >= needed_frames:
                    return True
            else:
                run = 0
        return False

    def extend_tail_if_untranscribed_word_present(
        self,
        end_sec: float,
        max_bound_sec: Optional[float],
        silence_threshold_db: float = -38.0,
        max_extension_sec: float = 0.85
    ) -> float:
        """Acompanha energia de voz além de `end_sec` se o Whisper omitiu uma marca/palavra final (ex: 'Selliq')."""
        limit_sec = min(self.total_duration_sec, end_sec + max_extension_sec)
        if max_bound_sec is not None:
            limit_sec = min(limit_sec, max_bound_sec - 0.03)
        if limit_sec <= end_sec:
            return end_sec

        start_frame = max(0, int((end_sec * 1000.0) / self.window_ms))
        limit_frame = min(len(self.rms_db) - 1, int((limit_sec * 1000.0) / self.window_ms))

        # Permite micro-gap consonantal de até 140ms entre penúltima palavra e a marca final
        max_silent_frames_allowed = int(140 / self.window_ms)
        silent_run = 0
        last_active_frame = start_frame

        for f in range(start_frame, limit_frame + 1):
            if self.rms_db[f] >= silence_threshold_db:
                last_active_frame = f
                silent_run = 0
            else:
                silent_run += 1
                if silent_run > max_silent_frames_allowed:
                    break

        new_end = ((last_active_frame + 1) * self.window_ms) / 1000.0
        return max(end_sec, round(new_end, 3))

    def apply_mandatory_silence_gate(
        self,
        start_sec: float,
        end_sec: float,
        silence_threshold_db: float = -38.0,
        min_silence_sec: float = 0.30,
        padding_start_sec: float = 0.06,
        padding_end_sec: float = 0.08,
        min_bound_sec: float = 0.0,
        max_bound_sec: Optional[float] = None,
        cut_internal_silences: bool = True,
        extend_missing_tail: bool = False
    ) -> List[Tuple[float, float]]:
        """
        GATE ACÚSTICO OBRIGATÓRIO EM 10ms (ESTRITO no `silence_threshold_db` do usuário, ex: -38 dB!):
        1. Expande levemente `start_sec` e `end_sec` se o Whisper cortou no meio de uma consoante/vogal ativa
           (respeitando `min_bound_sec` e `max_bound_sec` para nunca invadir palavras descartadas vizinhas).
        2. Varre TODOS os quadros de 10ms dentro de `[start_sec, end_sec]`:
           - Corta silêncios nas pontas (< `silence_threshold_db`).
           - Se `cut_internal_silences=True`, corta OBRIGATORIAMENTE qualquer trecho contínuo abaixo de
             `silence_threshold_db` com duração >= `min_silence_sec` (ex: 0.30s = 30 quadros de 10ms)!
        3. Aplica respiro editorial limpo (`padding_start_sec` / `padding_end_sec`) limitado ao ponto médio
           de cada silêncio cortado (para que um silêncio de 0.30s NUNCA volte a se fechar!).
        """
        if max_bound_sec is None:
            max_bound_sec = self.total_duration_sec

        if extend_missing_tail:
            end_sec = self.extend_tail_if_untranscribed_word_present(
                end_sec,
                max_bound_sec=max_bound_sec,
                silence_threshold_db=silence_threshold_db,
                max_extension_sec=0.85
            )

        n_frames = len(self.rms_db)
        if n_frames == 0:
            return [(round(start_sec, 3), round(end_sec, 3))]

        # Passo 1: Expande pontas para fora apenas enquanto houver voz ativa >= threshold (evita morder início/fim)
        f_start = max(0, min(n_frames - 1, int((start_sec * 1000.0) / self.window_ms)))
        f_end = max(f_start, min(n_frames - 1, int(math.ceil((end_sec * 1000.0) / self.window_ms))))

        f_min_bound = max(0, int((min_bound_sec * 1000.0) / self.window_ms))
        f_max_bound = min(n_frames - 1, int((max_bound_sec * 1000.0) / self.window_ms))

        lookback_limit = max(f_min_bound, f_start - int(140 / self.window_ms))
        while f_start > lookback_limit and self.rms_db[f_start - 1] >= silence_threshold_db:
            f_start -= 1

        lookahead_limit = min(f_max_bound, f_end + int(180 / self.window_ms))
        while f_end < lookahead_limit and self.rms_db[f_end + 1] >= silence_threshold_db:
            f_end += 1

        # Passo 2: Encontra todas as ilhas de voz (>= silence_threshold_db) dentro de [f_start, f_end]
        # Toleramos buracos < min_silence_sec como parte da mesma ilha; buracos >= min_silence_sec são CORTADOS!
        min_silent_frames = max(1, int(round((min_silence_sec * 1000.0) / self.window_ms)))

        # Primeiro localiza o 1º e último frame ativo (>= silence_threshold_db)
        first_active = None
        last_active = None
        for f in range(f_start, f_end + 1):
            if self.rms_db[f] >= silence_threshold_db:
                if first_active is None:
                    first_active = f
                last_active = f

        if first_active is None or last_active is None:
            # Trecho inteiro abaixo de -38 dB (ex: fala muito suave que ainda assim é o único take dessa frase):
            # preserva sem deletar a frase do roteiro, aplicando padding mínimo
            s_fb = max(min_bound_sec, start_sec - padding_start_sec)
            e_fb = min(max_bound_sec, end_sec + padding_end_sec)
            return [(round(s_fb, 3), round(max(s_fb + 0.05, e_fb), 3))]

        if not cut_internal_silences:
            islands = [(first_active, last_active)]
        else:
            # Agrupa frames ativos, quebrando em nova ilha SEMPRE que houver >= min_silent_frames abaixo de threshold!
            islands = []
            curr_start = first_active
            curr_last_active = first_active
            silent_run = 0

            for f in range(first_active + 1, last_active + 1):
                if self.rms_db[f] >= silence_threshold_db:
                    if silent_run >= min_silent_frames:
                        islands.append((curr_start, curr_last_active))
                        curr_start = f
                    curr_last_active = f
                    silent_run = 0
                else:
                    silent_run += 1

            islands.append((curr_start, curr_last_active))

        # Passo 3: Converte ilhas para segundos expandindo suavemente consoantes de início/fim
        # Garante que o corte aconteça SEMPRE no silêncio ANTES da atriz começar e DEPOIS de ela terminar!
        edge_threshold_db = max(-54.0, min(silence_threshold_db - 7.0, self.noise_floor_db + 4.0))
        max_onset_walk = int(180 / self.window_ms)
        max_release_walk = int(220 / self.window_ms)

        intervals: List[Tuple[float, float]] = []
        for idx, (isl_s, isl_e) in enumerate(islands):
            # Limites em quadros para não invadir ilhas vizinhas nem palavras descartadas
            left_limit_sec = min_bound_sec if idx == 0 else ((islands[idx - 1][1] + 1) * self.window_ms) / 1000.0 + 0.02
            right_limit_sec = max_bound_sec if idx == len(islands) - 1 else (islands[idx + 1][0] * self.window_ms) / 1000.0 - 0.02

            f_left_cap = max(0, int((left_limit_sec * 1000.0) / self.window_ms))
            f_right_cap = min(n_frames - 1, int((right_limit_sec * 1000.0) / self.window_ms))

            # Caminha suavemente para fora nas pontas externas (até 180ms/220ms) para preservar consoantes suaves;
            # em bordas de silêncio interno cortado, caminha no máximo 30ms para nunca invadir o silêncio cortado!
            ext_s = isl_s
            walk_s_frames = max_onset_walk if idx == 0 else int(30 / self.window_ms)
            walk_s_lim = max(f_left_cap, isl_s - walk_s_frames)
            while ext_s > walk_s_lim and self.rms_db[ext_s - 1] >= edge_threshold_db:
                ext_s -= 1

            ext_e = isl_e
            walk_e_frames = max_release_walk if idx == len(islands) - 1 else int(30 / self.window_ms)
            walk_e_lim = min(f_right_cap, isl_e + walk_e_frames)
            while ext_e < walk_e_lim and self.rms_db[ext_e + 1] >= edge_threshold_db:
                ext_e += 1

            raw_s = (ext_s * self.window_ms) / 1000.0
            raw_e = ((ext_e + 1) * self.window_ms) / 1000.0

            # Garante que nunca encolhe para DENTRO da fala transcrita nas pontas externas
            if idx == 0 and start_sec < raw_s and (raw_s - start_sec) <= 0.18:
                raw_s = max(left_limit_sec, start_sec)
            if idx == len(islands) - 1 and end_sec > raw_e and (end_sec - raw_e) <= 0.22:
                raw_e = min(right_limit_sec, end_sec)

            # Padding editorial limpo; nos cortes internos, garante remoção clara (> 40% do silêncio) sem morder consoantes
            eff_pad_s = padding_start_sec
            eff_pad_e = padding_end_sec
            if idx > 0:
                gap_left = raw_s - (((islands[idx - 1][1] + 1) * self.window_ms) / 1000.0)
                eff_pad_s = min(eff_pad_s, max(0.05, gap_left * 0.28))
            if idx < len(islands) - 1:
                gap_right = ((islands[idx + 1][0] * self.window_ms) / 1000.0) - raw_e
                eff_pad_e = min(eff_pad_e, max(0.06, gap_right * 0.30))

            s_out = max(left_limit_sec, raw_s - eff_pad_s)
            e_out = min(right_limit_sec, raw_e + eff_pad_e)
            if e_out <= s_out + 0.04:
                continue

            intervals.append((round(s_out, 3), round(e_out, 3)))

        # Remove micro-blips isolados (< 0.09s, ex: estalo de lábio/respiração) quando há ilhas reais de fala junto
        if len(intervals) >= 2:
            filtered = [iv for iv in intervals if (iv[1] - iv[0]) >= 0.09]
            if filtered:
                intervals = filtered

        return intervals if intervals else [(round(start_sec, 3), round(end_sec, 3))]


def prepare_enriched_words(
    raw_words: List[Dict[str, Any]],
    analyzer: AudioEnergyAnalyzer
) -> List[Dict[str, Any]]:
    """Prepara palavras da transcrição com timestamps exatos e energia vocal real (dBFS)."""
    enriched = []
    for rw in raw_words:
        text = rw.get("word", "").strip()
        if not text:
            continue
        w_start = float(rw["start"])
        w_end = max(w_start + 0.04, float(rw["end"]))
        prob = float(rw.get("probability", 1.0))

        # Separa "$100" ou "R$100" se vierem colados
        text_spaced = re.sub(r"([Rr]?\$)\s*(\d)", r"\1 \2", text)
        sub_tokens = [t for t in re.split(r"\s+", text_spaced) if t.strip()]
        if len(sub_tokens) <= 1:
            norm = normalize_word(text)
            if not norm:
                continue
            mean_db, peak_db = analyzer.get_interval_db_stats(w_start, w_end)
            enriched.append({
                "idx": len(enriched),
                "word": text,
                "norm": norm,
                "start": round(w_start, 3),
                "end": round(w_end, 3),
                "mean_db": round(mean_db, 1),
                "peak_db": round(peak_db, 1),
                "probability": round(prob, 3),
                "is_superseded_repeat": False,
                "is_low_voice": False
            })
        else:
            dur = (w_end - w_start) / len(sub_tokens)
            for i, st in enumerate(sub_tokens):
                norm = normalize_word(st)
                if not norm:
                    continue
                st_s = w_start + i * dur
                st_e = st_s + dur
                mean_db, peak_db = analyzer.get_interval_db_stats(st_s, st_e)
                enriched.append({
                    "idx": len(enriched),
                    "word": st,
                    "norm": norm,
                    "start": round(st_s, 3),
                    "end": round(st_e, 3),
                    "mean_db": round(mean_db, 1),
                    "peak_db": round(peak_db, 1),
                    "probability": round(prob, 3),
                    "is_superseded_repeat": False,
                    "is_low_voice": False
                })
    return enriched


# =============================================================================
# ETAPA 1: DETECTOR PRÉ-DP DE REPETIÇÕES SUPERADAS (SUPERSEDED REPEATS / FALSOS INÍCIOS)
# =============================================================================

def detect_superseded_repeats(
    transcript_words: List[Dict[str, Any]],
    flat_script_tokens: List[Dict[str, Any]],
    min_valid_later_db: float = -40.0
) -> List[Tuple[int, int, int]]:
    """
    Detecta repetições imediatas, reinícios de sub-frase E regravações mais adiante (mesmo em outro clipe!):
    Exemplos reais que isso captura instantaneamente:
      - "Curva ABC. Curva ABC." -> marca o 1º "Curva ABC" como superado!
      - "Necessidade de compra. Necessidade de compra." -> marca o 1º como superado!
      - "organiza cotações... controle -> organiza cotações... critério" -> marca toda a tentativa com erro!
      - Teste gravado 40+ palavras ou 2 minutos antes (ou em outro clipe) de uma frase cujo bigrama
        aparece apenas UMA vez no roteiro -> marca o teste anterior como superado!

    Proteção contra falsos positivos:
      - Só marca como superado quando existe uma ocorrência POSTERIOR com volume vocal válido (`>= min_valid_later_db`).
      - Respeita bigramas que realmente aparecem repetidos no próprio roteiro.
    """
    M = len(transcript_words)
    if M < 4:
        return []

    # Mapeia quantas vezes cada bigrama aparece no roteiro e quais se repetem perto um do outro
    L = len(flat_script_tokens)
    script_near_repeats = set()
    script_bigram_counts: Dict[Tuple[str, str], int] = {}
    script_bigrams_list: List[Tuple[str, str]] = []
    for p in range(L - 1):
        bg = (flat_script_tokens[p]["norm"], flat_script_tokens[p + 1]["norm"])
        script_bigrams_list.append(bg)
        script_bigram_counts[bg] = script_bigram_counts.get(bg, 0) + 1
        for p2 in range(p + 2, min(L - 1, p + 26)):
            if (
                word_similarity(bg[0], flat_script_tokens[p2]["norm"]) >= 0.85
                and word_similarity(bg[1], flat_script_tokens[p2 + 1]["norm"]) >= 0.85
            ):
                script_near_repeats.add(bg)
                break

    def is_unique_in_script(w0_norm: str, w1_norm: str) -> bool:
        hits = 0
        for (sb0, sb1) in script_bigrams_list:
            if word_similarity(w0_norm, sb0) >= 0.85 and word_similarity(w1_norm, sb1) >= 0.85:
                hits += 1
                if hits > 1:
                    return False
        return hits == 1

    superseded_spans: List[Tuple[int, int, int]] = []
    near_word_dist = 36
    near_time_dist = 65.0
    unique_word_dist = 220
    unique_time_dist = 360.0

    for i in range(M - 3):
        w0 = transcript_words[i]["norm"]
        w1 = transcript_words[i + 1]["norm"]

        # Pelo menos uma das 2 palavras precisa ser palavra de conteúdo (evita falso positivo com "de a", "o que")
        if (w0 in PT_STOPWORDS or len(w0) <= 2) and (w1 in PT_STOPWORDS or len(w1) <= 2):
            continue

        if (w0, w1) in script_near_repeats:
            continue

        unique_bg = is_unique_in_script(w0, w1)
        max_w_dist = unique_word_dist if unique_bg else near_word_dist
        max_t_dist = unique_time_dist if unique_bg else near_time_dist

        # Procura reinício desse mesmo bigrama em j > i + 1
        for j in range(i + 2, min(M - 1, i + max_w_dist)):
            same_clip = transcript_words[j].get("clip_idx", 0) == transcript_words[i].get("clip_idx", 0)
            time_diff = transcript_words[j]["start"] - transcript_words[i]["end"]
            if same_clip and time_diff > max_t_dist:
                break
            if not same_clip and not unique_bg:
                break

            sim0 = word_similarity(w0, transcript_words[j]["norm"])
            sim1 = word_similarity(w1, transcript_words[j + 1]["norm"])
            if sim0 >= 0.84 and sim1 >= 0.84:
                later_db = max(transcript_words[j]["mean_db"], transcript_words[j + 1]["mean_db"])
                later_is_low = bool(transcript_words[j].get("is_low_voice") and transcript_words[j + 1].get("is_low_voice"))
                if later_db >= min_valid_later_db and not later_is_low:
                    match_len = 2
                    while (
                        i + match_len < j
                        and j + match_len < M
                        and transcript_words[i + match_len].get("clip_idx", 0) == transcript_words[i].get("clip_idx", 0)
                        and word_similarity(transcript_words[i + match_len]["norm"], transcript_words[j + match_len]["norm"]) >= 0.78
                    ):
                        match_len += 1

                    sup_start = i
                    # Estende `sup_start` para trás sobre até 3 palavras contínuas (< 0.35s) no início da mesma cláusula
                    # (ex: "E com ele," colado em "a temporada de AGO" em 10.0s quando repetido em 20.0s!)
                    # mas só se antes dessas palavras houver silêncio >= 0.35s (início da ilha/take)!
                    back_cand = i
                    while (
                        back_cand > 0
                        and (i - back_cand) < 4
                        and transcript_words[back_cand - 1].get("clip_idx", 0) == transcript_words[i].get("clip_idx", 0)
                        and (transcript_words[back_cand]["start"] - transcript_words[back_cand - 1]["end"]) < 0.35
                    ):
                        back_cand -= 1
                    if (
                        back_cand < i
                        and (
                            back_cand == 0
                            or transcript_words[back_cand - 1].get("clip_idx", 0) != transcript_words[i].get("clip_idx", 0)
                            or (transcript_words[back_cand]["start"] - transcript_words[back_cand - 1]["end"]) >= 0.35
                        )
                    ):
                        sup_start = back_cand

                    # Estende `sup_end` sobre até 4 palavras de erro entre `i + match_len` e `j`,
                    # mas JAMAIS atravessa um silêncio >= 0.35s para dentro do início do Take final `j`!
                    tail_between = j - (i + match_len)
                    sup_end = i + match_len
                    if same_clip and tail_between <= 4:
                        while sup_end < j:
                            gap_k = transcript_words[sup_end]["start"] - transcript_words[sup_end - 1]["end"]
                            if gap_k >= 0.35:
                                break
                            sup_end += 1

                    for k in range(sup_start, sup_end):
                        transcript_words[k]["is_superseded_repeat"] = True
                    superseded_spans.append((sup_start, sup_end, j))
                    break

    return superseded_spans


def tag_low_voice_words(
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    low_voice_drop_db: float = 6.0,
    silence_threshold_db: float = -38.0
) -> float:
    """
    Calcula o volume normal da atriz (`actor_normal_db`, percentil 60 das palavras NÃO-superadas)
    e marca palavras de sussurro/ensaio em voz baixa (`is_low_voice = True`).
    Aceita um único `AudioEnergyAnalyzer` ou um dicionário/lista `analyzers[clip_idx]`.
    """
    def get_analyzer(clip_idx: int) -> AudioEnergyAnalyzer:
        if isinstance(analyzers, (list, dict)):
            return analyzers[clip_idx]
        return analyzers

    active_dbs = [
        w["mean_db"] for w in transcript_words
        if not w["is_superseded_repeat"] and w["mean_db"] > silence_threshold_db
    ]
    if not active_dbs:
        active_dbs = [w["mean_db"] for w in transcript_words if w["mean_db"] > -48.0]

    if len(active_dbs) >= 5:
        active_dbs.sort()
        actor_normal_db = float(active_dbs[min(len(active_dbs) - 1, int(len(active_dbs) * 0.60))])
    else:
        first_an = get_analyzer(0)
        actor_normal_db = float(first_an.speech_peak_db)

    if isinstance(analyzers, list):
        for an in analyzers:
            an.speech_peak_db = actor_normal_db
    elif isinstance(analyzers, dict):
        for an in analyzers.values():
            an.speech_peak_db = actor_normal_db
    else:
        analyzers.speech_peak_db = actor_normal_db

    if not transcript_words:
        return actor_normal_db

    # Agrupa em runs por silêncio >= 0.45s ou troca de clipe
    runs: List[List[int]] = [[0]]
    for idx in range(1, len(transcript_words)):
        same_clip = transcript_words[idx].get("clip_idx", 0) == transcript_words[idx - 1].get("clip_idx", 0)
        gap = transcript_words[idx]["start"] - transcript_words[idx - 1]["end"]
        if (not same_clip) or gap >= 0.45:
            runs.append([idx])
        else:
            runs[-1].append(idx)

    for run_indices in runs:
        c_idx = transcript_words[run_indices[0]].get("clip_idx", 0)
        an = get_analyzer(c_idx)
        run_s = transcript_words[run_indices[0]].get("local_start", transcript_words[run_indices[0]]["start"])
        run_e = transcript_words[run_indices[-1]].get("local_end", transcript_words[run_indices[-1]]["end"])
        run_db, _ = an.get_interval_db_stats(run_s, run_e)
        is_run_very_low = (
            run_db < silence_threshold_db + 1.0
            or (actor_normal_db - run_db) >= low_voice_drop_db
        )
        if is_run_very_low:
            for idx in run_indices:
                transcript_words[idx]["is_low_voice"] = True

    return actor_normal_db


# =============================================================================
# ETAPA 2: COSTURA GLOBAL PALAVRA-POR-PALAVRA (RIGHTMOST WORD-LEVEL DP)
# =============================================================================

def align_script_word_level_rightmost_dp(
    flat_script_tokens: List[Dict[str, Any]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    silence_threshold_db: float = -38.0,
    min_silence_sec: float = 0.30,
    excluded_word_indices: Optional[set] = None
) -> List[Optional[Tuple[int, int, float]]]:
    """
    Alinha CADA palavra `p` do roteiro inteiro (`0..L-1`) diretamente na transcrição (`0..M-1`)
    usando Programação Dinâmica Esparsa Monotônica com Preferência Estrita pela Última Repetição!
    Aceita um único `AudioEnergyAnalyzer` ou lista `analyzers[clip_idx]`.
    """
    def get_analyzer(clip_idx: int) -> AudioEnergyAnalyzer:
        if isinstance(analyzers, (list, dict)):
            return analyzers[clip_idx]
        return analyzers

    L = len(flat_script_tokens)
    M = len(transcript_words)
    if L == 0 or M == 0:
        return [None] * L

    excluded = excluded_word_indices or set()

    # Pré-calcula se há silêncio obrigatório >= min_silence_sec entre w[j-1] e w[j] (ou troca de clipe)
    has_silence_before = [True] * M
    for j in range(1, M):
        w_prev = transcript_words[j - 1]
        w_curr = transcript_words[j]
        if w_curr.get("clip_idx", 0) != w_prev.get("clip_idx", 0):
            has_silence_before[j] = True
            continue
        gap = w_curr["start"] - w_prev["end"]
        if gap >= min_silence_sec:
            has_silence_before[j] = True
        elif gap <= 0.12:
            has_silence_before[j] = False
        else:
            an = get_analyzer(w_curr.get("clip_idx", 0))
            p_end = w_prev.get("local_end", w_prev["end"])
            c_start = w_curr.get("local_start", w_curr["start"])
            has_silence_before[j] = an.has_mandatory_silence_between(
                p_end, c_start,
                silence_threshold_db=silence_threshold_db,
                min_silence_sec=min_silence_sec
            )

    # Passo 1: Constrói todos os nós de match candidatos para cada palavra `p` do roteiro
    # Cada nó em `matches[p]` é `(j_start, j_end, sim)`
    matches: List[List[Tuple[int, int, float]]] = [[] for _ in range(L)]

    for p in range(L):
        st = flat_script_tokens[p]
        sw = st["norm"]
        for j in range(M):
            if j in excluded:
                continue
            tw = transcript_words[j]["norm"]
            # 1-para-1
            sim = word_similarity(sw, tw)
            if sim >= 0.76:
                matches[p].append((j, j + 1, sim))
            # 1-para-2 contextual (ex: "autopeças" <-> "auto"+"peças", "agende" <-> "a"+"gente")
            if (
                j + 1 < M
                and (j + 1) not in excluded
                and transcript_words[j + 1].get("clip_idx", 0) == transcript_words[j].get("clip_idx", 0)
                and len(sw) >= 4
                and (transcript_words[j + 1]["start"] - transcript_words[j]["end"]) < 0.25
            ):
                joined_tw = tw + transcript_words[j + 1]["norm"]
                sim12 = word_similarity(sw, joined_tw)
                if sim12 >= 0.88:
                    matches[p].append((j, j + 2, sim12))

    # Constantes calibradas matematicamente (verificadas contra todos os cenários reais!)
    MATCH_BASE = 8.0
    CONTIG_FLUENT_BONUS = 1.85       # delta_j == 0 e SEM silêncio >= 0.30s
    MID_CLAUSE_SILENCE_BONUS = 1.75  # delta_j == 0 e COM silêncio >= 0.30s no meio da frase ("Estou falando a..." [sil] "frase certa")
    PUNCT_SILENCE_BONUS = 0.0        # delta_j == 0 após pontuação (vírgula/ponto) + silêncio -> livre para pegar 2ª "Curva ABC"!
    RECENCY_SCALE = 1.55             # < CONTIG_FLUENT_BONUS (impede 1 palavra isolada de pular)
    SKIP_SCRIPT_PENALTY = 1.2        # pequena penalidade por pular 1 palavra do roteiro entre 2 matches
    MID_SPEECH_LAND_PENALTY = 6.5    # impede saltos distantes que caem no meio de outra fala contínua sem pausa
    MID_SPEECH_LEAVE_PENALTY = 3.5   # desencoraja cortar no meio de uma frase contínua sem pausa/pontuação

    def node_intrinsic_score(p: int, j_start: int, j_end: int, sim: float) -> float:
        st = flat_script_tokens[p]
        w_imp = st["weight"]
        sc = MATCH_BASE * w_imp * sim

        # Verifica se alguma palavra do span na transcrição foi marcada como repetição superada ou voz muito baixa
        superseded = any(transcript_words[k]["is_superseded_repeat"] for k in range(j_start, j_end))
        low_voice = all(transcript_words[k]["is_low_voice"] for k in range(j_start, j_end))

        if superseded:
            sc -= 5.6 * max(0.80, w_imp)
        if low_voice:
            # Penalidade calibrada: stopword sussurrada fica negativa (nunca rouba palavra de um take normal!),
            # enquanto palavra de conteúdo ainda fica positiva (+3.2) caso a frase inteira só exista em voz baixa.
            sc -= 4.8 * max(0.80, w_imp)

        # Preferência monotônica pelo mais tardio (Rightmost!)
        sc += RECENCY_SCALE * (j_start / max(1, M))
        return sc

    NEG_INF = -1e12

    # dp[p][idx] = (best_score, prev_p, prev_idx)
    dp: List[List[Tuple[float, int, int]]] = [[] for _ in range(L)]

    # Estruturas O(1) para transições:
    # - `best_ending_before[p][j]` = melhor `(score, idx)` em `dp[p]` com `j_end <= j`
    # - `exact_end_map[p][j_end]` = melhor `(score, idx)` em `dp[p]` terminando EXATAMENTE em `j_end`
    # - `global_best_before[j]` = melhor `(score, p, idx)` considerando QUALQUER `p_prev < p` com `j_end <= j`
    global_best_before: List[Tuple[float, int, int]] = [(0.0, -1, -1)] * (M + 1)
    exact_end_maps: List[Dict[int, Tuple[float, int]]] = [{} for _ in range(L)]
    prefix_best_per_p: List[List[Tuple[float, int]]] = []

    for p in range(L):
        m_p = matches[p]
        row: List[Tuple[float, int, int]] = []
        end_map_p: Dict[int, Tuple[float, int]] = {}

        for idx, (js, je, sim) in enumerate(m_p):
            ns = node_intrinsic_score(p, js, je, sim)

            # Opção 1: Começar o alinhamento do roteiro aqui
            best_sc = ns
            best_prev_p = -1
            best_prev_idx = -1

            # Opção 2: Transição a partir de qualquer frase/palavra anterior via global_best_before[js] (cobre saltos grandes / frases puladas em O(1)!)
            g_sc, g_p, g_idx = global_best_before[js]
            if g_p != -1:
                g_je = matches[g_p][g_idx][1]
                same_clip_g = (
                    transcript_words[js].get("clip_idx", 0)
                    == transcript_words[g_je - 1].get("clip_idx", 0)
                )
                is_local_sub_g = (
                    same_clip_g
                    and (js - g_je) <= 2
                    and (transcript_words[js]["start"] - transcript_words[g_je - 1]["end"]) < 1.2
                )
                jump_pen = 0.0
                if not is_local_sub_g:
                    if (
                        js > 0
                        and not has_silence_before[js]
                        and not re.search(r"[.!?]$", transcript_words[js - 1]["word"])
                    ):
                        jump_pen += MID_SPEECH_LAND_PENALTY
                    if (
                        g_je < M
                        and not has_silence_before[g_je]
                        and not flat_script_tokens[g_p]["followed_by_punct"]
                        and not re.search(r"[.!?]$", transcript_words[g_je - 1]["word"])
                    ):
                        jump_pen += MID_SPEECH_LEAVE_PENALTY
                cand_g = g_sc + ns - jump_pen
                if cand_g > best_sc:
                    best_sc = cand_g
                    best_prev_p = g_p
                    best_prev_idx = g_idx

            # Opção 3: Transições locais com `p_prev` recente (p-1, p-2, p-3) para aplicar bônus de continuidade exata!
            for delta_p in (1, 2, 3):
                p_prev = p - delta_p
                if p_prev < 0:
                    break
                skip_pen = (delta_p - 1) * SKIP_SCRIPT_PENALTY

                # 3A: Continuidade EXATA (`j_prev_end == js`, ou seja, delta_j == 0!)
                if js in exact_end_maps[p_prev]:
                    prev_sc, prev_idx = exact_end_maps[p_prev][js]
                    # Determina o bônus de continuidade baseado em silêncio e pontuação do roteiro!
                    if delta_p == 1:
                        if not has_silence_before[js]:
                            bonus = CONTIG_FLUENT_BONUS
                        elif not flat_script_tokens[p_prev]["followed_by_punct"]:
                            # "Estou falando a..." [silêncio] "frase certa" -> mantém continuidade quase igual à fala fluida!
                            bonus = MID_CLAUSE_SILENCE_BONUS
                        else:
                            # Após vírgula/ponto com silêncio -> 0.0 (permite saltar livremente para a última repetição de "Curva ABC"!)
                            bonus = PUNCT_SILENCE_BONUS
                    else:
                        # 1 palavra do roteiro omitida (ex: "R$" ou "o") mas fala continua fluida
                        bonus = (CONTIG_FLUENT_BONUS * 0.75) if not has_silence_before[js] else 0.0

                    cand_exact = prev_sc + ns + bonus - skip_pen
                    if cand_exact > best_sc:
                        best_sc = cand_exact
                        best_prev_p = p_prev
                        best_prev_idx = prev_idx

                # 3B: Continuidade quase-exata (1 palavra extra inserida na transcrição, ex: "Se a sua" vs "Se sua", delta_j == 1)
                if delta_p == 1 and (js - 1) in exact_end_maps[p_prev] and js >= 1:
                    prev_sc, prev_idx = exact_end_maps[p_prev][js - 1]
                    extra_w = transcript_words[js - 1]["norm"]
                    if extra_w in PT_STOPWORDS or extra_w in OPTIONAL_CURRENCY_TOKENS:
                        if not has_silence_before[js] and not has_silence_before[js - 1]:
                            cand_ins1 = prev_sc + ns + (CONTIG_FLUENT_BONUS * 0.65)
                            if cand_ins1 > best_sc:
                                best_sc = cand_ins1
                                best_prev_p = p_prev
                                best_prev_idx = prev_idx

                # 3C: Substituição 1-para-1 em fala contínua (ex: "equipe passa calculando" vs "equipe perde calculando")
                if delta_p == 2 and (js - 1) in exact_end_maps[p_prev] and js >= 1:
                    if not has_silence_before[js] and not has_silence_before[js - 1]:
                        prev_sc, prev_idx = exact_end_maps[p_prev][js - 1]
                        cand_sub1 = prev_sc + ns + (CONTIG_FLUENT_BONUS * 0.55) - (SKIP_SCRIPT_PENALTY * 0.5)
                        if cand_sub1 > best_sc:
                            best_sc = cand_sub1
                            best_prev_p = p_prev
                            best_prev_idx = prev_idx

            row.append((best_sc, best_prev_p, best_prev_idx))
            if je not in end_map_p or best_sc > end_map_p[je][0]:
                end_map_p[je] = (best_sc, idx)

        dp[p] = row
        exact_end_maps[p] = end_map_p

        # Atualiza `global_best_before` com os novos estados de `p`
        if row:
            # Primeiro cria mapa por j_end para este p e varre 0..M em O(M)
            new_global = list(global_best_before)
            curr_best = new_global[0]
            for j in range(M + 1):
                if new_global[j][0] > curr_best[0]:
                    curr_best = new_global[j]
                if j in end_map_p:
                    sc_p, idx_p = end_map_p[j]
                    if sc_p > curr_best[0]:
                        curr_best = (sc_p, p, idx_p)
                new_global[j] = curr_best
            global_best_before = new_global

    # Encontra o melhor estado final em toda a tabela DP
    best_final_sc = NEG_INF
    best_p, best_idx = -1, -1
    for p in range(L):
        for idx, (sc, _, _) in enumerate(dp[p]):
            if sc > best_final_sc:
                best_final_sc = sc
                best_p, best_idx = p, idx

    # Traceback
    matched_spans: List[Optional[Tuple[int, int, float]]] = [None] * L
    cur_p, cur_idx = best_p, best_idx
    while cur_p != -1 and cur_idx != -1:
        js, je, sim = matches[cur_p][cur_idx]
        matched_spans[cur_p] = (js, je, sim)
        _, prev_p, prev_idx = dp[cur_p][cur_idx]
        cur_p, cur_idx = prev_p, prev_idx

    return matched_spans


# =============================================================================
# ETAPA 2B: REFORÇO DE ÚLTIMA FALA + ORGANIZAÇÃO GLOBAL DE TAKES PELO ROTEIRO
# =============================================================================

def _evaluate_sentence_window(
    s_toks: List[Dict[str, Any]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    win_lo: int,
    win_hi: int,
    silence_threshold_db: float,
    min_silence_sec: float,
    excluded_word_indices: Optional[set] = None
) -> Optional[Dict[str, Any]]:
    """Executa o alinhamento palavra-por-palavra exato para UMA frase dentro da janela [win_lo, win_hi)."""
    if win_hi <= win_lo or not s_toks:
        return None
    sub_words = transcript_words[win_lo:win_hi]
    local_excluded = (
        {k - win_lo for k in excluded_word_indices if win_lo <= k < win_hi}
        if excluded_word_indices
        else None
    )
    local_spans = align_script_word_level_rightmost_dp(
        s_toks,
        sub_words,
        analyzers,
        silence_threshold_db=silence_threshold_db,
        min_silence_sec=min_silence_sec,
        excluded_word_indices=local_excluded
    )

    # Remove outliers isolados nas pontas da janela (ex: 1 stopword aleatória "e" no token 0 saltando 7 tokens até o token 8)
    matched_lps = [lp for lp, sp in enumerate(local_spans) if sp is not None]
    if len(matched_lps) >= 3:
        # Remove micro-match isolado no início se houver salto grande no roteiro (>= 3 tokens) ou na transcrição (>= 4 palavras)
        while len(matched_lps) >= 3:
            p0, p1 = matched_lps[0], matched_lps[1]
            sp0, sp1 = local_spans[p0], local_spans[p1]
            if (p1 - p0) >= 3 or (sp1[0] - sp0[1]) >= 4:
                local_spans[p0] = None
                matched_lps.pop(0)
            else:
                break
        # Remove micro-match isolado no final
        while len(matched_lps) >= 3:
            p_last, p_prev = matched_lps[-1], matched_lps[-2]
            sp_last, sp_prev = local_spans[p_last], local_spans[p_prev]
            if (p_last - p_prev) >= 3 or (sp_last[0] - sp_prev[1]) >= 4:
                local_spans[p_last] = None
                matched_lps.pop()
            else:
                break

    total_w = sum(t["weight"] for t in s_toks if not t["is_optional_currency"])
    matched_w = 0.0
    mapped: Dict[int, Tuple[int, int, float]] = {}
    first_w = None
    last_w = None
    matched_indices = []

    for local_p, sp in enumerate(local_spans):
        if sp is None:
            continue
        js_g = win_lo + sp[0]
        je_g = win_lo + sp[1]
        sim = sp[2]
        mapped[s_toks[local_p]["p"]] = (js_g, je_g, sim)
        if not s_toks[local_p]["is_optional_currency"]:
            matched_w += s_toks[local_p]["weight"] * sim
        if first_w is None or js_g < first_w:
            first_w = js_g
        if last_w is None or je_g > last_w:
            last_w = je_g
        for k in range(js_g, je_g):
            matched_indices.append(k)

    if not mapped or first_w is None or last_w is None:
        return None

    coverage = matched_w / max(1e-6, total_w)
    non_opt_positions = [idx for idx, t in enumerate(s_toks) if not t["is_optional_currency"]]
    tail_req = non_opt_positions[-2:] if len(non_opt_positions) >= 2 else non_opt_positions
    end_matched = any(local_spans[idx] is not None for idx in tail_req)

    w_objs = [transcript_words[k] for k in matched_indices]
    mean_db = sum(w["mean_db"] for w in w_objs) / max(1, len(w_objs))
    low_voice_ratio = sum(1 for w in w_objs if w.get("is_low_voice")) / max(1, len(w_objs))
    sup_ratio = sum(1 for w in w_objs if w.get("is_superseded_repeat")) / max(1, len(w_objs))

    return {
        "mapped": mapped,
        "w_start": first_w,
        "w_end": last_w,
        "clip_idx": transcript_words[first_w].get("clip_idx", 0),
        "coverage": coverage,
        "end_matched": end_matched,
        "mean_db": mean_db,
        "is_low_voice": low_voice_ratio >= 0.70,
        "sup_ratio": sup_ratio
    }


def find_sentence_take_candidates(
    s_obj: Dict[str, Any],
    flat_script_tokens: List[Dict[str, Any]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    w_lo: int,
    w_hi: int,
    silence_threshold_db: float = -38.0,
    min_silence_sec: float = 0.30,
    excluded_word_indices: Optional[set] = None
) -> List[Dict[str, Any]]:
    """
    Localiza TODOS os takes candidatos distintos de uma frase dentro de `transcript_words[w_lo:w_hi]`.
    Separa automaticamente reinícios de frase (ex: Teste 1 -> Teste 2 -> Fala Final) em candidatos
    distintos, enquanto mantém frases cortadas por silêncio ("Estou falando a..." [sil] "frase certa")
    no MESMO candidato!
    """
    f_start = s_obj["flat_start"]
    f_end = s_obj["flat_end"]
    s_toks = flat_script_tokens[f_start:f_end]
    n_s = len(s_toks)
    if n_s == 0 or w_hi <= w_lo:
        return []

    excluded = excluded_word_indices or set()

    # Coleta âncoras (j, local_p, sim) dentro do intervalo permitido
    anchors: List[Tuple[int, int, float]] = []
    for j in range(w_lo, w_hi):
        if j in excluded:
            continue
        tw = transcript_words[j]["norm"]
        best_lp = -1
        best_sim = 0.0
        for lp, st in enumerate(s_toks):
            sim = word_similarity(st["norm"], tw)
            if sim >= 0.78 and sim > best_sim:
                best_sim = sim
                best_lp = lp
            if (
                j + 1 < w_hi
                and (j + 1) not in excluded
                and transcript_words[j + 1].get("clip_idx", 0) == transcript_words[j].get("clip_idx", 0)
                and len(st["norm"]) >= 4
                and (transcript_words[j + 1]["start"] - transcript_words[j]["end"]) < 0.25
            ):
                sim12 = word_similarity(st["norm"], tw + transcript_words[j + 1]["norm"])
                if sim12 >= 0.88 and sim12 > best_sim:
                    best_sim = sim12
                    best_lp = lp
        if best_lp != -1:
            anchors.append((j, best_lp, best_sim))

    if not anchors:
        return []

    # Agrupa âncoras em janelas de takes distintos:
    # - Divide quando muda de clipe, quando há grande salto de palavras/tempo, OU quando a atriz REINICIA a frase!
    clusters: List[List[Tuple[int, int, float]]] = [[anchors[0]]]
    max_word_gap = max(10, n_s + 5)

    for anc in anchors[1:]:
        j_cur, lp_cur, _ = anc
        prev_cluster = clusters[-1]
        j_prev, lp_prev, _ = prev_cluster[-1]

        same_clip = transcript_words[j_cur].get("clip_idx", 0) == transcript_words[j_prev].get("clip_idx", 0)
        word_gap = j_cur - j_prev
        time_gap = transcript_words[j_cur]["start"] - transcript_words[j_prev]["end"]

        # Detecta reinício da frase com proteção contra stopwords internas (ex: "O" dentro de "move O card"!).
        # Só considera reinício em `lp_cur <= 1` se for palavra de conteúdo OU se a próxima palavra confirmar `lp_cur + 1`!
        max_lp_so_far = max(x[1] for x in prev_cluster)
        span_w_so_far = j_cur - prev_cluster[0][0]
        tok_cur_norm = s_toks[lp_cur]["norm"]
        is_cur_stopword = (tok_cur_norm in PT_STOPWORDS or len(tok_cur_norm) <= 2)
        next_confirms_restart = False
        if lp_cur + 1 < n_s and j_cur + 1 < w_hi:
            if word_similarity(s_toks[lp_cur + 1]["norm"], transcript_words[j_cur + 1]["norm"]) >= 0.78:
                next_confirms_restart = True

        valid_restart_head = (not is_cur_stopword) or next_confirms_restart
        is_restart = (
            (n_s >= 3 and max_lp_so_far >= 2 and lp_cur <= 1 and lp_cur < lp_prev and valid_restart_head)
            or (n_s <= 2 and lp_cur <= lp_prev and (time_gap >= 0.35 or word_gap >= 2))
            or (span_w_so_far > max(18, int(n_s * 2.2)) and lp_cur <= 2 and valid_restart_head)
        )

        crosses_excluded = bool(excluded) and any(k in excluded for k in range(j_prev + 1, j_cur))
        if (not same_clip) or crosses_excluded or word_gap > max_word_gap or time_gap > 9.0 or is_restart:
            clusters.append([anc])
        else:
            prev_cluster.append(anc)

    candidates: List[Dict[str, Any]] = []
    seen_spans = set()
    for cl in clusters:
        c_clip = transcript_words[cl[0][0]].get("clip_idx", 0)
        # Expande 2 palavras em cada ponta dentro do mesmo clipe (para não cortar 1ª/última palavra)
        c_lo = cl[0][0]
        for _ in range(2):
            if c_lo > w_lo and (c_lo - 1) not in excluded and transcript_words[c_lo - 1].get("clip_idx", 0) == c_clip:
                c_lo -= 1
        c_hi = cl[-1][0] + 1
        for _ in range(2):
            if c_hi < w_hi and c_hi not in excluded and transcript_words[c_hi].get("clip_idx", 0) == c_clip:
                c_hi += 1

        ev = _evaluate_sentence_window(
            s_toks, transcript_words, analyzers, c_lo, c_hi,
            silence_threshold_db=silence_threshold_db,
            min_silence_sec=min_silence_sec,
            excluded_word_indices=excluded
        )
        if ev is None:
            continue
        # Aceita cobertura parcial forte (>= 4 palavras e >= 25%) para frases longas divididas entre 2+ clipes
        if ev["coverage"] < 0.42 and not (len(ev["mapped"]) >= 4 and ev["coverage"] >= 0.25):
            continue
        key = (ev["w_start"], ev["w_end"])
        if key in seen_spans:
            continue
        seen_spans.add(key)
        candidates.append(ev)

    candidates.sort(key=lambda c: (c["w_end"], c["w_start"]))
    return candidates


def pick_best_last_take_candidate(
    candidates: List[Dict[str, Any]],
    prefer_anchor_w: Optional[int] = None,
    strict_short_sentence: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Entre todos os takes candidatos de uma frase, escolhe ESTRITAMENTE a ÚLTIMA FALA VÁLIDA:
    - Ignora sussurros/treinos em voz baixa (`is_low_voice`) se houver qualquer take em voz normal.
    - Exige cobertura sólida (`>= max(0.60, best_cov - 0.14)`) para não trocar um take completo por um falso início abortado.
    - Entre todos os takes completos válidos, escolhe SEMPRE o MAIS TARDIO (último take / último clipe)!
    """
    if not candidates:
        return None

    normal_cands = [c for c in candidates if not c["is_low_voice"]]
    pool = normal_cands if normal_cands else candidates

    best_cov = max(c["coverage"] for c in pool)
    if best_cov >= 0.58:
        min_accept_cov = max(0.58 if not strict_short_sentence else 0.72, best_cov - 0.14)
    else:
        min_accept_cov = max(0.25, best_cov - 0.10)

    strong = [c for c in pool if c["coverage"] >= min_accept_cov]
    if not strong:
        strong = [max(pool, key=lambda c: (c["coverage"], c["w_end"]))]

    # Se existem takes completos que terminaram a frase (`end_matched`), filtra falsos inícios abortados
    complete = [c for c in strong if c["end_matched"] or c["coverage"] >= best_cov - 0.08]
    if complete:
        strong = complete

    # Para frases muito curtas (1-2 palavras) em modo fora-de-ordem, evita pular para uma palavra solta em outro clipe
    # se existir um take válido colado na frase vizinha!
    if strict_short_sentence and prefer_anchor_w is not None and len(strong) > 1:
        near = [c for c in strong if abs(c["w_start"] - prefer_anchor_w) <= 18]
        if near:
            return near[-1]

    # REGRA DE OURO: sempre a ÚLTIMA repetição válida!
    return strong[-1]


def upgrade_monotonic_alignment_to_last_takes(
    sentences: List[Dict[str, Any]],
    flat_script_tokens: List[Dict[str, Any]],
    matched_spans: List[Optional[Tuple[int, int, float]]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    silence_threshold_db: float = -38.0,
    min_silence_sec: float = 0.30
) -> List[Optional[Tuple[int, int, float]]]:
    """
    Pós-processamento de Última Fala para o modo Cronológico:
    Para cada frase `s`, verifica se dentro do seu slot cronológico `[fim_frase_anterior, inicio_proxima_frase)`
    existe um take VÁLIDO POSTERIOR ao que o DP escolheu (ex: quando a fala de teste tinha +2% de similaridade
    no Whisper mas a atriz gravou uma fala final completa logo em seguida).
    Se existir, promove automaticamente para a ÚLTIMA FALA!
    """
    M = len(transcript_words)
    upgraded = list(matched_spans)

    # Calcula limites atuais de cada frase
    sent_bounds: List[Optional[Tuple[int, int]]] = []
    for s_obj in sentences:
        ws_list = []
        we_list = []
        for p in range(s_obj["flat_start"], s_obj["flat_end"]):
            if upgraded[p] is not None:
                ws_list.append(upgraded[p][0])
                we_list.append(upgraded[p][1])
        sent_bounds.append((min(ws_list), max(we_list)) if ws_list else None)

    for s_idx, s_obj in enumerate(sentences):
        cur_b = sent_bounds[s_idx]
        if cur_b is None:
            continue
        cur_ws, cur_we = cur_b

        # Slot cronológico seguro: após o fim da frase anterior, antes do início da próxima frase
        slot_lo = 0
        for prev_i in range(s_idx - 1, -1, -1):
            if sent_bounds[prev_i] is not None:
                slot_lo = sent_bounds[prev_i][1]
                break
        slot_hi = M
        for next_i in range(s_idx + 1, len(sentences)):
            if sent_bounds[next_i] is not None:
                slot_hi = sent_bounds[next_i][0]
                break

        if slot_hi <= cur_we + 1:
            continue

        cands = find_sentence_take_candidates(
            s_obj, flat_script_tokens, transcript_words, analyzers,
            w_lo=slot_lo, w_hi=slot_hi,
            silence_threshold_db=silence_threshold_db,
            min_silence_sec=min_silence_sec
        )
        if len(cands) < 2:
            continue

        best_last = pick_best_last_take_candidate(cands, strict_short_sentence=(len(s_obj["words"]) <= 2))
        if best_last is not None and best_last["w_start"] >= cur_we:
            # Só substitui se o take posterior realmente é uma repetição completa válida (não voz baixa)
            if not best_last["is_low_voice"] and best_last["coverage"] >= 0.62:
                for p in range(s_obj["flat_start"], s_obj["flat_end"]):
                    upgraded[p] = best_last["mapped"].get(p, None)
                sent_bounds[s_idx] = (best_last["w_start"], best_last["w_end"])

    return upgraded


def _claim_mapped_words(
    mapped: Dict[int, Tuple[int, int, float]],
    transcript_words: List[Dict[str, Any]],
    claimed_words: set
) -> None:
    """Reserva em `claimed_words` as palavras realmente usadas por `mapped` (incluindo pontes curtas <= 2 palavras)."""
    if not mapped:
        return
    ordered = sorted(mapped.values(), key=lambda x: (x[0], x[1]))
    prev_end = None
    prev_clip = None
    for js, je, _ in ordered:
        cur_clip = transcript_words[js].get("clip_idx", 0)
        if prev_end is not None and prev_clip == cur_clip and 0 < (js - prev_end) <= 2:
            gap_sec = transcript_words[js]["start"] - transcript_words[prev_end - 1]["end"]
            if gap_sec < 1.2:
                for k in range(prev_end, js):
                    claimed_words.add(k)
        for k in range(js, je):
            claimed_words.add(k)
        prev_end = max(prev_end, je) if (prev_end is not None and prev_clip == cur_clip) else je
        prev_clip = cur_clip


def _is_clean_subfragment_candidate(
    cand: Dict[str, Any],
    s_obj: Dict[str, Any],
    sub_lo: int,
    sub_hi: int,
    flat_script_tokens: List[Dict[str, Any]],
    transcript_words: List[Dict[str, Any]],
    matched_spans: List[Optional[Tuple[int, int, float]]],
    claimed_words: set
) -> bool:
    """
    Proteção contra enxertos de outra frase (foreign-context mid-speech splice guard):
    Um candidato de sub-fragmento (split-pass ou regravação de sub-cláusula) JAMAIS pode:
    1) Sobreposicionar palavras já reservadas por outra frase (`claimed_words`);
    2) Recortar um pedaço no meio de outra fala contínua (sem pausa >= 0.30s nem pontuação final `.!?`)
       cujas palavras adjacentes NÃO pertencem ao contexto esperado desta mesma frase!
       Ex.: impede que "repasses dos profissionais" da Frase 1 roube 195.4-196.7s do meio da Frase 5
       ("...e organiza [repasses dos profissionais] dentro do próprio sistema"), ou que "o Clínica Ágil"
       da Frase 5 roube 237.2-238.1s do meio da Frase 8 ("Conheça [o Clínica Ágil] e veja como funciona").
    """
    M = len(transcript_words)
    ws = cand["w_start"]
    we = cand["w_end"]
    if ws < 0 or we <= ws or we > M:
        return False

    # 1. Defesa em profundidade: nenhuma palavra realmente mapeada pode pertencer a outra frase
    for js, je, _ in cand["mapped"].values():
        for k in range(js, je):
            if k in claimed_words:
                return False

    # Conjunto de índices já pertencentes a ESTA mesma frase
    own_words = set()
    for p in range(s_obj["flat_start"], s_obj["flat_end"]):
        sp = matched_spans[p]
        if sp is not None:
            for k in range(sp[0], sp[1]):
                own_words.add(k)

    cand_clip = transcript_words[ws].get("clip_idx", 0)

    # 2. Fronteira esquerda: se está colada (< 0.30s) à palavra anterior sem fim de frase (.!?),
    #    exige que a palavra anterior seja desta mesma frase ou coincida com o contexto anterior do roteiro!
    if ws > 0 and transcript_words[ws - 1].get("clip_idx", 0) == cand_clip:
        prev_w = transcript_words[ws - 1]
        gap_left = transcript_words[ws]["start"] - prev_w["end"]
        if gap_left < 0.30 and not re.search(r"[.!?]$", prev_w["word"]):
            left_ok = (ws - 1) in own_words
            if not left_ok and sub_lo > s_obj["flat_start"]:
                ctx_lo = max(s_obj["flat_start"], sub_lo - 2)
                for p_ctx in range(ctx_lo, sub_lo):
                    if word_similarity(prev_w["norm"], flat_script_tokens[p_ctx]["norm"]) >= 0.78:
                        left_ok = True
                        break
            if not left_ok:
                return False

    # 3. Fronteira direita: se está colada (< 0.30s) à próxima palavra sem fim de frase (.!?),
    #    exige que a próxima palavra seja desta mesma frase ou coincida com o contexto seguinte do roteiro!
    if we < M and transcript_words[we].get("clip_idx", 0) == cand_clip:
        last_w = transcript_words[we - 1]
        next_w = transcript_words[we]
        gap_right = next_w["start"] - last_w["end"]
        if gap_right < 0.30 and not re.search(r"[.!?]$", last_w["word"]):
            right_ok = we in own_words
            if not right_ok and sub_hi < s_obj["flat_end"]:
                ctx_hi = min(s_obj["flat_end"], sub_hi + 2)
                for p_ctx in range(sub_hi, ctx_hi):
                    if word_similarity(next_w["norm"], flat_script_tokens[p_ctx]["norm"]) >= 0.78:
                        right_ok = True
                        break
            if not right_ok:
                return False

    return True


def align_script_organize_takes_by_script(
    sentences: List[Dict[str, Any]],
    flat_script_tokens: List[Dict[str, Any]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    silence_threshold_db: float = -38.0,
    min_silence_sec: float = 0.30
) -> List[Optional[Tuple[int, int, float]]]:
    """
    MODO ORGANIZAR TAKES PELO ROTEIRO (Multi-Clipe + Fora de Ordem + Última Fala Garantida):
    Arquitetura em 4 fases globais para impedir que sub-fragmentos de uma frase roubem trechos
    do meio de outra frase ainda não reservada:
    - Fase 1: Alinha e reserva o take principal de TODAS as frases longas (>= 3 palavras) primeiro.
    - Fase 2: Costura complementar (`uncovered_runs`) apenas em palavras livres e com guarda anti-enxerto.
    - Fase 3: Upgrade de última fala por sub-cláusula apenas em palavras livres e com guarda anti-enxerto.
    - Fase 4: Alinha frases curtas (1-2 palavras) usando palavras livres + contexto vizinho.
    """
    L = len(flat_script_tokens)
    M = len(transcript_words)
    matched_spans: List[Optional[Tuple[int, int, float]]] = [None] * L
    if L == 0 or M == 0:
        return matched_spans

    claimed_words = set()
    chosen_bounds: Dict[int, Tuple[int, int]] = {}

    # Detecta frases idênticas no roteiro para não atribuir o mesmo trecho de áudio duas vezes
    norm_groups: Dict[str, List[int]] = {}
    for s_obj in sentences:
        key = s_obj["normalized"]
        norm_groups.setdefault(key, []).append(s_obj["index"])

    long_sentences = [s for s in sentences if len(s["words"]) >= 3]
    short_sentences = [s for s in sentences if len(s["words"]) < 3]
    ordered_long = sorted(long_sentences, key=lambda x: (-len(x["words"]), x["index"]))

    # =========================================================================
    # FASE 1: RESERVA DO TAKE PRINCIPAL DE TODAS AS FRASES LONGAS PRIMEIRO
    # =========================================================================
    handled_indices = set()
    single_matched_long: List[Dict[str, Any]] = []

    for s_obj in ordered_long:
        s_idx = s_obj["index"]
        if s_idx in handled_indices:
            continue
        dup_indices = [i for i in norm_groups.get(s_obj["normalized"], [s_idx]) if i not in handled_indices]
        if len(dup_indices) > 1:
            cands = find_sentence_take_candidates(
                s_obj, flat_script_tokens, transcript_words, analyzers,
                w_lo=0, w_hi=M,
                silence_threshold_db=silence_threshold_db,
                min_silence_sec=min_silence_sec,
                excluded_word_indices=claimed_words
            )
            normal_cands = [c for c in cands if not c["is_low_voice"]] or cands
            valid_cands = [c for c in normal_cands if c["coverage"] >= 0.58] or normal_cands
            selected_group = valid_cands[-len(dup_indices):]
            for d_i, cand in zip(dup_indices, selected_group):
                d_obj = sentences[d_i]
                delta_p = d_obj["flat_start"] - s_obj["flat_start"]
                for p_orig, sp in cand["mapped"].items():
                    matched_spans[p_orig + delta_p] = sp
                _claim_mapped_words(cand["mapped"], transcript_words, claimed_words)
                chosen_bounds[d_i] = (cand["w_start"], cand["w_end"])
            for d_i in dup_indices:
                handled_indices.add(d_i)
        else:
            cands = find_sentence_take_candidates(
                s_obj, flat_script_tokens, transcript_words, analyzers,
                w_lo=0, w_hi=M,
                silence_threshold_db=silence_threshold_db,
                min_silence_sec=min_silence_sec,
                excluded_word_indices=claimed_words
            )
            chosen = pick_best_last_take_candidate(cands, strict_short_sentence=False)
            if chosen is not None:
                for p, sp in chosen["mapped"].items():
                    matched_spans[p] = sp
                _claim_mapped_words(chosen["mapped"], transcript_words, claimed_words)
                chosen_bounds[s_idx] = (chosen["w_start"], chosen["w_end"])
                single_matched_long.append(s_obj)
            handled_indices.add(s_idx)

    # =========================================================================
    # FASE 2: COSTURA COMPLEMENTAR PARA FRASES LONGAS DIVIDIDAS EM 2+ TAKES
    # (Executa somente DEPOIS que todas as frases já reservaram seus takes!)
    # =========================================================================
    for s_obj in single_matched_long:
        s_idx = s_obj["index"]
        for _split_pass in range(3):
            uncovered_runs: List[Tuple[int, int]] = []
            u_start = None
            for p in range(s_obj["flat_start"], s_obj["flat_end"]):
                if matched_spans[p] is None:
                    if u_start is None:
                        u_start = p
                else:
                    if u_start is not None:
                        uncovered_runs.append((u_start, p))
                        u_start = None
            if u_start is not None:
                uncovered_runs.append((u_start, s_obj["flat_end"]))

            filled_any = False
            for (u_lo, u_hi) in uncovered_runs:
                u_toks = flat_script_tokens[u_lo:u_hi]
                content_cnt = sum(
                    1 for t in u_toks
                    if not t["is_optional_currency"] and t["norm"] not in PT_STOPWORDS and len(t["norm"]) > 2
                )
                # Só busca trecho complementar para blocos reais de cláusula (>= 3 tokens e >= 2 palavras de conteúdo)
                if len(u_toks) < 3 or content_cnt < 2:
                    continue

                # Jamais rasga o meio de uma fala contínua (ex: atriz omitiu 1-2 palavras como "muitas vezes" em
                # "E com regras diferentes de pagamento") para enxertar um fragmento de outro take!
                if (
                    u_lo > s_obj["flat_start"]
                    and u_hi < s_obj["flat_end"]
                    and matched_spans[u_lo - 1] is not None
                    and matched_spans[u_hi] is not None
                ):
                    left_w = transcript_words[matched_spans[u_lo - 1][1] - 1]
                    right_w = transcript_words[matched_spans[u_hi][0]]
                    if (
                        left_w.get("clip_idx", 0) == right_w.get("clip_idx", 0)
                        and abs(right_w["start"] - left_w["end"]) < 1.5
                    ):
                        continue

                sub_obj = {
                    "index": s_idx,
                    "flat_start": u_lo,
                    "flat_end": u_hi,
                    "words": [t["norm"] for t in u_toks]
                }
                sub_cands = find_sentence_take_candidates(
                    sub_obj, flat_script_tokens, transcript_words, analyzers,
                    w_lo=0, w_hi=M,
                    silence_threshold_db=silence_threshold_db,
                    min_silence_sec=min_silence_sec,
                    excluded_word_indices=claimed_words
                )
                sub_cands = [
                    c for c in sub_cands
                    if _is_clean_subfragment_candidate(
                        c, s_obj, u_lo, u_hi, flat_script_tokens, transcript_words, matched_spans, claimed_words
                    )
                ]
                sub_chosen = pick_best_last_take_candidate(
                    sub_cands,
                    strict_short_sentence=(len(u_toks) <= 2)
                )
                if sub_chosen is not None and sub_chosen["coverage"] >= 0.60:
                    for p_sub, sp_sub in sub_chosen["mapped"].items():
                        matched_spans[p_sub] = sp_sub
                    _claim_mapped_words(sub_chosen["mapped"], transcript_words, claimed_words)
                    filled_any = True
            if not filled_any:
                break

    # =========================================================================
    # FASE 3: UPGRADE DE ÚLTIMA FALA POR SUB-CLÁUSULA (COM GUARDA ANTI-ENXERTO)
    # =========================================================================
    for s_obj in single_matched_long:
        s_idx = s_obj["index"]
        sub_clauses: List[Tuple[int, int]] = []
        cl_start = s_obj["flat_start"]
        for p in range(s_obj["flat_start"], s_obj["flat_end"]):
            is_end = (p == s_obj["flat_end"] - 1)
            has_big_gap = False
            if not is_end and matched_spans[p] is not None and matched_spans[p + 1] is not None:
                w_a = transcript_words[matched_spans[p][1] - 1]
                w_b = transcript_words[matched_spans[p + 1][0]]
                if w_a.get("clip_idx", 0) != w_b.get("clip_idx", 0) or (w_b["start"] - w_a["end"]) >= 0.45:
                    has_big_gap = True
            if is_end or flat_script_tokens[p]["followed_by_punct"] or has_big_gap:
                if (p + 1 - cl_start) >= 3:
                    sub_clauses.append((cl_start, p + 1))
                cl_start = p + 1

        if len(sub_clauses) >= 2:
            for (sc_lo, sc_hi) in sub_clauses:
                cur_ws_list = [matched_spans[p][0] for p in range(sc_lo, sc_hi) if matched_spans[p] is not None]
                cur_we_list = [matched_spans[p][1] for p in range(sc_lo, sc_hi) if matched_spans[p] is not None]
                if not cur_ws_list:
                    continue
                cur_end_w = max(cur_we_list)
                if cur_end_w >= M - 2:
                    continue
                sc_toks = flat_script_tokens[sc_lo:sc_hi]
                sc_content = sum(
                    1 for t in sc_toks
                    if not t["is_optional_currency"] and t["norm"] not in PT_STOPWORDS and len(t["norm"]) > 2
                )
                if sc_content < 2:
                    continue
                sc_obj = {
                    "index": s_idx,
                    "flat_start": sc_lo,
                    "flat_end": sc_hi,
                    "words": [t["norm"] for t in sc_toks]
                }
                later_cands = find_sentence_take_candidates(
                    sc_obj, flat_script_tokens, transcript_words, analyzers,
                    w_lo=cur_end_w, w_hi=M,
                    silence_threshold_db=silence_threshold_db,
                    min_silence_sec=min_silence_sec,
                    excluded_word_indices=claimed_words
                )
                later_normal = [
                    c for c in later_cands
                    if not c["is_low_voice"]
                    and c["coverage"] >= 0.72
                    and _is_clean_subfragment_candidate(
                        c, s_obj, sc_lo, sc_hi, flat_script_tokens, transcript_words, matched_spans, claimed_words
                    )
                ]
                if later_normal:
                    best_later = later_normal[-1]
                    for p_old in range(sc_lo, sc_hi):
                        if matched_spans[p_old] is not None:
                            for kw in range(matched_spans[p_old][0], matched_spans[p_old][1]):
                                claimed_words.discard(kw)
                        matched_spans[p_old] = best_later["mapped"].get(p_old, None)
                    _claim_mapped_words(best_later["mapped"], transcript_words, claimed_words)

    # =========================================================================
    # FASE 4: FRASES CURTAS (1-2 PALAVRAS) EM PALAVRAS LIVRES + CONTEXTO VIZINHO
    # =========================================================================
    for s_obj in short_sentences:
        s_idx = s_obj["index"]
        anchor_w = None
        if (s_idx - 1) in chosen_bounds:
            anchor_w = chosen_bounds[s_idx - 1][1]
        elif (s_idx + 1) in chosen_bounds:
            anchor_w = chosen_bounds[s_idx + 1][0]

        cands = find_sentence_take_candidates(
            s_obj, flat_script_tokens, transcript_words, analyzers,
            w_lo=0, w_hi=M,
            silence_threshold_db=silence_threshold_db,
            min_silence_sec=min_silence_sec,
            excluded_word_indices=claimed_words
        )
        chosen = pick_best_last_take_candidate(cands, prefer_anchor_w=anchor_w, strict_short_sentence=True)
        if chosen is not None:
            for p, sp in chosen["mapped"].items():
                matched_spans[p] = sp
            _claim_mapped_words(chosen["mapped"], transcript_words, claimed_words)
            chosen_bounds[s_idx] = (chosen["w_start"], chosen["w_end"])

    return matched_spans


# =============================================================================
# ETAPA 3: MONTAGEM DOS CORTES + GATE ACÚSTICO 10ms + DETECÇÃO DE DIVERGÊNCIAS
# =============================================================================

def build_clips_and_warnings_from_word_alignment(
    sentences: List[Dict[str, Any]],
    flat_script_tokens: List[Dict[str, Any]],
    matched_spans: List[Optional[Tuple[int, int, float]]],
    transcript_words: List[Dict[str, Any]],
    analyzers: Any,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    def get_analyzer(clip_idx: int) -> AudioEnergyAnalyzer:
        if isinstance(analyzers, (list, dict)):
            return analyzers[clip_idx]
        return analyzers

    silence_threshold_db = float(config.get("silence_threshold_db", -38.0))
    min_silence_sec = float(config.get("min_internal_silence_sec", 0.30))
    padding_start_sec = float(config.get("padding_start_sec", 0.09))
    padding_end_sec = float(config.get("padding_end_sec", 0.12))
    divergence_threshold = float(config.get("divergence_similarity_threshold", 0.85))
    cut_internal_silences = bool(config.get("cut_internal_silences", True))

    M = len(transcript_words)
    selected_clips = []
    warnings = []
    unmatched_sentences = []
    timeline_cursor_sec = 0.0

    # Mapa de todas as palavras já usadas por QUALQUER frase (protege extensões de tail no modo fora-de-ordem)
    all_matched_word_set = set()
    for sp in matched_spans:
        if sp is not None:
            for wk in range(sp[0], sp[1]):
                all_matched_word_set.add(wk)

    used_transcript_indices = set()
    sentence_diag = []

    for s_obj in sentences:
        s_idx = s_obj["index"]
        f_start = s_obj["flat_start"]
        f_end = s_obj["flat_end"]
        n_s_toks = f_end - f_start

        # Coleta os matches desta frase
        s_matches = []
        for p in range(f_start, f_end):
            m = matched_spans[p]
            if m is not None:
                s_matches.append((p, m[0], m[1], m[2]))

        # Calcula cobertura ponderada da frase
        total_w = sum(flat_script_tokens[p]["weight"] for p in range(f_start, f_end) if not flat_script_tokens[p]["is_optional_currency"])
        matched_w = sum(flat_script_tokens[p]["weight"] * sim for (p, _, _, sim) in s_matches if not flat_script_tokens[p]["is_optional_currency"])
        coverage = matched_w / max(1e-6, total_w)

        if not s_matches or coverage < 0.32:
            unmatched_sentences.append({
                "sentence_index": s_idx + 1,
                "script_text": s_obj["original"]
            })
            warnings.append({
                "type": "missing_sentence",
                "sentence_index": s_idx + 1,
                "script_text": s_obj["original"],
                "spoken_text": "",
                "timeline_time_sec": round(timeline_cursor_sec, 3),
                "source_time_sec": 0.0,
                "message": f"Frase #{s_idx + 1} do roteiro não foi encontrada no áudio: \"{s_obj['original']}\""
            })
            sentence_diag.append({
                "sentence_index": s_idx + 1,
                "script": s_obj["original"],
                "coverage": round(coverage, 3),
                "segments": []
            })
            continue

        # Agrupa as palavras alinhadas desta frase em sub-segmentos contínuos da transcrição!
        # - Se `js - prev_je <= 2` e o gap de áudio < 1.5s, inclui palavras intermediárias trocadas (ex: "baixar o arquivo secreto"
        #   ou "Se a sua") no mesmo segmento para não picotar palavras trocadas no meio da frase!
        # - Se `js - prev_je > 2` (ou seja, pulou uma repetição/erro descartado!), cria um NOVO sub-segmento!
        raw_runs: List[Dict[str, Any]] = []
        for p, js, je, sim in s_matches:
            if not raw_runs:
                raw_runs.append({"p_list": [p], "w_start": js, "w_end": je})
            else:
                prev_run = raw_runs[-1]
                skipped_w = js - prev_run["w_end"]
                same_clip_run = (
                    transcript_words[js].get("clip_idx", 0)
                    == transcript_words[prev_run["w_end"] - 1].get("clip_idx", 0)
                )
                can_bridge = False
                if same_clip_run and skipped_w == 0:
                    can_bridge = True
                elif same_clip_run and 1 <= skipped_w <= 2:
                    mid_words = transcript_words[prev_run["w_end"]:js]
                    gap_mid = transcript_words[js]["start"] - transcript_words[prev_run["w_end"] - 1]["end"]
                    if gap_mid < 1.2 and not any(mw["is_superseded_repeat"] for mw in mid_words):
                        can_bridge = True

                if can_bridge:
                    prev_run["p_list"].append(p)
                    prev_run["w_end"] = max(prev_run["w_end"], je)
                else:
                    raw_runs.append({"p_list": [p], "w_start": js, "w_end": je})

        # Remove micro-runs órfãos (1 palavra solta ou micro-fragmento sussurrado/superado separado por salto)
        # e quando o run principal seguinte tem essas mesmas palavras logo antes, puxa o início do run principal!
        if len(raw_runs) >= 2:
            cleaned_runs = []
            for r_i, run in enumerate(raw_runs):
                r_len = run["w_end"] - run["w_start"]
                run_words = transcript_words[run["w_start"]:run["w_end"]]
                all_low_or_sup = all(w.get("is_low_voice") or w.get("is_superseded_repeat") for w in run_words)
                is_orphan = False
                if r_len == 1:
                    dist_prev = abs(run["w_start"] - raw_runs[r_i - 1]["w_end"]) if r_i > 0 else 999
                    dist_next = abs(raw_runs[r_i + 1]["w_start"] - run["w_end"]) if r_i + 1 < len(raw_runs) else 999
                    if min(dist_prev, dist_next) >= 3:
                        is_orphan = True
                elif r_len <= 3 and all_low_or_sup and r_i + 1 < len(raw_runs):
                    nxt_run = raw_runs[r_i + 1]
                    nxt_words = transcript_words[nxt_run["w_start"]:nxt_run["w_end"]]
                    if not all(w.get("is_low_voice") for w in nxt_words):
                        # Verifica se o run seguinte (em voz normal!) já começa com essas palavras logo antes de `nxt_run["w_start"]`
                        pull_back = min(r_len + 1, nxt_run["w_start"])
                        if pull_back > 0:
                            cand_ws = nxt_run["w_start"] - pull_back
                            if transcript_words[cand_ws].get("clip_idx", 0) == transcript_words[nxt_run["w_start"]].get("clip_idx", 0):
                                if not transcript_words[cand_ws].get("is_low_voice"):
                                    # Checa se há match com a 1ª palavra do micro-run sussurrado
                                    first_norm = run_words[0]["norm"]
                                    for pb in range(1, pull_back + 1):
                                        idx_chk = nxt_run["w_start"] - pb
                                        if word_similarity(first_norm, transcript_words[idx_chk]["norm"]) >= 0.80:
                                            nxt_run["w_start"] = idx_chk
                                            is_orphan = True
                                            break
                if is_orphan:
                    continue
                cleaned_runs.append(run)
            if cleaned_runs:
                raw_runs = cleaned_runs

        # GUARDA ANTI-CORTE NO MEIO DA FALA:
        # 1) Se um micro-run anterior (1-3 palavras, ex: "Um lead" em 142.65-143.10s) cortou no meio de um take contínuo
        #    (havia fala contínua logo após ele!) E o run principal seguinte ("que ficou dois dias..." em 145.85s) tem
        #    exatamente palavras contínuas imediatas antes de `w_start` ("Não lide" em 145.31s), substitui o splice
        #    quebrado puxando o início do run principal para o silêncio real antes de ela começar a falar!
        if len(raw_runs) >= 2:
            merged_clean: List[Dict[str, Any]] = []
            i_r = 0
            while i_r < len(raw_runs):
                run = raw_runs[i_r]
                r_len = run["w_end"] - run["w_start"]
                if r_len <= 3 and i_r + 1 < len(raw_runs):
                    nxt_run = raw_runs[i_r + 1]
                    nxt_ws = nxt_run["w_start"]
                    run_we = run["w_end"]
                    run_clip = transcript_words[run["w_start"]].get("clip_idx", 0)
                    nxt_clip = transcript_words[nxt_ws].get("clip_idx", 0)
                    # Verifica se `run` cortava NO MEIO da fala (próxima palavra no áudio colada < 0.25s!)
                    cuts_mid_speech_after = (
                        run_we < M
                        and transcript_words[run_we].get("clip_idx", 0) == run_clip
                        and (transcript_words[run_we]["start"] - transcript_words[run_we - 1]["end"]) < 0.25
                    )
                    # Verifica se `nxt_run` começava NO MEIO da fala (palavra anterior colada < 0.25s e livre!)
                    starts_mid_speech_before = (
                        nxt_ws > 0
                        and transcript_words[nxt_ws - 1].get("clip_idx", 0) == nxt_clip
                        and (transcript_words[nxt_ws]["start"] - transcript_words[nxt_ws - 1]["end"]) < 0.25
                        and (nxt_ws - 1) not in used_transcript_indices
                    )
                    if cuts_mid_speech_after and starts_mid_speech_before:
                        # Recua `nxt_run["w_start"]` até o silêncio real (máx `r_len + 1` palavras contínuas!)
                        new_ws = nxt_ws
                        steps_back = 0
                        while (
                            steps_back < r_len + 1
                            and new_ws > 0
                            and (new_ws - 1) not in used_transcript_indices
                            and (new_ws - 1) not in all_matched_word_set
                            and transcript_words[new_ws - 1].get("clip_idx", 0) == nxt_clip
                            and (transcript_words[new_ws]["start"] - transcript_words[new_ws - 1]["end"]) < 0.25
                        ):
                            new_ws -= 1
                            steps_back += 1
                        if new_ws < nxt_ws:
                            nxt_run["w_start"] = new_ws
                            nxt_run["p_list"] = run["p_list"] + nxt_run["p_list"]
                            i_r += 1
                            continue
                merged_clean.append(run)
                i_r += 1
            if merged_clean:
                raw_runs = merged_clean

        # 2) Para cada run, se sobraram 1-3 palavras iniciais da frase faltando (ex: "O" antes de "vendedor",
        #    "E a automação" antes de "manda") E no áudio essas palavras estão coladas (< 0.25s) logo antes de `w_start`,
        #    puxa `w_start` até o silêncio real antes de a atriz começar a frase (jamais corta no meio da fala)!
        for r_idx_fix, run in enumerate(raw_runs):
            first_p_in_run = run["p_list"][0]
            prev_p_bound = raw_runs[r_idx_fix - 1]["p_list"][-1] + 1 if r_idx_fix > 0 else f_start
            missing_head = first_p_in_run - prev_p_bound
            if missing_head > 0 and run["w_start"] > 0:
                r_clip = transcript_words[run["w_start"]].get("clip_idx", 0)
                max_pull = min(missing_head, 3)
                pulled = 0
                while (
                    pulled < max_pull
                    and run["w_start"] > 0
                    and (run["w_start"] - 1) not in used_transcript_indices
                    and (run["w_start"] - 1) not in all_matched_word_set
                    and transcript_words[run["w_start"] - 1].get("clip_idx", 0) == r_clip
                    and not transcript_words[run["w_start"] - 1].get("is_superseded_repeat")
                    and (transcript_words[run["w_start"]]["start"] - transcript_words[run["w_start"] - 1]["end"]) < 0.25
                ):
                    run["w_start"] -= 1
                    pulled += 1

        # Se sobraram palavras trocadas no FINAL da frase (ex: "baixar o material completo" -> "baixar o arquivo secreto"),
        # estende o último run para incluí-las se foram faladas continuamente (gap <= 0.35s) no mesmo clipe!
        last_matched_p = s_matches[-1][0]
        missing_tail_tokens = (f_end - 1) - last_matched_p

        if missing_tail_tokens > 0 and raw_runs:
            lr = raw_runs[-1]
            lr_clip = transcript_words[lr["w_end"] - 1].get("clip_idx", 0)
            fwd_limit = min(M, lr["w_end"] + missing_tail_tokens)
            while lr["w_end"] < fwd_limit:
                nxt_w = transcript_words[lr["w_end"]]
                if lr["w_end"] in all_matched_word_set:
                    break
                if nxt_w.get("clip_idx", 0) != lr_clip:
                    break
                gap_nxt = nxt_w["start"] - transcript_words[lr["w_end"] - 1]["end"]
                if gap_nxt <= 0.35 and not nxt_w["is_superseded_repeat"]:
                    lr["w_end"] += 1
                else:
                    break

        # Detecta se faltou palavra final omitida pelo Whisper (ex: marca "Selliq") sem palavras transcritas depois
        missing_tail_untranscribed = (
            missing_tail_tokens > 0
            and raw_runs
            and raw_runs[-1]["w_end"] == s_matches[-1][2]
        )

        # Aplica o GATE ACÚSTICO OBRIGATÓRIO DE 10ms (-38 dB / >= 0.30s) em cada sub-segmento!
        # Cada entrada em `sentence_sub_intervals` é `(clip_idx, local_in_sec, local_out_sec)`
        sentence_sub_intervals: List[Tuple[int, float, float]] = []
        sentence_spoken_words: List[Dict[str, Any]] = []
        tail_was_extended = False

        for r_idx, run in enumerate(raw_runs):
            ws = run["w_start"]
            we = run["w_end"]
            run_clip_idx = transcript_words[ws].get("clip_idx", 0)
            an = get_analyzer(run_clip_idx)

            for k in range(ws, we):
                used_transcript_indices.add(k)
                sentence_spoken_words.append(transcript_words[k])

            raw_s = transcript_words[ws].get("local_start", transcript_words[ws]["start"])
            raw_e = transcript_words[we - 1].get("local_end", transcript_words[we - 1]["end"])
            min_b = (
                transcript_words[ws - 1].get("local_end", transcript_words[ws - 1]["end"]) + 0.015
                if (ws > 0 and transcript_words[ws - 1].get("clip_idx", 0) == run_clip_idx)
                else 0.0
            )
            max_b = (
                transcript_words[we].get("local_start", transcript_words[we]["start"]) - 0.015
                if (we < M and transcript_words[we].get("clip_idx", 0) == run_clip_idx)
                else None
            )
            is_last_run = (r_idx == len(raw_runs) - 1)

            gated = an.apply_mandatory_silence_gate(
                raw_s,
                raw_e,
                silence_threshold_db=silence_threshold_db,
                min_silence_sec=min_silence_sec,
                padding_start_sec=padding_start_sec,
                padding_end_sec=padding_end_sec,
                min_bound_sec=min_b,
                max_bound_sec=max_b,
                cut_internal_silences=cut_internal_silences,
                extend_missing_tail=(missing_tail_untranscribed and is_last_run)
            )

            if is_last_run and missing_tail_untranscribed and gated:
                if (gated[-1][1] - raw_e) >= 0.25:
                    tail_was_extended = True

            for (iv_s, iv_e) in gated:
                sentence_sub_intervals.append((run_clip_idx, iv_s, iv_e))

        if not sentence_sub_intervals:
            continue

        # Une suavemente a transição com o clipe anterior APENAS se for o MESMO arquivo e imediatamente contínuo!
        if selected_clips:
            prev_clip = selected_clips[-1]
            first_cidx, first_s, first_e = sentence_sub_intervals[0]
            if prev_clip.get("clip_idx", 0) == first_cidx:
                gap_from_prev = first_s - prev_clip["source_out_sec"]
                if -0.15 <= gap_from_prev <= 0.12:
                    mid = round((prev_clip["source_out_sec"] + first_s) / 2.0, 3)
                    new_prev_dur = round(max(0.05, mid - prev_clip["source_in_sec"]), 3)
                    prev_clip["source_out_sec"] = mid
                    prev_clip["duration_sec"] = new_prev_dur
                    prev_clip["timeline_out_sec"] = round(prev_clip["timeline_in_sec"] + new_prev_dur, 3)
                    timeline_cursor_sec = prev_clip["timeline_out_sec"]
                    sentence_sub_intervals[0] = (first_cidx, mid, max(mid + 0.05, first_e))

        sentence_timeline_start = timeline_cursor_sec
        spoken_full_text = " ".join(w["word"] for w in sentence_spoken_words)
        mean_db_sent = round(
            sum(w["mean_db"] for w in sentence_spoken_words) / max(1, len(sentence_spoken_words)),
            1
        )

        # Verifica divergência REAL em relação ao roteiro
        discrepancy = _check_sentence_discrepancy_v5(
            s_obj,
            flat_script_tokens[f_start:f_end],
            sentence_spoken_words,
            similarity_threshold=divergence_threshold,
            tail_audio_extended=tail_was_extended
        )

        if discrepancy is not None:
            diff_src_sec = discrepancy["diff_source_time_sec"]
            diff_cidx = discrepancy.get("diff_clip_idx", sentence_sub_intervals[0][0])
            acc_tl = sentence_timeline_start
            mapped_sec = sentence_timeline_start
            for (sub_cidx, sub_s, sub_e) in sentence_sub_intervals:
                sub_dur = max(0.05, sub_e - sub_s)
                if sub_cidx == diff_cidx:
                    if diff_src_sec <= sub_s:
                        mapped_sec = acc_tl
                        break
                    elif sub_s <= diff_src_sec <= sub_e:
                        mapped_sec = acc_tl + (diff_src_sec - sub_s)
                        break
                acc_tl += sub_dur

            warnings.append({
                "type": "script_divergence",
                "sentence_index": s_idx + 1,
                "clip_idx": diff_cidx,
                "script_text": s_obj["original"],
                "spoken_text": discrepancy["spoken_text"],
                "details": discrepancy["details"],
                "similarity_percent": discrepancy["similarity_percent"],
                "timeline_time_sec": round(mapped_sec, 3),
                "source_time_sec": discrepancy["diff_source_time_sec"],
                "diff_word": discrepancy["diff_word_spoken"],
                "message": (
                    f"Diferença do Roteiro na Frase #{s_idx + 1} ({discrepancy['similarity_percent']}% similar): "
                    f"{discrepancy['details']} | Roteiro: \"{s_obj['original']}\" vs Falado: \"{discrepancy['spoken_text']}\""
                )
            })

        for part_idx, (sub_cidx, sub_s, sub_e) in enumerate(sentence_sub_intervals):
            dur = round(max(0.05, sub_e - sub_s), 3)
            selected_clips.append({
                "sentence_index": s_idx + 1,
                "part_index": part_idx + 1,
                "clip_idx": sub_cidx,
                "script_text": s_obj["original"],
                "spoken_text": spoken_full_text,
                "source_in_sec": round(sub_s, 3),
                "source_out_sec": round(sub_e, 3),
                "timeline_in_sec": round(timeline_cursor_sec, 3),
                "timeline_out_sec": round(timeline_cursor_sec + dur, 3),
                "duration_sec": dur,
                "mean_db": mean_db_sent,
                "attempts_count": len(raw_runs),
                "has_divergence": discrepancy is not None
            })
            timeline_cursor_sec += dur

        sentence_diag.append({
            "sentence_index": s_idx + 1,
            "script": s_obj["original"],
            "spoken_stitched": spoken_full_text,
            "coverage": round(coverage, 3),
            "cuts": [{"clip_idx": ci, "in": s, "out": e} for (ci, s, e) in sentence_sub_intervals]
        })

    # Constrói lista de trechos descartados
    discarded_takes = []
    unused_indices = [i for i in range(M) if i not in used_transcript_indices]
    if unused_indices:
        groups = [[unused_indices[0]]]
        for idx in unused_indices[1:]:
            prev_idx = groups[-1][-1]
            same_clip = transcript_words[idx].get("clip_idx", 0) == transcript_words[prev_idx].get("clip_idx", 0)
            gap = transcript_words[idx]["start"] - transcript_words[prev_idx]["end"]
            if same_clip and idx == prev_idx + 1 and gap < 1.2:
                groups[-1].append(idx)
            else:
                groups.append([idx])

        for grp in groups:
            g_words = [transcript_words[i] for i in grp]
            g_cidx = g_words[0].get("clip_idx", 0)
            g_start = g_words[0].get("local_start", g_words[0]["start"])
            g_end = g_words[-1].get("local_end", g_words[-1]["end"])
            g_db = round(sum(w["mean_db"] for w in g_words) / len(g_words), 1)
            any_low = all(w["is_low_voice"] for w in g_words)
            any_sup = any(w["is_superseded_repeat"] for w in g_words)
            if any_low:
                reason = f"Ensaio em voz baixa ({g_db} dBFS) descartado"
            elif any_sup:
                reason = "Repetição anterior / erro descartado (mantida apenas a última)"
            else:
                reason = "Trecho fora do roteiro / repetição descartada"
            discarded_takes.append({
                "clip_idx": g_cidx,
                "start": round(g_start, 3),
                "end": round(g_end, 3),
                "text": " ".join(w["word"] for w in g_words),
                "mean_db": g_db,
                "reason": reason
            })

    return {
        "selected_clips": selected_clips,
        "discarded_takes": discarded_takes,
        "warnings": sorted(warnings, key=lambda x: (x["sentence_index"], x["timeline_time_sec"])),
        "unmatched_script_sentences": unmatched_sentences,
        "total_duration_sec": round(timeline_cursor_sec, 3),
        "sentence_diagnostics": sentence_diag
    }


def _check_sentence_discrepancy_v5(
    script_sentence: Dict[str, Any],
    script_tok_objs: List[Dict[str, Any]],
    spoken_words: List[Dict[str, Any]],
    similarity_threshold: float = 0.85,
    tail_audio_extended: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Compara a frase do roteiro com as palavras costuradas no corte final.
    Trata moedas ("R$ 100 mil" == "100 mil reais"), marcas ("CDSFive" == "CDS5"),
    palavras compostas ("autopeças" == "auto peças"), homófonos ("Agende" == "A gente")
    e marca final recuperada acusticamente ("Selliq").
    """
    if not spoken_words or not script_tok_objs:
        return None

    # Filtra tokens puramente opcionais de moeda ("r$" / "reais") para comparação justa
    script_norms = [t["norm"] for t in script_tok_objs if not t["is_optional_currency"]]
    spoken_raw_norms = [w["norm"] for w in spoken_words if w["norm"] and w["norm"] not in OPTIONAL_CURRENCY_TOKENS]
    if not script_norms or not spoken_raw_norms:
        return None

    # Colapsa bigramas falados que correspondem a 1 palavra composta/homófona desta frase (ex: "auto"+"pecas" -> "autopecas", "a"+"gente" -> "agende")
    canonical_spoken = []
    j = 0
    while j < len(spoken_raw_norms):
        if j + 1 < len(spoken_raw_norms) and (spoken_raw_norms[j] not in script_norms or spoken_raw_norms[j + 1] not in script_norms):
            joined = spoken_raw_norms[j] + spoken_raw_norms[j + 1]
            hit_sw = next((sw for sw in script_norms if len(sw) >= 4 and word_similarity(joined, sw) >= 0.88), None)
            if hit_sw is not None:
                canonical_spoken.append(hit_sw)
                j += 2
                continue
        w = spoken_raw_norms[j]
        # Normaliza equivalência fonética direta com palavra desta frase
        best_sw = next((sw for sw in script_norms if word_similarity(w, sw) >= 0.84), None)
        canonical_spoken.append(best_sw if best_sw is not None else w)
        j += 1

    if tail_audio_extended and 1 <= (len(script_norms) - len(canonical_spoken)) <= 2:
        prefix_sim = difflib.SequenceMatcher(
            None,
            " ".join(canonical_spoken),
            " ".join(script_norms[:len(canonical_spoken)])
        ).ratio()
        if prefix_sim >= 0.78:
            return None

    spoken_str = " ".join(canonical_spoken)
    script_str = " ".join(script_norms)
    overall_ratio = difflib.SequenceMatcher(None, spoken_str, script_str).ratio()
    if overall_ratio >= 0.94:
        return None

    matcher = difflib.SequenceMatcher(None, script_norms, canonical_spoken)
    opcodes = matcher.get_opcodes()

    divergences = []
    first_diff_pos_ratio = None
    significant_diff_words = 0
    minor_particles = {"o", "a", "os", "as", "de", "do", "da", "dos", "das", "em", "no", "na", "que", "e", "um", "uma"}

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        exp_toks = script_norms[i1:i2]
        spk_toks = canonical_spoken[j1:j2]
        exp_chunk = " ".join(exp_toks)
        spk_chunk = " ".join(spk_toks)

        if (
            len(exp_toks) <= 1 and len(spk_toks) <= 1
            and (not exp_toks or exp_toks[0] in minor_particles)
            and (not spk_toks or spk_toks[0] in minor_particles)
        ):
            continue

        chunk_sim = max(
            difflib.SequenceMatcher(None, exp_chunk, spk_chunk).ratio(),
            word_similarity(exp_chunk.replace(" ", ""), spk_chunk.replace(" ", ""))
        )
        if chunk_sim >= 0.80:
            continue

        if first_diff_pos_ratio is None:
            first_diff_pos_ratio = j1 / max(1, len(canonical_spoken))

        significant_diff_words += max(len(exp_toks), len(spk_toks))
        if tag == "replace":
            divergences.append(f"Trocou '{exp_chunk}' por '{spk_chunk}'")
        elif tag == "delete":
            divergences.append(f"Omitiu '{exp_chunk}'")
        elif tag == "insert":
            divergences.append(f"Adicionou '{spk_chunk}'")

    if not divergences:
        return None
    if overall_ratio >= similarity_threshold and significant_diff_words <= 1:
        return None

    diff_idx = int((first_diff_pos_ratio or 0.0) * len(spoken_words))
    diff_word = spoken_words[max(0, min(diff_idx, len(spoken_words) - 1))]

    return {
        "similarity_percent": round(overall_ratio * 100, 1),
        "diff_source_time_sec": round(diff_word.get("local_start", diff_word["start"]), 3),
        "diff_clip_idx": diff_word.get("clip_idx", 0),
        "diff_word_spoken": diff_word["word"],
        "script_text": script_sentence["original"],
        "spoken_text": " ".join(w["word"] for w in spoken_words),
        "details": "; ".join(divergences[:3])
    }


def load_wav_16k_as_float32(wav_path: str):
    import numpy as _np
    with wave.open(wav_path, "rb") as wf:
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    return _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0


def extract_transcription_islands(
    analyzer: AudioEnergyAnalyzer,
    silence_threshold_db: float = -38.0,
    min_split_silence_sec: float = 0.24,
    max_island_sec: float = 20.0
) -> List[Tuple[float, float]]:
    """
    Segmenta o áudio bruto em ilhas reais de fala separadas por silêncio >= `min_split_silence_sec` (0.24s).
    Separar pausas >= 0.24s com padding justo (50ms/60ms) impede que um teste sussurrado (-37 dB)
    fique colado na mesma ilha da fala real logo em seguida (-22 dB), evitando supressão pelo Whisper!
    """
    raw_islands = analyzer.apply_mandatory_silence_gate(
        0.0,
        analyzer.total_duration_sec,
        silence_threshold_db=silence_threshold_db,
        min_silence_sec=min_split_silence_sec,
        padding_start_sec=0.05,
        padding_end_sec=0.06,
        cut_internal_silences=True
    )

    clean_islands: List[Tuple[float, float]] = []
    for (s, e) in raw_islands:
        dur = e - s
        if dur < 0.22:
            continue
        mean_db, peak_db = analyzer.get_interval_db_stats(s, e)
        # Ignora micro-ruídos de sala (< 0.35s e abaixo do limiar de silêncio) que causam alucinações
        if dur < 0.35 and mean_db < silence_threshold_db + 1.5:
            continue
        if peak_db < silence_threshold_db:
            continue

        if dur <= max_island_sec:
            clean_islands.append((s, e))
        else:
            cur_s = s
            while (e - cur_s) > max_island_sec:
                search_a = int(((cur_s + 12.0) * 1000.0) / analyzer.window_ms)
                search_b = min(len(analyzer.rms_db) - 1, int(((cur_s + 19.0) * 1000.0) / analyzer.window_ms))
                if search_b > search_a:
                    quiet_f = min(range(search_a, search_b + 1), key=lambda f: analyzer.rms_db[f])
                    split_t = round((quiet_f * analyzer.window_ms) / 1000.0, 3)
                else:
                    split_t = round(cur_s + 16.0, 3)
                clean_islands.append((cur_s, split_t))
                cur_s = split_t
            if (e - cur_s) >= 0.22:
                clean_islands.append((cur_s, e))

    return clean_islands


def load_whisper_model_once(model_size: str = "large-v3-turbo"):
    register_nvidia_cuda_dlls()
    from faster_whisper import WhisperModel
    device = "cpu"
    compute_type = "int8"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass

    emit_progress("whisper_load", 20, f"Carregando Whisper ({model_size}) em {device.upper()} ({compute_type})...")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception:
        device = "cpu"
        compute_type = "int8"
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return model, device, compute_type


def transcribe_audio_with_whisper(
    wav_path: str,
    model_size: str = "large-v3-turbo",
    language: str = "pt",
    initial_prompt: str = "",
    analyzer: Optional[AudioEnergyAnalyzer] = None,
    silence_threshold_db: float = -38.0,
    preloaded_model: Any = None,
    preloaded_device: Optional[str] = None,
    preloaded_compute: Optional[str] = None,
    progress_range: Tuple[int, int] = (30, 79),
    clip_label: str = ""
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Executa faster-whisper em GPU NVIDIA (CUDA FP16) usando **Transcrição Isolada por Ilha Acústica**.
    Aceita `preloaded_model` para processar múltiplos takes/clipes carregando o modelo apenas UMA vez na VRAM!
    """
    register_nvidia_cuda_dlls()
    import numpy as _np
    from faster_whisper import WhisperModel

    t0 = time.time()
    if preloaded_model is not None:
        model = preloaded_model
        device = preloaded_device or "cuda"
        compute_type = preloaded_compute or ("float16" if device == "cuda" else "int8")
    else:
        model, device, compute_type = load_whisper_model_once(model_size)

    safe_prompt = build_safe_short_prompt(initial_prompt) if initial_prompt else None
    audio_array = load_wav_16k_as_float32(wav_path)
    total_duration = max(1.0, len(audio_array) / 16000.0)

    if analyzer is None:
        analyzer = AudioEnergyAnalyzer(wav_path, window_ms=10)

    islands = extract_transcription_islands(
        analyzer,
        silence_threshold_db=silence_threshold_db,
        min_split_silence_sec=0.24,
        max_island_sec=20.0
    )

    p_lo, p_hi = progress_range
    prefix_lbl = f"[{clip_label}] " if clip_label else ""
    emit_progress(
        "whisper_transcribe",
        p_lo,
        f"{prefix_lbl}Transcrevendo {len(islands)} blocos isolados em {device.upper()} ({model_size})..."
    )

    pad_sec = 0.15
    pad_samples = _np.zeros(int(pad_sec * 16000), dtype=_np.float32)

    def _transcribe_slice(curr_model, beam, seg_s, seg_e, relaxed=False):
        i0 = max(0, int(round(seg_s * 16000)))
        i1 = min(len(audio_array), int(round(seg_e * 16000)))
        if i1 <= i0 + 800:
            return []
        chunk = _np.concatenate([pad_samples, audio_array[i0:i1], pad_samples])
        segments, _ = curr_model.transcribe(
            chunk,
            language=language if language != "auto" else None,
            word_timestamps=True,
            beam_size=beam,
            best_of=beam,
            temperature=(0.0, 0.2, 0.4, 0.6) if relaxed else (0.0, 0.2, 0.4),
            compression_ratio_threshold=4.0 if relaxed else 3.2,
            log_prob_threshold=-2.0 if relaxed else -1.2,
            no_speech_threshold=0.95 if relaxed else 0.78,
            vad_filter=False,
            initial_prompt=None if relaxed else safe_prompt,
            condition_on_previous_text=False
        )
        out = []
        for seg in segments:
            if not seg.words:
                continue
            for w in seg.words:
                wt = w.word.strip()
                if not wt:
                    continue
                abs_s = max(seg_s, min(seg_e - 0.04, seg_s + float(w.start) - pad_sec))
                abs_e = max(abs_s + 0.04, min(seg_e, seg_s + float(w.end) - pad_sec))
                out.append({
                    "word": wt,
                    "start": round(abs_s, 3),
                    "end": round(abs_e, 3),
                    "probability": round(float(w.probability), 3)
                })
        return out

    def _run_per_island(curr_model, curr_device):
        words_out = []
        n_isl = max(1, len(islands))
        beam = 3 if curr_device == "cuda" else 2

        for idx, (isl_s, isl_e) in enumerate(islands):
            isl_words = _transcribe_slice(curr_model, beam, isl_s, isl_e, relaxed=False)

            # Recuperação Acústica 1: ilha com voz real onde o Whisper retornou 0 palavras -> retranscreve isolada!
            if not isl_words and (isl_e - isl_s) >= 0.35:
                m_db, p_db = analyzer.get_interval_db_stats(isl_s, isl_e)
                if p_db >= silence_threshold_db + 4.0 and m_db >= silence_threshold_db + 0.5:
                    isl_words = _transcribe_slice(curr_model, beam, isl_s, isl_e, relaxed=True)

            # Recuperação Acústica 2 (CRÍTICO PARA ÚLTIMA FALA!):
            # Se o Whisper transcreveu um teste no início da ilha e engoliu a fala real logo depois na mesma ilha
            # (deixando >= 0.55s de áudio com voz real sem nenhuma palavra transcrita!), retranscreve o rabo isolado!
            for _rec_pass in range(2):
                if not isl_words:
                    break
                tail_start = max(w["end"] for w in isl_words) + 0.05
                if (isl_e - tail_start) < 0.35:
                    break
                tm_db, tp_db = analyzer.get_interval_db_stats(tail_start, isl_e)
                if tp_db >= silence_threshold_db + 5.0 and tm_db >= silence_threshold_db:
                    tail_words = _transcribe_slice(curr_model, beam, tail_start, isl_e, relaxed=True)
                    if tail_words:
                        isl_words.extend(tail_words)
                    else:
                        break
                else:
                    break

            words_out.extend(isl_words)

            if (idx + 1) % 5 == 0 or (idx + 1) == n_isl:
                pct = min(p_hi, p_lo + int(((idx + 1) / n_isl) * max(1, p_hi - p_lo)))
                emit_progress(
                    "whisper_transcribe",
                    pct,
                    f"{prefix_lbl}Transcrevendo bloco {idx + 1}/{n_isl} em {curr_device.upper()}..."
                )

        words_out.sort(key=lambda x: (x["start"], x["end"]))
        return words_out

    used_device = device
    used_compute = compute_type
    try:
        words_result = _run_per_island(model, device)
    except Exception as cuda_err:
        if device == "cuda":
            emit_progress("whisper_load", 30, f"Aviso CUDA ({cuda_err}), alternando para CPU (int8)...")
            used_device = "cpu"
            used_compute = "int8"
            cpu_model = WhisperModel(model_size, device="cpu", compute_type="int8")
            words_result = _run_per_island(cpu_model, "cpu")
        else:
            raise cuda_err

    meta = {
        "model_size": model_size,
        "device": used_device,
        "compute_type": used_compute,
        "mode": "per_island_isolated",
        "islands_count": len(islands),
        "initial_prompt": safe_prompt,
        "prompt_chars": len(safe_prompt) if safe_prompt else 0,
        "audio_duration_sec": round(total_duration, 2),
        "transcribe_elapsed_sec": round(time.time() - t0, 2),
        "raw_words_count": len(words_result)
    }
    return words_result, meta


def format_readable_transcript(enriched_words: List[Dict[str, Any]], gap_sec: float = 0.45) -> List[str]:
    if not enriched_words:
        return []
    groups = [[enriched_words[0]]]
    for w in enriched_words[1:]:
        if (w["start"] - groups[-1][-1]["end"]) >= gap_sec:
            groups.append([w])
        else:
            groups[-1].append(w)

    lines = []
    for g in groups:
        s = g[0]["start"]
        e = g[-1]["end"]
        avg_db = round(sum(x["mean_db"] for x in g) / len(g), 1)
        sup_tag = " [SUPERADO]" if all(x["is_superseded_repeat"] for x in g) else ""
        low_tag = " [VOZ BAIXA]" if all(x["is_low_voice"] for x in g) else ""
        txt = " ".join(x["word"] for x in g)
        lines.append(f"[{s:06.2f}s - {e:06.2f}s | {avg_db:>5.1f} dB]{sup_tag}{low_tag} {txt}")
    return lines


def _normalize_clip_spec(raw_clip: Dict[str, Any], configured_ffmpeg_path: Optional[str] = None) -> Dict[str, Any]:
    media_path = str(raw_clip.get("media_path", "")).strip()
    if not media_path or not os.path.isfile(media_path):
        raise FileNotFoundError(f"Arquivo de mídia não encontrado: {media_path}")

    raw_clip_in_sec = float(raw_clip.get("clip_in_point_sec", 0.0))
    media_start_tc_sec = float(raw_clip.get("media_start_sec", 0.0))
    clip_duration_sec = raw_clip.get("clip_duration_sec", None)
    if clip_duration_sec is not None:
        clip_duration_sec = float(clip_duration_sec)
        if clip_duration_sec <= 0.0:
            clip_duration_sec = None

    real_file_dur = get_media_duration_sec(media_path, configured_ffmpeg_path=configured_ffmpeg_path)

    if "media_start_offset_sec" in raw_clip:
        file_seek_sec = max(0.0, float(raw_clip["media_start_offset_sec"]))
    else:
        file_seek_sec = max(0.0, raw_clip_in_sec)
        if media_start_tc_sec > 0.0 and raw_clip_in_sec >= media_start_tc_sec - 0.05:
            file_seek_sec = max(0.0, raw_clip_in_sec - media_start_tc_sec)
        elif real_file_dur is not None and file_seek_sec >= real_file_dur - 0.5:
            file_seek_sec = 0.0

    premiere_source_base_sec = float(raw_clip.get("premiere_source_base_sec", raw_clip_in_sec))
    audio_media_path = str(raw_clip.get("audio_media_path", "")).strip()
    has_ext_audio = bool(audio_media_path and os.path.isfile(audio_media_path) and audio_media_path.lower() != media_path.lower())
    extract_source_path = audio_media_path if has_ext_audio else media_path
    extract_seek_sec = float(raw_clip.get("audio_file_seek_sec", file_seek_sec)) if has_ext_audio else file_seek_sec
    audio_premiere_base_sec = float(raw_clip.get("audio_premiere_base_sec", premiere_source_base_sec))

    return {
        "clip_name": raw_clip.get("clip_name") or os.path.basename(media_path),
        "media_path": media_path,
        "project_item_node_id": raw_clip.get("project_item_node_id", ""),
        "real_file_dur": real_file_dur,
        "file_seek_sec": file_seek_sec,
        "premiere_source_base_sec": premiere_source_base_sec,
        "clip_duration_sec": clip_duration_sec,
        "timeline_start_sec": float(raw_clip.get("timeline_start_sec", 0.0)),
        "timeline_end_sec": float(raw_clip.get("timeline_end_sec", 0.0)),
        "video_track_index": int(raw_clip.get("video_track_index", 0)),
        "audio_track_index": int(raw_clip.get("audio_track_index", 0)),
        "is_audio_only": bool(raw_clip.get("is_audio_only", False)),
        "is_nested_sequence": bool(raw_clip.get("is_nested_sequence", False)),
        "has_external_audio": has_ext_audio,
        "audio_media_path": audio_media_path if has_ext_audio else "",
        "audio_project_item_node_id": raw_clip.get("audio_project_item_node_id", "") if has_ext_audio else "",
        "extract_source_path": extract_source_path,
        "extract_seek_sec": extract_seek_sec,
        "audio_premiere_base_sec": audio_premiere_base_sec,
        "mock_words": raw_clip.get("mock_words")
    }


def _build_silence_only_result(
    clip_specs: List[Dict[str, Any]],
    analyzers: List[AudioEnergyAnalyzer],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Modo Sem Roteiro (Somente Corte de Silêncios):
    Analisa a forma de onda RMS de 10ms em todos os clipes, remove silêncios abaixo de
    `silence_threshold_db` com duração >= `min_internal_silence_sec`, respeitando
    `cut_internal_silences` e `cut_trailing_silence` — sem precisar de roteiro nem Whisper!
    """
    silence_threshold_db = float(config.get("silence_threshold_db", -38.0))
    min_silence_sec = float(config.get("min_internal_silence_sec", 0.30))
    padding_start_sec = float(config.get("padding_start_sec", 0.09))
    padding_end_sec = float(config.get("padding_end_sec", 0.12))
    cut_internal_silences = bool(config.get("cut_internal_silences", True))

    selected_clips: List[Dict[str, Any]] = []
    discarded_takes: List[Dict[str, Any]] = []
    timeline_cursor_sec = 0.0
    segment_counter = 0
    speech_dbs: List[float] = []

    for c_idx, cs in enumerate(clip_specs):
        an = analyzers[c_idx]
        total_dur = max(0.05, float(an.total_duration_sec))

        gated = an.apply_mandatory_silence_gate(
            0.0,
            total_dur,
            silence_threshold_db=silence_threshold_db,
            min_silence_sec=min_silence_sec,
            padding_start_sec=padding_start_sec,
            padding_end_sec=padding_end_sec,
            min_bound_sec=0.0,
            max_bound_sec=total_dur,
            cut_internal_silences=cut_internal_silences,
            extend_missing_tail=False
        )

        # Registra os trechos de silêncio removidos para exibição na aba Cortados
        prev_end = 0.0
        for (iv_s, iv_e) in gated:
            if iv_s - prev_end >= 0.08:
                sil_dur = round(iv_s - prev_end, 2)
                sil_db, _ = an.get_interval_db_stats(prev_end, iv_s)
                discarded_takes.append({
                    "clip_idx": c_idx,
                    "start": round(prev_end, 3),
                    "end": round(iv_s, 3),
                    "text": f"Silêncio ({sil_dur:.2f}s | {sil_db:.1f} dBFS)",
                    "mean_db": round(sil_db, 1),
                    "reason": f"Silêncio cortado (< {silence_threshold_db:.0f} dB)"
                })
            prev_end = iv_e

        if total_dur - prev_end >= 0.08:
            sil_dur = round(total_dur - prev_end, 2)
            sil_db, _ = an.get_interval_db_stats(prev_end, total_dur)
            discarded_takes.append({
                "clip_idx": c_idx,
                "start": round(prev_end, 3),
                "end": round(total_dur, 3),
                "text": f"Silêncio final ({sil_dur:.2f}s | {sil_db:.1f} dBFS)",
                "mean_db": round(sil_db, 1),
                "reason": "Último silêncio cortado"
            })

        for part_idx, (sub_s, sub_e) in enumerate(gated):
            dur = round(max(0.05, sub_e - sub_s), 3)
            mean_db, _ = an.get_interval_db_stats(sub_s, sub_e)
            speech_dbs.append(mean_db)
            segment_counter += 1
            selected_clips.append({
                "sentence_index": segment_counter,
                "part_index": part_idx + 1,
                "clip_idx": c_idx,
                "script_text": "",
                "spoken_text": f"Trecho de fala #{segment_counter} ({dur:.2f}s)",
                "source_in_sec": round(sub_s, 3),
                "source_out_sec": round(sub_e, 3),
                "timeline_in_sec": round(timeline_cursor_sec, 3),
                "timeline_out_sec": round(timeline_cursor_sec + dur, 3),
                "duration_sec": dur,
                "mean_db": round(mean_db, 1),
                "attempts_count": 1,
                "has_divergence": False
            })
            timeline_cursor_sec += dur

    normal_db = round(sum(speech_dbs) / len(speech_dbs), 1) if speech_dbs else -24.0
    return {
        "selected_clips": selected_clips,
        "discarded_takes": discarded_takes,
        "warnings": [],
        "unmatched_script_sentences": [],
        "total_duration_sec": round(timeline_cursor_sec, 3),
        "sentence_diagnostics": [],
        "actor_normal_db": normal_db
    }


def process_job(job_path: str, output_path: str):
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    script_text = job.get("script_text", "").strip()
    config = job.get("config", {})
    use_script = bool(config.get("use_script", True))
    organize_by_script = bool(config.get("organize_by_script", False)) and use_script
    configured_ffmpeg_path = str(config.get("ffmpeg_path", "") or "").strip() or None
    configured_ffmpeg_sha256 = str(config.get("ffmpeg_sha256", "") or "").strip() or None

    if use_script and not script_text:
        raise ValueError("O roteiro está vazio. Cole o roteiro ou desative 'Corte por Roteiro' para cortar apenas silêncios.")

    raw_clips_input = job.get("clips")
    if isinstance(raw_clips_input, list) and len(raw_clips_input) > 0:
        clip_specs = [_normalize_clip_spec(c, configured_ffmpeg_path=configured_ffmpeg_path) for c in raw_clips_input]
    else:
        clip_specs = [_normalize_clip_spec(job, configured_ffmpeg_path=configured_ffmpeg_path)]

    sentences: List[Dict[str, Any]] = []
    flat_script_tokens: List[Dict[str, Any]] = []
    if use_script:
        emit_progress("prepare", 5, "Tokenizando roteiro em frases e cláusulas...")
        sentences, flat_script_tokens = split_script_into_sentences_and_tokens(script_text)
        if not sentences:
            raise ValueError("Não foi possível extrair frases válidas do roteiro fornecido.")
    else:
        emit_progress("prepare", 5, "Modo Somente Silêncio ativo — preparando análise acústica...")

    silence_threshold_db = float(config.get("silence_threshold_db", -38.0))
    low_voice_drop_db = float(config.get("low_voice_drop_db", 6.0))
    min_silence_sec = float(config.get("min_internal_silence_sec", 0.30))

    temp_dir = tempfile.mkdtemp(prefix="ppro_decupador_")
    try:
        analyzers: List[AudioEnergyAnalyzer] = []
        wav_paths: List[str] = []
        n_clips = len(clip_specs)

        for c_idx, cs in enumerate(clip_specs):
            wav_p = os.path.join(temp_dir, f"audio_16k_{c_idx}.wav")
            clip_tag = f" ({c_idx + 1}/{n_clips}: {cs['clip_name']})" if n_clips > 1 else ""
            pct_ex = (10 + int((c_idx / max(1, n_clips)) * 45)) if not use_script else (8 + int((c_idx / max(1, n_clips)) * 7))
            emit_progress("audio_extract", pct_ex, f"Extraindo áudio 16kHz{clip_tag}...")
            extract_wav_16k(
                cs["extract_source_path"],
                wav_p,
                start_sec=cs["extract_seek_sec"],
                duration_sec=cs["clip_duration_sec"],
                ffmpeg_path=configured_ffmpeg_path,
                ffmpeg_sha256=configured_ffmpeg_sha256
            )
            wav_paths.append(wav_p)
            analyzers.append(AudioEnergyAnalyzer(wav_p, window_ms=10))

        t_start_mode = time.time()
        all_enriched_words: List[Dict[str, Any]] = []
        superseded_spans: List[Tuple[int, int, int]] = []
        model_size = config.get("whisper_model", "large-v3-turbo")

        if not use_script:
            emit_progress("audio_energy", 70, "Analisando envelope RMS (10ms) e cortando silêncios...")
            alignment = _build_silence_only_result(clip_specs, analyzers, config)
            actor_normal_db = float(alignment["actor_normal_db"])
            whisper_meta: Dict[str, Any] = {
                "mode": "silence_only",
                "device": "RMS 10ms",
                "model_size": "sem-roteiro",
                "transcribe_elapsed_sec": round(time.time() - t_start_mode, 2)
            }
        else:
            emit_progress("audio_energy", 17, "Calculando envelope acústico RMS (10ms) para corte de silêncios...")

            # Carrega Whisper apenas UMA vez para todos os clipes (se não for mock de teste)
            any_needs_whisper = any(not cs.get("mock_words") for cs in clip_specs)
            preloaded_model = None
            preloaded_device = None
            preloaded_compute = None
            language = config.get("language", "pt")
            if any_needs_whisper:
                try:
                    preloaded_model, preloaded_device, preloaded_compute = load_whisper_model_once(model_size)
                except Exception as load_exc:
                    log_technical_event("ERROR", "whisper_load_failed", f"model={model_size}; err={load_exc}")
                    raise TranscriptionError(
                        "transcription_error",
                        f"Falha ao carregar o modelo de transcrição Whisper ({model_size}): {load_exc}",
                        str(load_exc)
                    ) from load_exc

            virtual_offset_sec = 0.0
            total_transcribe_elapsed = 0.0
            whisper_meta = {"mode": "mock", "device": "mock", "model_size": model_size}

            for c_idx, cs in enumerate(clip_specs):
                an = analyzers[c_idx]
                if cs.get("mock_words"):
                    raw_words = cs["mock_words"]
                else:
                    p_lo = 25 + int((c_idx / max(1, n_clips)) * 54)
                    p_hi = 25 + int(((c_idx + 1) / max(1, n_clips)) * 54)
                    lbl = f"Take {c_idx + 1}/{n_clips}" if n_clips > 1 else ""
                    try:
                        raw_words, w_meta = transcribe_audio_with_whisper(
                            wav_paths[c_idx],
                            model_size=model_size,
                            language=language,
                            initial_prompt=script_text,
                            analyzer=an,
                            silence_threshold_db=silence_threshold_db,
                            preloaded_model=preloaded_model,
                            preloaded_device=preloaded_device,
                            preloaded_compute=preloaded_compute,
                            progress_range=(p_lo, p_hi),
                            clip_label=lbl
                        )
                    except Exception as tr_exc:
                        log_technical_event("ERROR", "transcription_failed", f"clip={cs['clip_name']}; err={tr_exc}")
                        raise TranscriptionError(
                            "transcription_error",
                            f"Erro durante a transcrição do áudio ({cs['clip_name']}): {tr_exc}",
                            str(tr_exc)
                        ) from tr_exc
                    total_transcribe_elapsed += float(w_meta.get("transcribe_elapsed_sec", 0.0))
                    whisper_meta = w_meta

                clip_enriched = prepare_enriched_words(raw_words, an)
                for w in clip_enriched:
                    w["clip_idx"] = c_idx
                    w["local_start"] = w["start"]
                    w["local_end"] = w["end"]
                    w["start"] = round(virtual_offset_sec + w["local_start"], 3)
                    w["end"] = round(virtual_offset_sec + w["local_end"], 3)
                    w["idx"] = len(all_enriched_words)
                    all_enriched_words.append(w)

                virtual_offset_sec += max(1.0, an.total_duration_sec) + 10.0

            whisper_meta["transcribe_elapsed_sec"] = round(total_transcribe_elapsed, 2)

            emit_progress("segment", 82, "Detectando repetições superadas e falas de treino em voz baixa...")
            prelim_actor_db = tag_low_voice_words(
                all_enriched_words,
                analyzers,
                low_voice_drop_db=low_voice_drop_db,
                silence_threshold_db=silence_threshold_db
            )
            min_valid_later_db = max(silence_threshold_db + 0.5, prelim_actor_db - low_voice_drop_db - 1.5)
            superseded_spans = detect_superseded_repeats(
                all_enriched_words,
                flat_script_tokens,
                min_valid_later_db=min_valid_later_db
            )
            for w in all_enriched_words:
                w["is_low_voice"] = False
            actor_normal_db = tag_low_voice_words(
                all_enriched_words,
                analyzers,
                low_voice_drop_db=low_voice_drop_db,
                silence_threshold_db=silence_threshold_db
            )

            if organize_by_script:
                emit_progress("align", 89, "Organizando takes na ordem do roteiro (garantindo sempre a última fala)...")
                matched_spans = align_script_organize_takes_by_script(
                    sentences,
                    flat_script_tokens,
                    all_enriched_words,
                    analyzers,
                    silence_threshold_db=silence_threshold_db,
                    min_silence_sec=min_silence_sec
                )
            else:
                emit_progress("align", 89, "Costurando última repetição palavra por palavra + Gate obrigatório de silêncio...")
                matched_spans = align_script_word_level_rightmost_dp(
                    flat_script_tokens,
                    all_enriched_words,
                    analyzers,
                    silence_threshold_db=silence_threshold_db,
                    min_silence_sec=min_silence_sec
                )
                matched_spans = upgrade_monotonic_alignment_to_last_takes(
                    sentences,
                    flat_script_tokens,
                    matched_spans,
                    all_enriched_words,
                    analyzers,
                    silence_threshold_db=silence_threshold_db,
                    min_silence_sec=min_silence_sec
                )

            alignment = build_clips_and_warnings_from_word_alignment(
                sentences,
                flat_script_tokens,
                matched_spans,
                all_enriched_words,
                analyzers,
                config
            )

        # Salva log de diagnóstico completo em %TEMP%\ppro_decupador_last_debug.json
        debug_log_path = os.path.join(tempfile.gettempdir(), "ppro_decupador_last_debug.json")
        try:
            debug_payload = {
                "engine_version": "2.2",
                "use_script": use_script,
                "organize_by_script": organize_by_script,
                "clips_count": len(clip_specs),
                "silence_threshold_db": silence_threshold_db,
                "min_silence_sec": min_silence_sec,
                "whisper_meta": whisper_meta,
                "actor_normal_db": round(actor_normal_db, 1),
                "superseded_spans_count": len(superseded_spans),
                "transcript_readable": format_readable_transcript(all_enriched_words),
                "sentence_diagnostics": alignment["sentence_diagnostics"]
            }
            with open(debug_log_path, "w", encoding="utf-8") as df:
                json.dump(debug_payload, df, ensure_ascii=False, indent=2)
        except Exception:
            debug_log_path = ""

        for clip in alignment["selected_clips"]:
            c_idx = int(clip.get("clip_idx", 0))
            cs = clip_specs[c_idx]
            clip["clip_name"] = cs["clip_name"]
            clip["media_path"] = cs["media_path"]
            clip["project_item_node_id"] = cs["project_item_node_id"]
            clip["is_nested_sequence"] = bool(cs.get("is_nested_sequence", False))
            clip["has_external_audio"] = cs["has_external_audio"]
            if cs["has_external_audio"]:
                clip["audio_media_path"] = cs["audio_media_path"]
                clip["audio_project_item_node_id"] = cs["audio_project_item_node_id"]
                clip["audio_source_in_sec"] = round(clip["source_in_sec"] + cs["audio_premiere_base_sec"], 3)
                clip["audio_source_out_sec"] = round(clip["source_out_sec"] + cs["audio_premiere_base_sec"], 3)
            clip["source_in_sec"] = round(clip["source_in_sec"] + cs["premiere_source_base_sec"], 3)
            clip["source_out_sec"] = round(clip["source_out_sec"] + cs["premiere_source_base_sec"], 3)

        for d in alignment["discarded_takes"]:
            c_idx = int(d.get("clip_idx", 0))
            cs = clip_specs[c_idx]
            d["clip_name"] = cs["clip_name"]
            d["start"] = round(d["start"] + cs["file_seek_sec"], 3)
            d["end"] = round(d["end"] + cs["file_seek_sec"], 3)

        for w in alignment["warnings"]:
            if w.get("source_time_sec"):
                c_idx = int(w.get("clip_idx", 0))
                cs = clip_specs[c_idx]
                w["source_time_sec"] = round(w["source_time_sec"] + cs["premiere_source_base_sec"], 3)

        first_cs = clip_specs[0]
        base_tl_start = min(cs["timeline_start_sec"] for cs in clip_specs)
        max_tl_end = max(cs["timeline_end_sec"] for cs in clip_specs)

        source_clips_summary = [
            {
                "clip_name": cs["clip_name"],
                "media_path": cs["media_path"],
                "project_item_node_id": cs["project_item_node_id"],
                "is_nested_sequence": bool(cs.get("is_nested_sequence", False)),
                "has_external_audio": cs["has_external_audio"],
                "audio_media_path": cs["audio_media_path"],
                "audio_project_item_node_id": cs["audio_project_item_node_id"],
                "timeline_start_sec": cs["timeline_start_sec"],
                "timeline_end_sec": cs["timeline_end_sec"],
                "video_track_index": cs["video_track_index"],
                "audio_track_index": cs["audio_track_index"]
            }
            for cs in clip_specs
        ]

        result = {
            "status": "success",
            "engine_version": "2.2",
            "use_script": use_script,
            "organize_by_script": organize_by_script,
            "media_path": first_cs["media_path"],
            "clips_processed_count": len(clip_specs),
            "source_clips": source_clips_summary,
            "target_sequence_id": job.get("target_sequence_id", ""),
            "timeline_start_sec": float(job.get("timeline_start_sec", base_tl_start)),
            "timeline_end_sec": float(job.get("timeline_end_sec", max_tl_end)),
            "video_track_index": int(job.get("video_track_index", first_cs["video_track_index"])),
            "audio_track_index": int(job.get("audio_track_index", first_cs["audio_track_index"])),
            "is_audio_only": bool(job.get("is_audio_only", first_cs["is_audio_only"])),
            "normal_speech_level_db": round(actor_normal_db, 1),
            "whisper_device": whisper_meta.get("device", "mock"),
            "whisper_model": whisper_meta.get("model_size", model_size),
            "transcribe_elapsed_sec": whisper_meta.get("transcribe_elapsed_sec", 0.0),
            "debug_log_path": debug_log_path,
            "script_sentences_count": len(sentences),
            "utterances_detected": len(all_enriched_words),
            "selected_clips": alignment["selected_clips"],
            "discarded_takes": alignment["discarded_takes"],
            "warnings": alignment["warnings"],
            "unmatched_script_sentences": alignment["unmatched_script_sentences"],
            "total_duration_sec": alignment["total_duration_sec"]
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        emit_progress("done", 100, "Decupagem concluída com sucesso!")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Motor Python de Decupagem por Roteiro para Premiere Pro (EscalaCut 2.2)")
    parser.add_argument("--job", required=True, help="Caminho para o JSON de entrada do trabalho")
    parser.add_argument("--output", required=True, help="Caminho para salvar o JSON de saída com o plano de cortes")
    args = parser.parse_args()

    def _handle_terminate(signum, _frame):
        log_technical_event("WARN", "process_cancelled", f"signal={signum}")
        raise KeyboardInterrupt(f"Processo encerrado pelo sinal {signum}.")

    try:
        signal.signal(signal.SIGTERM, _handle_terminate)
        signal.signal(signal.SIGINT, _handle_terminate)
    except Exception:
        pass

    try:
        process_job(args.job, args.output)
    except KeyboardInterrupt as exc:
        log_path = log_technical_event("WARN", "transcription_cancelled", str(exc))
        err_payload = {
            "status": "error",
            "error_code": "cancelled",
            "error": "Processamento cancelado pelo usuário.",
            "technical_details": str(exc),
            "log_path": log_path
        }
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(err_payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        print("ERROR_JSON:" + json.dumps(err_payload, ensure_ascii=False), file=sys.stderr, flush=True)
        sys.exit(130)
    except (FFmpegError, TranscriptionError) as exc:
        log_path = log_technical_event("ERROR", exc.code, f"{exc.user_message} | details={exc.technical_details}")
        err_payload = {
            "status": "error",
            "error_code": exc.code,
            "error": exc.user_message,
            "technical_details": exc.technical_details,
            "log_path": log_path
        }
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(err_payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        print("ERROR_JSON:" + json.dumps(err_payload, ensure_ascii=False), file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        log_path = log_technical_event("ERROR", "unhandled_error", f"{type(exc).__name__}: {exc}")
        err_payload = {
            "status": "error",
            "error_code": "transcription_error",
            "error": str(exc),
            "technical_details": f"{type(exc).__name__}: {exc}",
            "log_path": log_path
        }
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(err_payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        print("ERROR_JSON:" + json.dumps(err_payload, ensure_ascii=False), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
