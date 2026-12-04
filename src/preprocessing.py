"""Text cleaning and normalization utilities for Vietnamese + English comments."""

import random
import re
import unicodedata

TEENCODE_MAP = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "hok": "không",
    "hong": "không",
    "hem": "không",
    "dc": "được",
    "đc": "được",
    "dk": "được",
    "sp": "sản phẩm",
    "nv": "nhân viên",
    "ship": "giao hàng",
    "shiper": "shipper",
    "shopp": "shop",
    "shóp": "shop",
    "đẹpp": "đẹp",
    "okie": "ok",
    "oke": "ok",
    "okey": "ok",
    "bin": "pin",
    "wf": "wifi",
    "sài": "xài",
    "chộm": "trộm",
    "nhìu": "nhiều",
    "wa": "quá",
    "wá": "quá",
    "lun": "luôn",
    "rùi": "rồi",
    "z": "vậy",
    "v": "vậy",
    "m": "mình",
    "mik": "mình",
    "mk": "mình",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "thank": "cảm ơn",
    "tl": "trả lời",
    "rep": "trả lời",
    "ib": "nhắn tin",
    "sz": "size",
    "qc": "quảng cáo",
    "auth": "chính hãng",
    "fake": "giả",
    "khong": "không",
    "mn": "mọi người",
    "mng": "mọi người",
    "bth": "bình thường",
    "bthg": "bình thường",
    "bt": "bình thường",
    "bthuong": "bình thường",
    "nhma": "nhưng mà",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_ALLOWED_CHARS_RE = re.compile(
    r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)


_NEGATION_WORDS = {"không", "chưa", "chẳng", "đừng", "thiếu", "hết"}


def _bind_negations(tokens: list[str]) -> list[str]:
    """Bind Vietnamese negation words with the following token (e.g. 'không tốt' -> 'không_tốt')."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _NEGATION_WORDS and i + 1 < len(tokens):
            out.append(f"{tok}_{tokens[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def strip_accents(text: str) -> str:
    """Remove Vietnamese diacritics while converting đ/Đ to d/D (pickle-safe for Joblib)."""
    if not isinstance(text, str):
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def strip_partial_accents(text: str, ratio: float = 0.5, rng=None) -> str:
    """Randomly strip diacritics from a fraction of tokens to simulate semi-accented typing."""
    if not isinstance(text, str) or not text.strip():
        return ""
    generator = rng if rng is not None else random.Random(42)
    tokens = text.split()
    out_tokens: list[str] = []
    accented_indices: list[int] = []
    stripped_any = False

    for idx, tok in enumerate(tokens):
        plain = strip_accents(tok)
        if plain != tok:
            accented_indices.append(idx)
            if generator.random() < ratio:
                out_tokens.append(plain)
                stripped_any = True
                continue
        out_tokens.append(tok)

    if not stripped_any and accented_indices:
        pick_idx = accented_indices[int(generator.random() * len(accented_indices)) % len(accented_indices)]
        out_tokens[pick_idx] = strip_accents(tokens[pick_idx])

    return " ".join(out_tokens)


def clean_text(text: str) -> str:
    """Normalize Unicode, preserve emoticons, strip noise, map teencode, and bind negations."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text.strip())
    text = _URL_RE.sub(" ", text)

    text = (
        text.replace(":)))", " emo_laugh ")
        .replace(":))", " emo_laugh ")
        .replace("=))", " emo_laugh ")
        .replace(":((", " emo_sad ")
        .replace(":(", " emo_sad ")
    )

    text = _REPEAT_CHAR_RE.sub(r"\1", text.lower())
    text = _ALLOWED_CHARS_RE.sub(" ", text)

    tokens = [TEENCODE_MAP.get(tok, tok) for tok in text.split()]
    tokens = _bind_negations(tokens)
    return _WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()
