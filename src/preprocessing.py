"""Text cleaning and normalization utilities for Vietnamese + English comments."""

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
