"""Ban Hangul/CJK/kana/Thai tokens while a digest stage writes Vietnamese.

Set 2, 2026-12-02: Gemma wrote «điện압», «song렬», «khắc복» in 4 of 11 digests —
each glitch a single Hangul token. The ids come from the model's own vocabulary
(``scripts/build_foreign_script_token_ids.py``); the list names its model and is
ignored for any other one, where the same ids would be unrelated words.

A stage opts in with ``set_vietnamese_output`` (``use_domain_context`` does it);
translation and source-language keywords never do. The flag is a ContextVar, so
it stays inside the asyncio task of the stage that set it.
"""

import json
import logging
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Optional

from config.settings import normalize_lang_code, settings

logger = logging.getLogger(__name__)

# A document in one of these may quote its own script in Vietnamese output.
SCRIPT_LANGS = {"zh", "ja", "ko", "th"}
_ROOT = Path(__file__).resolve().parent.parent

_vietnamese_output: ContextVar[bool] = ContextVar("vietnamese_output", default=False)


def set_vietnamese_output(source_language: str) -> None:
    """Mark the current task as writing Vietnamese about a ``source_language`` document."""
    lang = normalize_lang_code(source_language or "", default="").split("-")[0]
    _vietnamese_output.set(lang not in SCRIPT_LANGS)


@lru_cache(maxsize=4)
def _load(path: str) -> Optional[dict]:
    file = Path(path)
    if not file.is_absolute():
        file = _ROOT / file
    if not file.exists():
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return {"model": data["model"], "bias": [[int(i), False] for i in data["token_ids"]]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Foreign-script token list %s unreadable: %s", file, exc)
        return None


def foreign_script_logit_bias(model: str) -> Optional[list]:
    """llama.cpp ``logit_bias`` banning the tokens, or None when no ban applies."""
    if not _vietnamese_output.get():
        return None
    data = _load(settings.ai_foreign_script_token_ids_file)
    if not data or data["model"] != model:
        return None
    return data["bias"]
