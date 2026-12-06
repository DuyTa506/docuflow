"""Write the token ids a Vietnamese digest stage must never sample (utils/output_script.py).

Reads the vocabulary straight from the model's GGUF and lists every token holding a
Hangul, kana, Han or Thai character. Re-run whenever the pipeline model changes; the
file names its model and is ignored for any other one.

    uv pip install gguf
    python scripts/build_foreign_script_token_ids.py \
        SETUPS/llms/models/google_gemma-4-26B-A4B-it-qat-q4_0-GGUF/gemma-4-26B_q4_0-it.gguf \
        --model gemma-4-26b
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FOREIGN_SCRIPT_RE = re.compile(
    r"[฀-๿"  # Thai
    r"ᄀ-ᇿ㄰-㆏가-힯"  # Hangul jamo, compatibility jamo, syllables
    r"぀-ヿ"  # Hiragana, Katakana
    r"㐀-鿿豈-﫿]"  # Han, compatibility ideographs
)


def foreign_script_ids(tokens: list) -> list:
    return [i for i, piece in enumerate(tokens) if FOREIGN_SCRIPT_RE.search(piece)]


def read_gguf_tokens(path: str) -> list:
    from gguf import GGUFReader

    field = GGUFReader(path).fields["tokenizer.ggml.tokens"]
    return [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]


def main() -> None:
    from config.settings import settings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gguf", help="path to the pipeline model's .gguf")
    parser.add_argument("--model", required=True, help="the AI_MODEL alias the server reports")
    parser.add_argument("--out", default=settings.ai_foreign_script_token_ids_file)
    args = parser.parse_args()

    tokens = read_gguf_tokens(args.gguf)
    ids = foreign_script_ids(tokens)
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"model": args.model, "vocab_size": len(tokens), "token_ids": ids}),
        encoding="utf-8",
    )
    print(f"{len(ids)} of {len(tokens)} tokens banned → {out}")


if __name__ == "__main__":
    main()
