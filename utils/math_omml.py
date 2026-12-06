"""Convert LaTeX math snippets to OMML for embedding in Word documents."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

_LATEX_INLINE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL)
_LATEX_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_OMML_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
_DISPLAY_BRACKET = re.compile(r"^\\\[(.*)\\\]$", re.DOTALL)
_INLINE_PAREN = re.compile(r"^\\\((.*)\\\)$", re.DOTALL)


_LATEX_COMMAND_UNICODE = {
    r"\times": "\u00d7",
    r"\cdot": "\u00b7",
    r"\pm": "\u00b1",
    r"\mp": "\u2213",
    r"\leq": "\u2264",
    r"\geq": "\u2265",
    r"\neq": "\u2260",
    r"\approx": "\u2248",
    r"\infty": "\u221e",
    r"\rightarrow": "\u2192",
    r"\to": "\u2192",
    r"\leftarrow": "\u2190",
    r"\Rightarrow": "\u21d2",
    r"\degree": "\u00b0",
    r"\circ": "\u00b0",
    r"\sum": "\u2211",
    r"\prod": "\u220f",
    r"\int": "\u222b",
    r"\sqrt": "\u221a",
    r"\alpha": "\u03b1",
    r"\beta": "\u03b2",
    r"\gamma": "\u03b3",
    r"\delta": "\u03b4",
    r"\epsilon": "\u03b5",
    r"\theta": "\u03b8",
    r"\lambda": "\u03bb",
    r"\mu": "\u00b5",
    r"\pi": "\u03c0",
    r"\rho": "\u03c1",
    r"\sigma": "\u03c3",
    r"\tau": "\u03c4",
    r"\phi": "\u03c6",
    r"\omega": "\u03c9",
    r"\Omega": "\u03a9",
    r"\Delta": "\u0394",
    r"\%": "%",
    r"\&": "&",
    r"\#": "#",
    r"\$": "$",
    r"\,": " ",
}
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
# Only a doubled pair: "}}" also closes two nested groups, as in \frac{1}{f_{s}}.
_DOUBLED_BRACES_RE = re.compile(r"\{\{([^{}]*)\}\}")


def sanitize_latex_fragment(text: str) -> str:
    """Clean OCR LaTeX noise: collapse doubled braces (``{{x}}`` -> ``{x}``)."""
    t = (text or "").strip()
    prev = None
    while prev != t:
        prev = t
        t = _DOUBLED_BRACES_RE.sub(r"{\1}", t)
    return t.strip()


# A bare variable — `$n$`, `$f$`, `$dx$`. Currency always starts with a digit,
# so a short letter-led identifier cannot be the `$5` case this guard exists for.
_MATH_VARIABLE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,2}$")
# A run of variable assignments: "a = 700, b = 400, c = 300". Both sides must be
# mathematical (short identifier = number) rather than merely "contains a digit",
# so "$100" stays a price and "tổng chi phí = một khoản lớn" stays prose.
_MATH_ASSIGNMENT_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9]{0,2}\s*=\s*-?\d+(?:[.,]\d+)?"
    r"(?:\s*,\s*[A-Za-z][A-Za-z0-9]{0,2}\s*=\s*-?\d+(?:[.,]\d+)?)*$"
)


def looks_like_math(text: str) -> bool:
    """Heuristic to avoid treating currency like ``$5`` as a math fragment.

    Accepts anything carrying LaTeX syntax, plus a bare short variable: a digest
    of a computer-architecture book says "a program of $n$ lines", and printing
    the dollars around it is worse than italicising the letter. Measured on the
    DOC_065 digest: 10 of the 10 surviving literal `$` were `$n$`, `$f$`, `$e$`.
    """
    if not text:
        return False
    if any(ch in text for ch in "\\^_{}") or _LATEX_CMD_RE.search(text):
        return True
    stripped = text.strip()
    return bool(_MATH_VARIABLE_RE.match(stripped) or _MATH_ASSIGNMENT_RE.match(stripped))


def has_latex_command(text: str) -> bool:
    """True when the fragment contains real LaTeX commands (needs OMML)."""
    return bool(_LATEX_CMD_RE.search(text or ""))


def replace_latex_commands(text: str) -> str:
    """Map common LaTeX commands to Unicode for the plain-text fallback."""
    if not text:
        return ""
    out = text
    for cmd, uni in _LATEX_COMMAND_UNICODE.items():
        out = out.replace(cmd, uni)
    out = out.replace("\\left", "").replace("\\right", "")
    return out


_SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"
)
_SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SCRIPT_RE = re.compile(r"([_^])(?:\{([^{}]*)\}|(\\?[A-Za-z0-9]))")
_COMPOUND_RE = re.compile(r"[+\-=/\s]|\\cdot|\\times")
_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|mathit|mathbf|operatorname|mathcal)\s*\{([^{}]*)\}")
_INLINE_PAREN_SPAN = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


def _script(match: re.Match) -> str:
    kind, braced, bare = match.group(1), match.group(2), match.group(3)
    body = (braced if braced is not None else bare).strip()
    table = _SUBSCRIPT_MAP if kind == "_" else _SUPERSCRIPT_MAP
    mapped = body.translate(table)
    numeric = all(ch in "0123456789+-=()" for ch in body)
    if body and (numeric or len(body) == 1) and all(a != b for a, b in zip(body, mapped)):
        return mapped
    return f"{kind}{body}"


def _braced_arg(s: str, i: int) -> tuple[str, int] | None:
    """The ``{...}`` group starting at or after ``i`` (spaces skipped), and the index past it."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s) or s[i] != "{":
        return None
    depth = 0
    for j in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1 : j], j + 1
    return None


def _grouped(arg: str) -> str:
    arg = arg.strip()
    return f"({arg})" if _COMPOUND_RE.search(arg) else arg


def _flatten_fractions(s: str) -> str:
    """``\\frac{a+b}{c}`` -> ``(a+b)/c`` and ``\\sqrt{x+1}`` -> ``√(x+1)``, nested ones too.

    The rightmost command is rewritten first: nothing nested in its arguments is left.
    """
    limit = len(s)
    while True:
        at = max(s.rfind("\\frac", 0, limit), s.rfind("\\sqrt", 0, limit))
        if at < 0:
            return s
        is_frac = s.startswith("\\frac", at)
        first = _braced_arg(s, at + 5)
        second = _braced_arg(s, first[1]) if first and is_frac else None
        if first is None or (is_frac and second is None):
            limit = at  # malformed (or \\sqrt[n]): the generic cleanup handles it
            continue
        limit = len(s)
        if is_frac:
            out, end = f"{_grouped(first[0])}/{_grouped(second[0])}", second[1]
        else:
            out, end = f"\u221a{_grouped(first[0])}", first[1]
        s = s[:at] + out + s[end:]


# Combining marks for accents; NFC then gives Ŝ, ẋ where a precomposed letter exists.
_ACCENTS = {"hat": "\u0302", "dot": "\u0307", "ddot": "\u0308", "bar": "\u0304", "tilde": "\u0303"}
_ACCENT_RE = re.compile(r"\\(hat|ddot|dot|bar|tilde)\s*(?:\{([^{}]*)\}|(\w))")
# Operators that bind to the next symbol: "\partial S" reads "∂S", not "∂ S".
_PREFIX_OPS_RE = re.compile(r"\\(partial|nabla)(?![A-Za-z])\s*")
_PREFIX_OPS = {"partial": "\u2202", "nabla": "\u2207"}


def _accent(m: re.Match) -> str:
    base = m.group(2) if m.group(2) is not None else m.group(3)
    return base + _ACCENTS[m.group(1)]


def latex_to_plain(fragment: str) -> str:
    """Readable Unicode for a LaTeX fragment, for surfaces that cannot typeset math."""
    s = sanitize_latex_fragment(fragment)
    # Before \mathrm{..} goes: "\partial\mathrm{S}" would read as a command "\partialS".
    s = _PREFIX_OPS_RE.sub(lambda m: _PREFIX_OPS[m.group(1)], s)
    s = _TEXT_CMD_RE.sub(r"\1", s)
    s = _ACCENT_RE.sub(_accent, s)
    s = _flatten_fractions(s)
    s = replace_latex_commands(s)
    s = _SCRIPT_RE.sub(_script, s)
    s = _LATEX_CMD_RE.sub(lambda m: m.group(0)[1:], s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    return unicodedata.normalize("NFC", " ".join(s.split()))


def inline_math_to_plain(text: str) -> str:
    """Replace ``$…$`` / ``\\(…\\)`` math spans in prose; currency stays as is."""
    if not text or ("$" not in text and "\\(" not in text):
        return text
    out = _INLINE_PAREN_SPAN.sub(lambda m: latex_to_plain(m.group(1)), text)
    return _LATEX_INLINE.sub(
        lambda m: latex_to_plain(m.group(1)) if looks_like_math(m.group(1)) else m.group(0), out
    )


def split_formula_row(text: str) -> tuple[str, str] | None:
    """``(label, math)`` of a "label: \\( x = … \\)" row: text ending in an equation.

    Handbooks list formulas this way, one per row; prose that merely mentions
    ``$x = 2$`` mid-sentence does not end with it. None for anything else.
    """
    t = (text or "").strip()
    pattern = _INLINE_PAREN_SPAN if t.endswith("\\)") else _LATEX_INLINE if t.endswith("$") else None
    spans = list(pattern.finditer(t)) if pattern else []
    if not spans or spans[-1].end() != len(t):
        return None
    body = spans[-1].group(1)
    if "=" not in body or not looks_like_math(body):
        return None
    return t[: spans[-1].start()].strip(), spans[-1].group(0)


def is_formula_row(text: str) -> bool:
    return split_formula_row(text) is not None


def normalize_latex_delimiters(text: str) -> str:
    """Strip OCR-style \\[...\\] / \\(...\\) wrappers so pandoc can convert."""
    t = (text or "").strip()
    if not t:
        return ""
    m = _DISPLAY_BRACKET.match(t)
    if m:
        return m.group(1).strip()
    m = _INLINE_PAREN.match(t)
    if m:
        return m.group(1).strip()
    return t


def is_pandoc_available() -> bool:
    return shutil.which("pandoc") is not None


def latex_to_omml_fragment(latex: str, *, display: bool = False) -> bytes | None:
    """
    Convert a LaTeX string to OMML XML bytes via pandoc.

    Returns None when pandoc is unavailable or conversion fails.
    """
    if not latex or not is_pandoc_available():
        return None
    body = normalize_latex_delimiters(latex)
    if not body:
        return None
    if display and not body.startswith("$$"):
        body = f"$$\n{body}\n$$"
    elif not display and not body.startswith("$"):
        body = f"${body}$"

    with tempfile.TemporaryDirectory() as tmpdir:
        md_file = Path(tmpdir) / "eq.md"
        docx_file = Path(tmpdir) / "eq.docx"
        md_file.write_text(body, encoding="utf-8")
        try:
            subprocess.run(
                ["pandoc", str(md_file), "-o", str(docx_file)],
                capture_output=True,
                check=True,
                timeout=30,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None

        try:
            from zipfile import ZipFile

            with ZipFile(docx_file) as zf:
                xml = zf.read("word/document.xml").decode("utf-8")
        except Exception:
            return None

    m = re.search(r"<m:oMathPara[^>]*>.*?</m:oMathPara>", xml, re.DOTALL)
    if not m:
        m = re.search(r"<m:oMath[^>]*>.*?</m:oMath>", xml, re.DOTALL)
    return m.group(0).encode("utf-8") if m else None


def omml_fragment_for_docx(omml_bytes: bytes) -> str:
    """Add Word math namespace so python-docx parse_xml accepts pandoc OMML."""
    omml_str = omml_bytes.decode("utf-8")
    if "xmlns:m=" in omml_str:
        return omml_str
    for tag in ("m:oMathPara", "m:oMath"):
        needle = f"<{tag}"
        if omml_str.startswith(needle):
            return omml_str.replace(needle, f"<{tag} {_OMML_NS}", 1)
    return f"<m:oMath {_OMML_NS}>{omml_str}</m:oMath>"


def wrap_as_equation_markdown(text: str) -> str:
    """Ensure equation text is wrapped in display LaTeX delimiters."""
    t = normalize_latex_delimiters(text)
    if not t:
        return ""
    if t.startswith("$$") and t.endswith("$$"):
        return t
    if t.startswith("$") and t.endswith("$"):
        return t
    return f"$${t}$$"
