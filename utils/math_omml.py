"""Convert LaTeX math snippets to OMML for embedding in Word documents."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

# Pandoc's rule for inline TeX: the opening `$` is followed by a non-space, the closing
# `$` follows a non-space and is not followed by a digit. "giá $5 và $10" is two prices.
# OCR also pads TeX with spaces (`$ ^{®} $`); a padded span counts when it holds TeX syntax.
INLINE_DOLLAR_PATTERN = (
    r"(?<![$\\])\$((?![\s$])[^$]+?(?<![\s$\\])|\s*[^$]*?[\\^_{}][^$]*?\s*)\$(?![\d$])"
)
_LATEX_INLINE = re.compile(INLINE_DOLLAR_PATTERN, re.DOTALL)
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
    r"\eta": "\u03b7",
    r"\zeta": "\u03b6",
    r"\kappa": "\u03ba",
    r"\nu": "\u03bd",
    r"\xi": "\u03be",
    r"\chi": "\u03c7",
    r"\psi": "\u03c8",
    r"\varphi": "\u03c6",
    r"\varepsilon": "\u03b5",
    r"\vartheta": "\u03d1",
    r"\Gamma": "\u0393",
    r"\Theta": "\u0398",
    r"\Lambda": "\u039b",
    r"\Xi": "\u039e",
    r"\Pi": "\u03a0",
    r"\Sigma": "\u03a3",
    r"\Phi": "\u03a6",
    r"\Psi": "\u03a8",
    r"\ll": "\u226a",
    r"\gg": "\u226b",
    r"\le": "\u2264",
    r"\ge": "\u2265",
    r"\sim": "\u223c",
    r"\propto": "\u221d",
    r"\parallel": "\u2225",
    r"\perp": "\u22a5",
    r"\angle": "\u2220",
    r"\prime": "\u2032",
    r"\ldots": "\u2026",
    r"\cdots": "\u22ef",
    r"\dots": "\u2026",
    r"\leftrightarrow": "\u2194",
    r"\Leftrightarrow": "\u21d4",
    r"\Leftarrow": "\u21d0",
    r"\longrightarrow": "\u27f6",
    r"\leqslant": "\u2264",
    r"\geqslant": "\u2265",
    r"\ne": "\u2260",
    r"\in": "\u2208",
    # An unknown command is printed as its bare name ("varsigma\u2082"), so every Greek
    # letter and the common symbols are spelled out here.
    r"\iota": "\u03b9",
    r"\upsilon": "\u03c5",
    r"\Upsilon": "\u03a5",
    r"\varsigma": "\u03c2",
    r"\varpi": "\u03d6",
    r"\varrho": "\u03f1",
    r"\varkappa": "\u03f0",
    r"\upmu": "\u00b5",  # upgreek's upright mu
    # amsmath's italic capitals: \varDelta is a Δ.
    **{
        rf"\var{name}": sym
        for name, sym in zip(
            ("Gamma", "Delta", "Theta", "Lambda", "Sigma", "Phi", "Psi", "Omega"),
            "\u0393\u0394\u0398\u039b\u03a3\u03a6\u03a8\u03a9",
        )
    },
    r"\forall": "\u2200",
    r"\exists": "\u2203",
    r"\div": "\u00f7",
    r"\ell": "\u2113",
    r"\hbar": "\u210f",
    r"\simeq": "\u2243",
    r"\cong": "\u2245",
    r"\equiv": "\u2261",
    r"\wedge": "\u2227",
    r"\land": "\u2227",
    r"\vee": "\u2228",
    r"\lor": "\u2228",
    r"\neg": "\u00ac",
    r"\lnot": "\u00ac",
    r"\notin": "\u2209",
    r"\subset": "\u2282",
    r"\subseteq": "\u2286",
    r"\supset": "\u2283",
    r"\cup": "\u222a",
    r"\cap": "\u2229",
    r"\emptyset": "\u2205",
    r"\varnothing": "\u2205",
    r"\oplus": "\u2295",
    r"\otimes": "\u2297",
    r"\ast": "\u2217",
    r"\bullet": "\u2022",
    r"\langle": "\u27e8",
    r"\rangle": "\u27e9",
    r"\uparrow": "\u2191",
    r"\downarrow": "\u2193",
    r"\mapsto": "\u21a6",
    r"\oint": "\u222e",
    r"\colon": ":",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\imath": "\u0131",
    **{
        rf"\{f}": f
        for f in (
            "sin",
            "cos",
            "tan",
            "cot",
            "tg",
            "ctg",
            "arcsin",
            "arccos",
            "arctan",
            "arctg",
            "sinh",
            "cosh",
            "tanh",
            "ln",
            "log",
            "exp",
            "max",
            "min",
            "lim",
            "det",
            "sup",
            "inf",
        )
    },
    r"\quad": " ",
    r"\qquad": "  ",
    r"\;": " ",
    r"\:": " ",
    r"\!": "",
    r"\%": "%",
    r"\&": "&",
    r"\#": "#",
    r"\$": "$",
    r"\,": " ",
}
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
_COMMAND_TOKEN_RE = re.compile(r"\\(?:[a-zA-Z]+|[%&#$,;:!])")
# TeX scripts written with no delimiters, as OCR fills table cells: `t_{gd}`, `T_{j}`, `x^{2}`.
# A braced script never occurs in prose, so the token alone is converted.
BARE_SCRIPT_RE = re.compile(r"(?<![\\\w])(?:[^\W_]+|[∫∑∏)\]])(?:[_^]\{(?:[^{}$]|\{[^{}$]*\})*\})+")
# A literal "\\n" in OCR text is a line break, unless it starts a command: `\\nu`, `\\neq`.
_LITERAL_NEWLINE_RE = re.compile(
    r"(?:\\r)?\\n(?!(?:u|e|eq|abla|ot|ewline|i|mid|parallel|subseteq|exists|leq|geq|sim|cong"
    r"|onumber|rightarrow|leftarrow|Rightarrow|Leftarrow)(?![A-Za-z]))"
)
# `\\mu`/`\\Omega` run into a unit: "33 \\muH", "100 \\Omegam".
_UNIT_COMMANDS = {r"\mu": "\u00b5", r"\Omega": "\u03a9"}
_UNIT_RE = re.compile(r"^(?:Hz|[A-Za-z])$")


def unescape_literal_newlines(text: str) -> str:
    return _LITERAL_NEWLINE_RE.sub("\n", text or "")


# `\\` line breaks of an array, and a backslash OCR left before an already-Unicode symbol.
_STRAY_BACKSLASH_RE = re.compile(r"\\\\|\\(?=[^\x00-\x7f])")
# Only a doubled pair: "}}" also closes two nested groups, as in \frac{1}{f_{s}}.
_DOUBLED_BRACES_RE = re.compile(r"\{\{([^{}]*)\}\}")


_ABS_PAIR_RE = re.compile(r"\|([^|]+)\|")


def sanitize_latex_fragment(text: str) -> str:
    """Clean OCR LaTeX noise: collapse doubled braces (``{{x}}`` -> ``{x}``).

    Also writes the operators LibreOffice misreads — its OMML import goes through StarMath,
    where `<` `<` is an operator of its own and a bare `|K|` prints "¿" — the way TeX
    spells them: `\\ll`, `\\gg`, `\\left| … \\right|`.
    """
    t = (text or "").strip()
    prev = None
    while prev != t:
        prev = t
        t = _DOUBLED_BRACES_RE.sub(r"{\1}", t)
    t = t.replace("<<", "\\ll ").replace(">>", "\\gg ")
    if "\\left" not in t and "\\right" not in t and "\\|" not in t and t.count("|") == 2:
        t = _ABS_PAIR_RE.sub(r"\\left|\1\\right|", t)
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


# A formula with no TeX in it — `di/dt`, `D > 0.5`, `1/4`, `0.3` — between delimiters that
# already passed pandoc's rule. Any word of three letters or with Vietnamese letters is prose.
# Identifiers (`Vref`, `RTS`) are math; a lowercase word of three letters is prose.
_PROSE_RE = re.compile(r"\b[a-z]{3,}\b|[^\x00-\x7f\W\d_]")
_FORMULA_RE = re.compile(r"^[\w\s.,;:/=<>+\-*()\[\]|'%!]+$")


def looks_like_inline_math(text: str) -> bool:
    """`looks_like_math`, plus TeX-free formulas: only for spans whose delimiters are
    already known to be math (pandoc's `$` rule or `\\(...\\)`)."""
    if looks_like_math(text):
        return True
    s = (text or "").strip()
    return bool(s) and not _PROSE_RE.search(s) and bool(_FORMULA_RE.match(s))


def has_latex_command(text: str) -> bool:
    """True when the fragment contains real LaTeX commands (needs OMML)."""
    return bool(_LATEX_CMD_RE.search(text or ""))


def replace_latex_commands(text: str) -> str:
    """Map common LaTeX commands to Unicode for the plain-text fallback."""
    if not text:
        return ""
    out = _SIZED_DELIM_RE.sub("", text)
    return _COMMAND_TOKEN_RE.sub(_command_symbol, out)


# A fraction `_flatten_fractions` could not parse (unbalanced braces) has nothing left to say.
_BROKEN_COMMANDS = {r"\frac": "", r"\dfrac": "", r"\tfrac": ""}
# Prefix matching only for names of four letters or more: `\in` would read "\inf" as "∈f".
_PREFIX_COMMANDS = sorted(
    ((c, v) for c, v in {**_LATEX_COMMAND_UNICODE, **_BROKEN_COMMANDS}.items() if len(c) >= 5),
    key=lambda kv: -len(kv[0]),
)
_SIZED_DELIM_RE = re.compile(r"\\(?:left|right)(?![a-zA-Z])")


def _command_symbol(m: re.Match) -> str:
    """The whole command if known (a substring replace turned "\\cdots" into "·s"), else
    the longest known command it starts with: OCR runs `\\cdotn_{s}` together."""
    token = m.group(0)
    if token in _LATEX_COMMAND_UNICODE:
        return _LATEX_COMMAND_UNICODE[token]
    if token in _BROKEN_COMMANDS:
        return _BROKEN_COMMANDS[token]
    for cmd, sym in _UNIT_COMMANDS.items():
        if token.startswith(cmd) and _UNIT_RE.match(token[len(cmd) :]):
            return sym + token[len(cmd) :]
    for cmd, sym in _PREFIX_COMMANDS:
        if token.startswith(cmd) and len(token) > len(cmd):
            return sym + token[len(cmd) :]
    return token


_SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"
)
_SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SCRIPT_RE = re.compile(r"([_^])(?:\{([^{}]*)\}|(\\?[A-Za-z0-9]))")
_COMPOUND_RE = re.compile(r"[+\-=/\s]|\\cdot|\\times")
_TEXT_CMD_RE = re.compile(
    r"\\(?:text|mathrm|mathit|mathbf|boldsymbol|operatorname|mathcal)\s*\{([^{}]*)\}"
)
_INLINE_PAREN_SPAN = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_DISPLAY_BRACKET_SPAN = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)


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
_ACCENTS = {
    "hat": "\u0302",
    "dot": "\u0307",
    "ddot": "\u0308",
    "bar": "\u0304",
    "tilde": "\u0303",
    "vec": "\u20d7",
    "overrightarrow": "\u20d7",
    "overline": "\u0305",
    "underline": "\u0332",
}
_ACCENT_RE = re.compile(
    r"\\(hat|ddot|dot|bar|tilde|vec|overrightarrow|overline|underline)\s*(?:\{([^{}]*)\}|(\w))"
)
# Operators that bind to the next symbol: "\partial S" reads "∂S", not "∂ S".
_PREFIX_OPS_RE = re.compile(r"\\(partial|nabla)(?![A-Za-z])\s*")
_PREFIX_OPS = {"partial": "\u2202", "nabla": "\u2207"}


def _accent(m: re.Match) -> str:
    base = m.group(2) if m.group(2) is not None else m.group(3)
    return base + _ACCENTS[m.group(1)]


def latex_symbols_to_unicode(fragment: str) -> str:
    """Fractions, accents, text commands and symbols to Unicode; scripts stay as TeX."""
    s = sanitize_latex_fragment(fragment)
    # Before \mathrm{..} goes: "\partial\mathrm{S}" would read as a command "\partialS".
    s = _PREFIX_OPS_RE.sub(lambda m: _PREFIX_OPS[m.group(1)], s)
    s = _TEXT_CMD_RE.sub(r"\1", s)
    s = _ACCENT_RE.sub(_accent, s)
    s = _flatten_fractions(s)
    s = _STRAY_BACKSLASH_RE.sub(lambda m: " " if m.group(0) == "\\\\" else "", s)
    return replace_latex_commands(s)


_BARE_COMMAND_RE = re.compile(r"\\[A-Za-z]")


def bare_tex_to_unicode(text: str) -> str:
    """Known TeX commands written in prose with no delimiters (`\\cdot`, `\\cos`, `33 \\muH`) to
    Unicode. Unknown ones (`C:\\Users`) are left as written."""
    if not text or not _BARE_COMMAND_RE.search(text):
        return text
    s = _TEXT_CMD_RE.sub(r"\1", text)
    s = _ACCENT_RE.sub(_accent, s)
    s = _flatten_fractions(s)
    return replace_latex_commands(s)


def latex_to_plain(fragment: str) -> str:
    """Readable Unicode for a LaTeX fragment, for surfaces that cannot typeset math."""
    s = latex_symbols_to_unicode(fragment)
    s = _SCRIPT_RE.sub(_script, s)
    s = _LATEX_CMD_RE.sub(lambda m: m.group(0)[1:], s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    return unicodedata.normalize("NFC", " ".join(s.split()))


def inline_math_to_plain(text: str) -> str:
    """Replace ``$$…$$`` / ``\\[…\\]`` / ``\\(…\\)`` / ``$…$`` math spans in prose; currency
    stays as is."""
    if not text:
        return text
    out = text
    if "$" in out or "\\(" in out or "\\[" in out:
        out = _LATEX_DISPLAY.sub(lambda m: latex_to_plain(m.group(1)), out)
        out = _DISPLAY_BRACKET_SPAN.sub(lambda m: latex_to_plain(m.group(1)), out)
        out = _INLINE_PAREN_SPAN.sub(lambda m: latex_to_plain(m.group(1)), out)
        out = _LATEX_INLINE.sub(
            lambda m: (
                latex_to_plain(m.group(1)) if looks_like_inline_math(m.group(1)) else m.group(0)
            ),
            out,
        )
    # Last, so what is inside a delimited span is converted with the rest of its formula.
    out = bare_tex_to_unicode(out)
    if "_{" in out or "^{" in out:
        out = BARE_SCRIPT_RE.sub(lambda m: latex_to_plain(m.group(0)), out)
    return out


def split_formula_row(text: str) -> tuple[str, str] | None:
    """``(label, math)`` of a "label: \\( x = … \\)" row: text ending in an equation.

    Handbooks list formulas this way, one per row; prose that merely mentions
    ``$x = 2$`` mid-sentence does not end with it. None for anything else.
    """
    t = (text or "").strip()
    pattern = (
        _INLINE_PAREN_SPAN if t.endswith("\\)") else _LATEX_INLINE if t.endswith("$") else None
    )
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
