"""Inline LaTeX printed raw in translated PDFs (E2E, Digital Control p.23):
`$T_{sample} = T_S / N$`, `$f_{sample} = N \\cdot f_S$`. PDF text boxes cannot
typeset math, so fragments become readable Unicode text instead: sub/superscript
glyphs where Unicode has them (digits, single letters such as ₛ), else `_x`."""

import pytest

from utils.math_omml import inline_math_to_plain


@pytest.mark.parametrize(
    "src, expected",
    [
        ("chu kỳ $T_{sample} = T_S / N$ giây", "chu kỳ T_sample = T_S / N giây"),
        ("$f_{sample} = N \\cdot f_S$", "f_sample = N · f_S"),
        ("tín hiệu $m_s(t)$ và $x^{2}$", "tín hiệu mₛ(t) và x²"),
        ("\\( \\alpha + \\beta \\)", "α + β"),
        ("$\\frac{a}{b}$", "a/b"),
        ("giá $5 và $10", "giá $5 và $10"),  # currency untouched
    ],
)
def test_inline_math_becomes_plain_text(src, expected):
    assert inline_math_to_plain(src) == expected


@pytest.mark.parametrize(
    "src, expected",
    [
        # Power Topologies Handbook p.86: nested arguments came out as
        # "frac1f_switch · fracV_out + V_fV_in · fracnₛnₚ".
        (
            "FET on: \\( t_{1} = \\frac{1}{f_{switch}} \\cdot "
            "\\frac{V_{out} + V_{f}}{V_{in} \\cdot \\frac{n_{s}}{n_{p}}} \\)",
            "FET on: t₁ = 1/f_switch · (V_out + V_f)/(V_in · nₛ/nₚ)",
        ),
        ("\\( I_{mag} = \\frac{V_{in} \\cdot t_{1}}{L_{p}} \\)", "I_mag = (V_in · t₁)/Lₚ"),
        ("\\( t_{1} = \\sqrt{2 \\cdot I_{out}} \\)", "t₁ = √(2 · I_out)"),
        ("$\\frac{1}{2}$", "1/2"),
    ],
)
def test_nested_fractions_stay_readable(src, expected):
    assert inline_math_to_plain(src) == expected


def test_ocr_doubled_braces_are_still_collapsed():
    """`{{x}}` is OCR noise; `}}` closing two nested groups is not."""
    from utils.math_omml import sanitize_latex_fragment

    assert sanitize_latex_fragment("x^{{2}}") == "x^{2}"
    assert sanitize_latex_fragment("\\frac{1}{f_{switch}}") == "\\frac{1}{f_{switch}}"


def test_partials_and_accents_read_as_symbols():
    """The sliding-mode thesis (p67) showed "S hatS < 0" and "partialS/partialx"."""
    from utils.math_omml import inline_math_to_plain

    assert inline_math_to_plain(r"\(S\hat{S} < 0\)") == "SŜ < 0"
    assert inline_math_to_plain(r"\(\frac{\partial S}{\partial x}\)") == "∂S/∂x"
    assert inline_math_to_plain(r"\(\dot{x} = \nabla f\)") == "ẋ = ∇f"
    assert inline_math_to_plain(r"\(\bar{v}\)") == "v̄"


def test_a_partial_written_against_an_upright_letter():
    r"""The page wrote ``\partial\mathrm{S}``: no space, so dropping \mathrm left ``\partialS``."""
    from utils.math_omml import inline_math_to_plain

    raw = r"\( \mathrm{S}(\mathrm{x})\frac{\partial\mathrm{S}}{\partial\mathrm{x}}\mathrm{g}(\mathrm{x}) \)"
    assert inline_math_to_plain(raw) == "S(x)∂S/∂xg(x)"


def test_varsigma_reads_as_a_symbol_not_its_name():
    r"""Applications of Power Electronics p.120: the translation kept
    ``$\varsigma_2 / \varsigma_1 > 0$`` but the PDF printed "varsigma₂ / varsigma₁ > 0"."""
    src = r"Tiêu chí $\varsigma_2 / \varsigma_1 > 0$ đảm bảo tính ổn định."
    assert inline_math_to_plain(src) == "Tiêu chí ς₂ / ς₁ > 0 đảm bảo tính ổn định."


@pytest.mark.parametrize(
    "src, expected",
    [
        (r"$\forall t \geq 0$", "∀ t ≥ 0"),
        (r"$a \div b$", "a ÷ b"),
        (r"$\ell_1$", "ℓ₁"),
        (r"$x \simeq y$", "x ≃ y"),
        (r"$x \equiv y$", "x ≡ y"),
        (r"$a \wedge b \vee \neg c$", "a ∧ b ∨ ¬ c"),
        (r"$\iota + \upsilon + \varpi + \varrho$", "ι + υ + ϖ + ϱ"),
        (r"$\varDelta V$", "Δ V"),
        (r"$\lvert x \rvert$", "| x |"),
        (r"$\exists x$", "∃ x"),
        # Nikiforidis thesis p.40: "từ trường vecB", "I(t)upmu₀/4π".
        (r"$\vec{B}$", "B\u20d7"),
        (r"$\upmu_0$", "µ₀"),
        (r"$\overline{x}$", "x\u0305"),
        (r"$\overrightarrow{F}$", "F\u20d7"),
        (r"$\underline{u}$", "u\u0332"),
        (r"$\boldsymbol{v}$", "v"),
    ],
)
def test_symbol_commands_read_as_symbols(src, expected):
    assert inline_math_to_plain(src) == expected


def test_greek_names_written_as_words_are_left_alone():
    """Only a TeX command becomes a symbol: "điều chế delta", "alpha" in prose stay words."""
    src = "điều chế delta và bản alpha, kết nối Delta"
    assert inline_math_to_plain(src) == src
