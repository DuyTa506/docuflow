"""Pure helpers of scripts/quality_snapshot.py: OCR script mix, source-language units,
leaked TeX command names, untranslated caption labels and search phrases."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "quality_snapshot.py"


@pytest.fixture(scope="module")
def qs():
    spec = importlib.util.spec_from_file_location("quality_snapshot", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- OCR ---------------------------------------------------------------------


def test_script_mix_counts_letters_per_script(qs):
    mix = qs.script_mix("abcd Жзик 电路 $\\alpha$ <td>x</td> 123")
    assert mix["latin"] == pytest.approx(5 / 11)  # abcd + the cell's x; math and tags dropped
    assert mix["cyrillic"] == pytest.approx(4 / 11)
    assert mix["han"] == pytest.approx(2 / 11)


def test_script_mix_of_letterless_text_is_empty(qs):
    assert qs.script_mix("123 $x$ ---") == {"latin": 0.0, "cyrillic": 0.0, "han": 0.0, "other": 0.0}


def test_empty_page_ignores_markup_and_whitespace(qs):
    assert qs.is_empty_page("  <center></center>\n\n ## \n")
    assert qs.is_empty_page("<!-- image -->")
    assert qs.is_empty_page("")
    assert not qs.is_empty_page("Chapter 1. Power semiconductor devices")


def test_a_divider_page_with_only_a_title_is_not_empty(qs):
    assert not qs.is_empty_page("## Buck Converter")
    assert not qs.is_empty_page("SEPIC")


def test_ocr_placeholder_page_is_recognised(qs):
    assert qs.is_failed_ocr_page("[Trang 12: OCR không đọc được — vòng lặp token]")
    assert not qs.is_failed_ocr_page("Some real page text")


# --- Translation: language of a unit ----------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Hình 3. Hàm bão hòa.",
        "Nếu dòng cực cổng $I_G$ được bơm vào, các dòng cực phát sẽ tăng lên.",
        "Transformer - Cách ly giữa sơ cấp và thứ cấp",
        "Figure 1.25: Mạch Snubber di/dt cho IGCT",
        "(B) Sáu gói cho Front End và Half Bridge cho Rear End",
    ],
)
def test_vietnamese_units_are_not_source_language(qs, text):
    assert qs.unit_language_status(text, "text") == "translated"


@pytest.mark.parametrize(
    "text,lang",
    [
        ("The switching losses increase with the junction temperature of the device.", "en"),
        ("Le système de commande est basé sur une structure en cascade.", "fr"),
        ("Силовые полупроводниковые приборы широко применяются в преобразователях.", "ru"),
    ],
)
def test_source_language_units_are_flagged(qs, text, lang):
    assert qs.unit_language_status(text, "text", lang) == "source"


def test_vietnamese_letters_french_shares_count_when_the_source_is_not_french(qs):
    assert (
        qs.unit_language_status("4.2.1. Thông tin chung về thiết bị", "title", "ru") == "translated"
    )
    assert qs.unit_language_status("Thông tin chung tin chung", "title", "fr") == "source"


def test_a_long_paragraph_mentioning_a_year_and_ieee_is_not_a_reference(qs):
    text = (
        "The converter was first described in 1994 and later standardised by IEEE; "
        "since then the topology has spread to most traction drives."
    )
    assert qs.excluded_reason(text, "text") is None


@pytest.mark.parametrize(
    "text",
    [
        "Dubarry, M.; Devie, A.; Liaw, B.Y. The value of battery diagnostics and prognostics. "
        "J. Energy Power Sources 2014 , 1 , 242-249.",
        "[Amm17] Abdelkarim Ammar, AmorBourek, Abdelhamid Benakcha, Nonlinear SVM DTC for "
        "induction motor drive using input-output feedback linearization",
        "J. Banks, Simulation in practice, AGIFORS 2002, Rome (2002).",
        "C. De Almeida, Methods of study of power converters for a systematic analysis, "
        "CERN Accelerator School: Power Converters",
        "van der Linden, Expert C Programming: Deep C Secrets (Prentice Hall, New Jersey, 1994).",
        "K.A. Olive et al. (Particle Data Group), Chin. Phys. C, 38, 090001 (2014).",
    ],
)
def test_unnumbered_and_keyed_references_are_references(qs, text):
    assert qs.excluded_reason(text, "text") == "reference"


def test_a_numbered_toc_line_without_leaders_is_toc(qs):
    line = "6.5.3. Тиристорно-конденсаторные регуляторы с дозированной передачей энергии 342"
    assert qs.excluded_reason(line, "text") == "toc"


def test_toc_language_is_reported_apart(qs):
    english = (
        "1.1 Introduction to converters .......... 3\n1.2 Power diodes and rectifiers .......... 7"
    )
    vietnamese = (
        "1.1 Giới thiệu bộ biến đổi .......... 3\n1.2 Điốt công suất và chỉnh lưu .......... 7"
    )
    assert qs.is_source_text(english, "en")
    assert not qs.is_source_text(vietnamese, "en")


def test_numbered_russian_reference_is_a_reference(qs):
    text = "82. Копылов И.П. Электрические машины. М. : Энергоатомиздат, 1980."
    assert qs.excluded_reason(text, "text") == "reference"


@pytest.mark.parametrize(
    "text,label,reason",
    [
        ("$$ V_{out} = D \\cdot V_{in} $$", "equation", "math"),
        ("\\( V_{N_{p},min} = -V_{in} \\)", "text", "math"),
        (
            "[6] S. Ogasawara and H. Akagi, “Analysis of variation of neutral point "
            "potential,” in Conf. Rec. IEEE IAS, 1993, pp. 965–970.",
            "text",
            "reference",
        ),
        (
            "W. Smith and S. Erdman, A note on the inversion of complex matrices, "
            "IEEE Transactions on Automatic Control, vol. 19, no. 1, 1974.",
            "text",
            "reference",
        ),
        ("Paul Scherrer Institute, Villigen, Switzerland", "text", "name"),
        ("Synchrotron SOLEIL, Gif-sur-Yvette, France", "text", "name"),
        ("Alberto Sanchez 1, *, Elías Todorovich 2,3 and Angel de Castro 1", "text", "name"),
        ("contact: power.lab@example.org http://www.example.org/products", "text", "link"),
        (
            "1.1 Introduction .......... 3\n1.2 Power diodes .......... 7\n"
            "1.3 Thyristors and their gate circuits .......... 12",
            "text",
            "toc",
        ),
        ("for (i = 0; i < n; i++) { x[i] = y[i] * k; }", "text", "code"),
        ("CCM & DCM.", "sub_title", "short"),
        ("(img_content)[figure]", "figure", "short"),
        (
            "I ripple = 1 L 1 · ( 1 2 · V in · n s n p - V f - V out ) · V out 1 2 · V",
            "text",
            "math",
        ),
        (
            "<table><tr><td>Allied Electronics</td><td>www.alliedelec.com</td>"
            "<td>(800) 433-5700</td></tr><tr><td>Arrow Electronics</td><td>Brazil</td>"
            "<td>Hong Kong</td></tr></table>",
            "table",
            "name",
        ),
    ],
)
def test_units_out_of_scope_are_excluded(qs, text, label, reason):
    assert qs.excluded_reason(text, label) == reason
    assert qs.unit_language_status(text, label) == f"excluded:{reason}"


def test_greek_symbols_in_a_vietnamese_formula_line_are_not_source_language(qs):
    assert qs.unit_language_status("Với: ωs = ∂θs/dt và ωr = ∂θr/dt", "text") != "source"


def test_source_lines_finds_untranslated_sentences_inside_a_translated_block(qs):
    block = (
        "Bộ biến đổi tăng áp được dùng rộng rãi trong các hệ thống điện mặt trời.\n"
        "Figure 2.23: Fourier analysis of the output waveforms of the reduced model\n"
        "Short label\n"
        "[3] A. Author, Some paper title, IEEE Trans., vol. 3, pp. 1-9, 2001."
    )
    assert qs.source_lines(block, "en") == 1


def test_foreign_residue_counts_cyrillic_and_han_words(qs):
    assert qs.foreign_residue_words("Bộ biến đổi (преобразователь напряжения) 电路") == 3
    assert qs.foreign_residue_words("Bộ biến đổi điện áp") == 0


# --- Translation: leaked TeX command names ------------------------------------


def test_latex_leaks_counts_names_that_reach_the_printed_text(qs):
    assert qs.latex_leaks("Tín hiệu $\\Conduction$ và $\\foo{x}$") == {"Conduction": 1, "foo": 1}
    assert qs.latex_leaks("bảng \\unknowncmd ở đây") == {"unknowncmd": 1}


def test_latex_leaks_ignores_commands_that_convert_or_print_their_own_name(qs):
    assert qs.latex_leaks("Hàm $\\sin(2\\pi t)$ và $\\mathrm{d}x$, $\\frac{a}{b}$") == {}
    assert qs.latex_leaks("$\\left( x \\right)$ và $\\overline{x}$") == {}
    # \\sin prints "sin", which holds "in": not a leak of \\in.
    assert qs.latex_leaks("$\\sin x \\in A$") == {}
    # Russian function names print as themselves.
    assert qs.latex_leaks("$\\varphi = \\arctg x + \\tg y$") == {}


def test_latex_leaks_flags_environments_that_print_as_words(qs):
    assert qs.latex_leaks("$\\begin{array}{cc}a&b\\end{array}$") == {"begin": 1, "end": 1}


def test_latex_leaks_do_not_flag_words_that_were_already_in_the_text(qs):
    # "pin" is text, not a leaked \pi: the count must not move.
    assert qs.latex_leaks("pin $\\pi$ pin") == {}


# --- Translation: caption labels -----------------------------------------------


def test_caption_label_status_per_line(qs):
    text = "Figure 1.24: Quá trình khóa của một IGCT\nHình 1.1: Các công tắc hỗn hợp\nVăn bản"
    assert qs.caption_lines(text) == {"captions": 2, "untranslated": 1}
    assert qs.caption_lines("Рис. 3.12. Cấu trúc") == {"captions": 1, "untranslated": 1}
    assert qs.caption_lines("## Bảng 2: Dữ liệu kỹ thuật") == {"captions": 1, "untranslated": 0}
    assert qs.caption_lines("Tableau 4 – Paramètres") == {"captions": 1, "untranslated": 1}


def test_translation_metrics_over_elements(qs):
    elements = [
        {
            "page_number": 1,
            "label": "text",
            "text_content": "Bộ biến đổi tăng áp được dùng rộng rãi.",
        },
        {
            "page_number": 1,
            "label": "text",
            "text_content": "The switching losses increase with temperature.",
        },
        {
            "page_number": 2,
            "label": "figure",
            "text_content": "Figure 2.1: Sơ đồ khối của bộ biến đổi",
        },
        {"page_number": 2, "label": "equation", "text_content": "$$\\Conduction$$"},
        {
            "page_number": 3,
            "label": "text",
            "text_content": "Tín hiệu $\\foo{x}$ được đo bằng cảm biến dòng.",
        },
    ]
    m = qs.translation_metrics(elements, "en")
    assert m["units"] == 5
    assert m["scored_units"] == 4
    assert m["source_units"] == 1
    assert m["source_share"] == pytest.approx(0.25)
    assert m["excluded"] == {"math": 1}
    assert m["latex_leaks"] == 1  # the equation-labelled unit is drawn as an image, not text
    assert (m["caption_lines"], m["caption_untranslated"]) == (1, 1)


def test_translation_metrics_counts_toc_lines_left_in_the_source_language(qs):
    toc = (
        "1.1 Giới thiệu bộ biến đổi .......... 3\n"
        "1.2 Power diodes and rectifiers .......... 7\n"
        "1.3 Thyristor và mạch kích .......... 12"
    )
    m = qs.translation_metrics([{"page_number": 2, "label": "text", "text_content": toc}], "en")
    assert m["excluded"] == {"toc": 1}
    assert (m["toc_lines"], m["toc_source_lines"]) == (3, 1)


# --- Search phrases ------------------------------------------------------------


def test_pick_phrases_takes_plain_word_runs_spread_over_the_text(qs):
    words = [chr(97 + i // 26) + chr(97 + i % 26) + "tron" for i in range(50)]
    text = "\n".join(
        f"Paragraph {i} explains {w} behaviour inside rectifiers" for i, w in enumerate(words)
    )
    phrases = qs.pick_phrases(text, count=5, words=4)
    assert len(phrases) == 5
    assert len(set(p["phrase"] for p in phrases)) == 5
    assert [p["position"] for p in phrases] == sorted(p["position"] for p in phrases)
    for p in phrases:
        assert len(p["phrase"].split()) == 4
        assert p["phrase"] in text


def test_pick_phrases_skips_math_tables_and_links(qs):
    text = (
        "$V = I R$ resistance voltage current relation\n"
        "| cell | another cell | third cell |\n"
        "see http://example.org for detailed documentation here\n"
        "Thermal impedance determines junction temperature behaviour"
    )
    phrases = qs.pick_phrases(text, count=1, words=4)
    assert phrases[0]["phrase"] == "Thermal impedance determines junction"


# --- Report ------------------------------------------------------------------------


def test_markdown_tables_render_one_row_per_document(qs):
    snapshot = {
        "documents": [
            {
                "id": "DOC_001",
                "source_language": "en",
                "ocr": {
                    "pages": 2,
                    "empty_pages": 0,
                    "failed_pages": 0,
                    "avg_chars_per_page": 1500.0,
                    "script_mix": {"latin": 1.0, "cyrillic": 0.0, "han": 0.0, "other": 0.0},
                },
                "translation": None,
                "digest": None,
                "search": None,
            }
        ]
    }
    md = qs.render_markdown(snapshot)
    assert "| DOC_001 |" in md
    assert md.count("| DOC_001 |") >= 1
