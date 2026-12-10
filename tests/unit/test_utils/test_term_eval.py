"""Term accuracy of a translation against a sense-level dictionary: strict (the preferred
rendering), lenient (any accepted rendering) and consistency (one rendering per term)."""

from utils.term_eval import score_terms
from utils.terminology import Dictionary, Entry, Sense

DICT = Dictionary(
    name="t",
    entries=(
        Entry(src=("duty cycle",), senses=(Sense("hệ số lấp đầy", alt=("tỉ số chu kỳ",)),)),
        Entry(src=("freewheeling diode",), senses=(Sense("điốt không", alt=("điốt xả",)),)),
        Entry(src=("MOSFET",), senses=(Sense("MOSFET"),)),
    ),
)


def test_strict_lenient_and_consistency():
    pairs = [
        ("The duty cycle is 0.5.", "Hệ số lấp đầy là 0,5."),
        ("Duty cycles above 0.9.", "Tỉ số chu kỳ trên 0,9."),
        ("A duty cycle limit.", "Giới hạn chu kỳ nhiệm vụ."),
        ("The freewheeling diode conducts.", "Điốt chặn dẫn điện."),
        ("The MOSFET turns on.", "MOSFET mở."),  # kept as is: not scored
    ]

    s = score_terms(pairs, DICT)

    assert s["occurrences"] == 4
    assert s["strict"] == 1 / 4
    assert s["lenient"] == 2 / 4
    # duty cycle: hệ số lấp đầy / tỉ số chu kỳ / neither → majority 1 of 3
    assert s["consistency"] == 1 / 3
    missed = {m["term"]: m for m in s["missed"]}
    assert missed["freewheeling diode"]["expected"] == "điốt không"
    assert missed["duty cycle"]["count"] == 1


def test_a_chosen_sense_is_scored_instead_of_the_first():
    d = Dictionary(
        name="t",
        entries=(
            Entry(
                src=("topology",),
                senses=(
                    Sense("cấu hình mạch", when="circuits"),
                    Sense("cấu trúc mạng", when="networks"),
                ),
            ),
        ),
    )
    pairs = [("Grid topology.", "Cấu trúc mạng lưới điện.")]

    assert score_terms(pairs, d)["strict"] == 0
    assert score_terms(pairs, d, chosen={"topology": 1})["strict"] == 1


def test_an_untranslated_unit_is_counted_apart_not_as_a_term_miss():
    pairs = [
        ("The duty cycle is 0.5.", "The duty cycle is 0.5."),
        ("The duty cycle is 0.6.", "Hệ số lấp đầy là 0,6."),
    ]

    s = score_terms(pairs, DICT)

    assert s["occurrences"] == 1 and s["strict"] == 1
    assert s["untranslated_units"] == 1
