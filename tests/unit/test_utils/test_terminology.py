"""Terms were found by exact substring: "Diodes" missed "diode", and a Russian term
missed every case form but the one in the headings ("запираемых тиристоров")."""

from utils.terminology import Dictionary, Entry, Sense, find_terms, renders


def test_plural_and_case_forms_are_found():
    found = find_terms("Two freewheeling Diodes clamp the bus.", ["freewheeling diode"])

    assert found == {"freewheeling diode": 1}


def test_a_russian_term_is_found_in_another_case():
    text = "Схемы на запираемом тиристоре и два запираемых тиристора."

    assert find_terms(text, ["запираемый тиристор"]) == {"запираемый тиристор": 2}


def test_the_longest_term_wins_and_its_words_are_not_counted_again():
    found = find_terms(
        "The inverting buck-boost converter.",
        ["buck-boost converter", "inverting buck-boost converter", "converter"],
    )

    assert found == {"inverting buck-boost converter": 1}


def test_a_word_inside_a_longer_word_is_not_a_hit():
    assert find_terms("Reconverters and converters.", ["converter"]) == {"converter": 1}


def test_a_rendering_is_recognised_whatever_its_case_or_hyphen():
    assert renders("Mạch Đẩy-kéo hai khóa", ["đẩy kéo"])
    assert renders("bộ biến đổi Flyback", ["Bộ biến đổi flyback"])
    assert not renders("điốt chặn", ["điốt không", "điốt hoàn năng lượng"])
    # a rendering must be a whole phrase, not the start of a longer word
    assert not renders("khóa được", ["khóa đ"])


class TestDictionary:
    def _dictionary(self):
        return Dictionary(
            name="t",
            entries=(
                Entry(src=("duty cycle", "duty ratio"), senses=(Sense("hệ số lấp đầy"),)),
                Entry(
                    src=("topology",),
                    senses=(
                        Sense("cấu hình mạch", alt=("tô-pô mạch",), when="converter circuits"),
                        Sense("cấu trúc mạng", when="networks, grids"),
                    ),
                ),
            ),
        )

    def test_every_source_form_leads_to_its_entry(self):
        d = self._dictionary()

        assert d.lookup("Duty ratio").senses[0].vi == "hệ số lấp đầy"
        assert d.lookup("topologies") is d.lookup("topology")
        assert d.lookup("buck") is None

    def test_hits_count_distinct_entries_in_a_text(self):
        d = self._dictionary()

        assert d.hits("Duty cycle and duty ratio, then two topologies.") == 2

    def test_the_shipped_dictionaries_load_and_every_entry_has_a_rendering(self):
        from utils.terminology import load_dictionaries

        dictionaries = load_dictionaries()

        assert dictionaries
        for d in dictionaries:
            for e in d.entries:
                assert e.src and e.senses and all(s.vi for s in e.senses), e
                if len(e.senses) > 1:
                    assert all(s.when for s in e.senses), e


def test_derived_words_are_not_the_same_term():
    """Snowball made "module", "modulation" and "modulator" one stem, and "UPS" "up"."""
    text = "The IGBT module, its modulation, a step-up chopper, the observed value."

    assert find_terms(text, ["modulator", "uninterruptible power supply", "UPS", "observer"]) == {}
    assert find_terms("Two IGBT modules.", ["IGBT module"]) == {"IGBT module": 1}


def test_terms_inside_formulas_are_ignored():
    text = r"The ripple is \( I_{ripple} / 2 \) and $V_{ripple}$."

    assert find_terms(text, ["ripple"]) == {"ripple": 1}
    assert not renders(r"Độ gợn \( I_{nhấp nhô} \)", ["nhấp nhô"])
