"""DOMAIN_PROFILE: one stage that names the document's specialty and pins its terms."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from services.domain_profile_service import DomainProfileService, outline_titles

PROFILE = {
    "field": {"vi": "Khoa học và kỹ thuật quân sự", "en": "Military science and engineering"},
    "discipline": {"vi": "Vũ khí", "en": "Weapons"},
    "specialty": {"vi": "Đạn đạo học", "en": "Ballistics"},
    "summary_en": "A textbook on ballistics.",
}
TERMS = [
    {"src": "Interior Ballistics", "vi": "Đạn đạo trong", "en": "Interior Ballistics"},
    {"src": "Shaped Charges", "vi": "Đạn lõm", "en": "Shaped charge"},
]
INPUTS = {
    "title": "Ballistics",
    "source_language": "en",
    "outline": ["Interior Ballistics", "Shaped Charges"],
    "excerpt": "Ballistics: theory and design of guns and ammunition",
    "explicit_kind": "book",
}


def _llm(*answers):
    llm = MagicMock()
    llm.chat_completion = AsyncMock(side_effect=list(answers))
    llm.extract_json = lambda text: json.loads(text)
    return llm


async def _run(llm, inputs=INPUTS):
    svc = DomainProfileService()
    saved = {}
    with (
        patch("api.dependencies.get_llm_client", return_value=llm),
        patch.object(svc, "_load_inputs", return_value=inputs),
        patch.object(
            svc, "_save", side_effect=lambda doc, p, t: saved.update(profile=p, termbase=t)
        ),
        patch.object(svc, "_progress"),
    ):
        result = await svc.run_for_pipeline("DOC_001")
    return result, saved


class TestRun:
    @pytest.mark.asyncio
    async def test_saves_the_profile_and_the_termbase(self):
        llm = _llm(json.dumps(PROFILE), json.dumps(TERMS))

        _, saved = await _run(llm)

        assert saved["profile"]["specialty"]["vi"] == "Đạn đạo học"
        assert saved["termbase"]["Shaped Charges"] == {
            "vi": "Đạn lõm",
            "en": "Shaped charge",
            "origin": "model",
        }

    @pytest.mark.asyncio
    async def test_termbase_prompt_carries_the_domain_and_the_headings(self):
        llm = _llm(json.dumps(PROFILE), json.dumps(TERMS))

        await _run(llm)

        terms_prompt = llm.chat_completion.call_args_list[1].args[0]
        assert "Đạn đạo học" in terms_prompt
        assert "Interior Ballistics" in terms_prompt

    @pytest.mark.asyncio
    async def test_an_unparseable_profile_keeps_only_the_kind_and_does_not_raise(self):
        llm = MagicMock()
        llm.chat_completion = AsyncMock(return_value="not json")
        llm.extract_json = MagicMock(side_effect=ValueError("bad"))

        result, saved = await _run(llm)

        assert saved == {"profile": {"doc_kind": "book"}, "termbase": {}}
        assert result["terms"] == 0

    @pytest.mark.asyncio
    async def test_records_the_document_kind_with_the_profile(self):
        llm = _llm(json.dumps(PROFILE), json.dumps(TERMS))

        _, saved = await _run(llm, {**INPUTS, "explicit_kind": "proceedings"})

        assert saved["profile"]["doc_kind"] == "proceedings"


class TestOutlineTitles:
    def test_keeps_top_levels_strips_numbering_and_drops_repeats(self):
        tree = {
            "title": "Doc",
            "children": [
                {
                    "title": "Chapter 1 Interior Ballistics",
                    "children": [
                        {
                            "title": "1.1 Ballistic Disciplines",
                            "children": [{"title": "deep heading that is cut", "children": []}],
                        }
                    ],
                },
                {"title": "Interior Ballistics", "children": []},
            ],
        }

        assert outline_titles(tree, depth=2) == ["Interior Ballistics", "Ballistic Disciplines"]


def _dictionary():
    from utils.terminology import Dictionary, Entry, Sense

    return Dictionary(
        name="t",
        entries=(
            Entry(src=("duty cycle",), senses=(Sense("hệ số lấp đầy", alt=("tỉ số chu kỳ",)),)),
            Entry(src=("freewheeling diode",), senses=(Sense("điốt hoàn năng lượng"),)),
            Entry(src=("buck converter",), senses=(Sense("bộ biến đổi buck"),)),
            Entry(src=("snubber",), senses=(Sense("mạch dập"),)),
            Entry(src=("half-bridge",), senses=(Sense("nửa cầu"),)),
            Entry(
                src=("topology",),
                senses=(
                    Sense("cấu hình mạch", when="converter circuits"),
                    Sense("cấu trúc mạng", when="networks and grids"),
                ),
            ),
        ),
    )


DICT_TEXT = (
    "The duty cycle sets the output. A freewheeling diode carries the current. "
    "The buck converter and its snubber. A half-bridge leg. The duty cycle again. "
    "Grid topology matters for the network operator. Each topology of the grid."
)


async def _run_with_dictionary(llm, inputs, existing=None):
    svc = DomainProfileService()
    saved = {}
    with (
        patch("api.dependencies.get_llm_client", return_value=llm),
        patch("services.domain_profile_service.load_dictionaries", return_value=(_dictionary(),)),
        patch.object(svc, "_load_inputs", return_value=inputs),
        patch.object(
            svc, "_save", side_effect=lambda doc, p, t: saved.update(profile=p, termbase=t)
        ),
        patch.object(svc, "_progress"),
    ):
        await svc.run_for_pipeline("DOC_001")
    return saved


class TestDictionaryTerms:
    """The termbase was one unchecked model answer: «Non-isolated → cách ly»,
    «МОПБТ → MOSFET», «duty cycle → chu kỳ nhiệm vụ» (5% of 472 terms wrong)."""

    @pytest.mark.asyncio
    async def test_a_dictionary_term_is_pinned_with_its_accepted_renderings(self):
        llm = _llm(json.dumps(PROFILE), json.dumps({"topology": 1}), json.dumps([]))

        saved = await _run_with_dictionary(llm, {**INPUTS, "text": DICT_TEXT})

        row = saved["termbase"]["duty cycle"]
        assert row["vi"] == "hệ số lấp đầy" and row["alt"] == ["tỉ số chu kỳ"]
        assert row["origin"] == "dictionary"

    @pytest.mark.asyncio
    async def test_an_ambiguous_term_takes_the_sense_the_document_uses(self):
        llm = _llm(json.dumps(PROFILE), json.dumps({"topology": 2}), json.dumps([]))

        saved = await _run_with_dictionary(llm, {**INPUTS, "text": DICT_TEXT})

        sense_prompt = llm.chat_completion.call_args_list[1].args[0]
        assert "networks and grids" in sense_prompt and "Grid topology" in sense_prompt
        assert saved["termbase"]["topology"]["vi"] == "cấu trúc mạng"
        assert saved["termbase"]["topology"]["sense"] == 1

    @pytest.mark.asyncio
    async def test_a_proposed_term_is_checked_and_headings_are_not_terms(self):
        proposals = [
            {"src": "Non-isolated dual driver", "vi": "Mạch lái kép cách ly", "en": ""},
            {"src": "Laying Out the Printed Circuit Board for Low Noise", "vi": "x", "en": ""},
            {"src": "Duty Cycle", "vi": "Chu kỳ nhiệm vụ", "en": ""},
            {"src": "Plugged cells", "vi": "Cell lấp đầy", "en": ""},
        ]
        review = [
            {
                "src": "Non-isolated dual driver",
                "verdict": "fix",
                "vi": "mạch lái kép không cách ly",
            },
            {"src": "Plugged cells", "verdict": "drop"},
        ]
        llm = _llm(
            json.dumps(PROFILE),
            json.dumps({"topology": 1}),
            json.dumps(proposals),
            json.dumps(review),
        )

        saved = await _run_with_dictionary(llm, {**INPUTS, "text": DICT_TEXT})

        tb = saved["termbase"]
        assert tb["Non-isolated dual driver"]["vi"] == "mạch lái kép không cách ly"
        assert "Plugged cells" not in tb
        assert "Laying Out the Printed Circuit Board for Low Noise" not in tb
        assert "Duty Cycle" not in tb and tb["duty cycle"]["vi"] == "hệ số lấp đầy"
        review_prompt = llm.chat_completion.call_args_list[3].args[0]
        assert "Non-isolated dual driver" in review_prompt and "Duty Cycle" not in review_prompt


class TestMergeKeepsHumanCorrections:
    def test_a_corrected_row_survives_and_a_generated_one_is_replaced(self):
        from utils.domain_profile import merge_termbase

        existing = {
            "duty cycle": {"vi": "tỷ số chu kỳ", "en": "duty cycle"},
            "Plugged cells": {"vi": "Cell lấp đầy", "en": "", "origin": "model"},
        }
        generated = {"duty cycle": {"vi": "hệ số lấp đầy", "en": "", "origin": "dictionary"}}

        merged = merge_termbase(existing, generated)

        assert merged["duty cycle"]["vi"] == "tỷ số chu kỳ"
        assert "Plugged cells" not in merged


class TestProposalsAgreeWithTheDictionary:
    """Live run: «Quasi-Resonant Topologies → cấu trúc cộng hưởng giả» and
    «FULL-BRIDGE RESONANT → mạch toàn cầu cộng hưởng» contradicted the dictionary, and
    «Linear versus Switching Power Supplies» (a heading) passed as a term."""

    @pytest.mark.asyncio
    async def test_contradicting_rows_and_whole_headings_are_dropped(self):
        proposals = [
            {"src": "Half-Bridge Resonant", "vi": "Mạch toàn cầu cộng hưởng", "en": ""},
            {"src": "Half-Bridge Leg", "vi": "Nhánh nửa cầu", "en": ""},
            {"src": "Linear versus Switching Power Supplies", "vi": "Nguồn tuyến tính", "en": ""},
            {"src": "The Lossless Snubber", "vi": "Mạch dập không tổn hao", "en": ""},
            {"src": "Interleaved Converters", "vi": "Bộ biến đổi xen kẽ", "en": ""},
        ]
        llm = _llm(json.dumps(PROFILE), json.dumps({"topology": 1}), json.dumps(proposals), "[]")
        inputs = {
            **INPUTS,
            "text": DICT_TEXT,
            "outline": ["Linear versus Switching Power Supplies", "Interleaved Converters"],
        }

        saved = await _run_with_dictionary(llm, inputs)

        tb = saved["termbase"]
        assert "Half-Bridge Resonant" not in tb
        assert tb["Half-Bridge Leg"]["vi"] == "Nhánh nửa cầu"
        assert "Linear versus Switching Power Supplies" not in tb
        assert "The Lossless Snubber" not in tb
        assert "Interleaved Converters" in tb


class TestKeepUntranslated:
    @pytest.mark.asyncio
    async def test_the_review_can_leave_a_term_in_english(self):
        proposals = [{"src": "Cogging Torque Ripple", "vi": "Gợn mô-men răng cưa", "en": ""}]
        review = [{"src": "Cogging Torque Ripple", "verdict": "keep"}]
        llm = _llm(
            json.dumps(PROFILE),
            json.dumps({"topology": 1}),
            json.dumps(proposals),
            json.dumps(review),
        )

        saved = await _run_with_dictionary(llm, {**INPUTS, "text": DICT_TEXT})

        row = saved["termbase"]["Cogging Torque Ripple"]
        assert row["vi"] == "Cogging Torque Ripple" and row["keep"] is True
        terms_prompt = llm.chat_completion.call_args_list[2].args[0]
        assert "no settled Vietnamese term" in terms_prompt
