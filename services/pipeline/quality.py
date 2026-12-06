"""Quality gates for digest pipeline output."""

from typing import Any, Optional

from config.settings import settings
from data.database import get_db_manager
from data.db_models import Document, MainContent, Summary, TreeIndex
from services.digest_service import DigestService
from services.pipeline.constants import STAGE_LABELS
from utils.ctdt_catalog import has_entries, load_catalog
from utils.digest_format import abstract_sentence_range, is_chapter_schema
from utils.doc_kind import BOOK, PROCEEDINGS

# The official template lists exactly this many keywords in §2.3.
KEYWORD_TARGET = 20


def keyword_shortfall(digest: Any) -> Optional[tuple[int, int]]:
    """(have, wanted) when §2.3 holds fewer keywords than this document's length calls for."""
    keywords = list(getattr(digest, "keywords", None) or [])
    wanted = getattr(digest, "keyword_target", KEYWORD_TARGET)
    return (len(keywords), wanted) if keywords and len(keywords) < wanted else None


def _entry_field(entry: Any, name: str) -> Any:
    """A §2.2 entry is a ChapterEntry in production and a dict in older callers."""
    return entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)


def abstract_length_warning(count: int, length: Optional[str]) -> Optional[str]:
    """Warn when §2.1 is well outside the chosen length (same slack as the old 8–20 for 10–15)."""
    low, high = abstract_sentence_range(length)
    if count and (count < low - 2 or count > high + 5):
        return f"Tóm tắt có ~{count} câu (mục tiêu {low}–{high})"
    return None


def build_quality_report(
    document_id: str,
    stage_failures: Optional[dict[str, str]] = None,
    tree_fallback: bool = False,
) -> dict[str, Any]:
    db_manager = get_db_manager()
    with db_manager.session() as db:
        digest = DigestService().assemble(db, document_id)

        has_tree = (
            db.query(TreeIndex).filter(TreeIndex.document_id == document_id).first() is not None
        )
        tree_row = (
            db.query(TreeIndex)
            .filter(TreeIndex.document_id == document_id)
            .order_by(TreeIndex.created_at.desc())
            .first()
        )
        tree_config = (getattr(tree_row, "config", None) or {}) if tree_row else {}
        tree_quality = tree_config.get("tree_quality") or {}

        mc = (
            db.query(MainContent)
            .filter(MainContent.document_id == document_id, MainContent.status == "COMPLETED")
            .order_by(MainContent.created_at.desc())
            .first()
        )
        tree_used = bool(has_tree and mc and is_chapter_schema(mc.details))

        summary = (
            db.query(Summary)
            .filter(Summary.document_id == document_id, Summary.status == "COMPLETED")
            .order_by(Summary.created_at.desc())
            .first()
        )
        abstract_sentences = 0
        if summary and summary.content:
            abstract_sentences = len(
                [
                    s
                    for s in summary.content.replace("!", ".").replace("?", ".").split(".")
                    if s.strip()
                ]
            )

        warnings: list[str] = []
        for stage, err in (stage_failures or {}).items():
            label = STAGE_LABELS.get(stage, stage)
            if "prompt exceeds context" in err.lower() or "prompt budget" in err.lower():
                warnings.append(f"Giai đoạn {label} — prompt vượt context window ({err[:120]})")
            else:
                warnings.append(f"Giai đoạn {label} thất bại — {err[:200]}")
        doc = db.query(Document).filter(Document.id == document_id).first()
        ocr_failures = None
        if doc and isinstance(getattr(doc, "quality_report", None), dict):
            ocr_failures = doc.quality_report.get("ocr_failures")
        failed_ocr_pages = list((ocr_failures or {}).get("pages") or [])
        if failed_ocr_pages:
            preview = ", ".join(str(p) for p in failed_ocr_pages[:12])
            extra = f" (+{len(failed_ocr_pages) - 12})" if len(failed_ocr_pages) > 12 else ""
            warnings.append(
                f"{len(failed_ocr_pages)} trang OCR không đọc được (vòng lặp token): "
                f"{preview}{extra}"
            )
        if tree_fallback:
            warnings.append("Dựng cây mục lục thất bại — tóm tắt/nội dung chạy chế độ fallback")
        if tree_quality.get("ok") is False:
            warnings.append(
                "TreeIndex không đạt ngưỡng chất lượng — "
                f"{tree_quality.get('invalid_title_nodes', 0)}/"
                f"{tree_quality.get('titled_nodes', 0)} tiêu đề không hợp lệ"
            )
        elif tree_config.get("tree_schema_version", 0) < 1 and has_tree:
            warnings.append("TreeIndex phiên bản cũ — nên dựng lại cây mục lục")
        if not has_tree:
            warnings.append(
                "Không có TreeIndex — tóm tắt/nội dung có thể dùng fallback chunk/heading"
            )
        elif not tree_used:
            warnings.append("§2.2 có thể dùng heading fallback thay vì tree-walk")
        length_warning = abstract_length_warning(
            abstract_sentences, getattr(doc, "digest_length", None)
        )
        if length_warning:
            warnings.append(length_warning)
        if "bibliographic" in digest.missing:
            warnings.append("§1 thư mục học thiếu tác giả/NXB/ISBN")
        if "main_content" in digest.missing:
            warnings.append("§2.2 nội dung chính theo chương trống")
        if "keywords" in digest.missing:
            warnings.append("§2.3 từ khóa trống")
        if "usage_scope" in digest.missing:
            # "No programme matched" and "no programme list was ever loaded"
            # look identical in the digest; only the second is actionable.
            if has_entries(load_catalog()):
                warnings.append("§3 phạm vi CTĐT/NNC trống")
            else:
                warnings.append(
                    "§3 phạm vi CTĐT/NNC trống vì chưa nạp danh mục chương trình đào tạo "
                    "— tải lên qua PUT /api/v2/catalog/ctdt"
                )
        if "research_directions" in digest.missing:
            warnings.append("§3 hướng nghiên cứu trống")

        # §2.3 — the template asks for 20 keywords in `Tiếng Việt (nguyên bản)`
        # form. `LIMIT 20` in the assembler is a ceiling, so a short or
        # monolingual list shipped without comment.
        keywords = list(getattr(digest, "keywords", None) or [])
        keyword_task = None
        from data.db_models import Task

        keyword_task = (
            db.query(Task)
            .filter(
                Task.document_id == document_id,
                Task.task_type == "KEYWORDS",
                Task.status == "COMPLETED",
            )
            .order_by(Task.created_at.desc())
            .first()
        )
        keyword_diag = (
            ((getattr(keyword_task, "result", None) or {}).get("diagnostics") or {})
            if keyword_task
            else {}
        )
        if keyword_diag.get("parse_failed"):
            warnings.append("§2.3 từ khóa — phản hồi LLM không parse được JSON")
        rejected = keyword_diag.get("rejected") or {}
        if rejected:
            top_reason = max(rejected, key=rejected.get)
            warnings.append(
                f"§2.3 loại {sum(rejected.values())} từ khóa không hợp lệ "
                f"(chủ yếu: {top_reason})"
            )
        map_diag = keyword_diag.get("map") or {}
        if map_diag.get("total_chunks") and map_diag.get("sampled_chunks"):
            if map_diag["sampled_chunks"] < map_diag["total_chunks"]:
                warnings.append(
                    f"§2.3 map pass lấy mẫu {map_diag['sampled_chunks']}/"
                    f"{map_diag['total_chunks']} đoạn văn bản"
                )
        short = keyword_shortfall(digest)
        if short:
            warnings.append(f"§2.3 chỉ có {short[0]}/{short[1]} từ khóa theo số trang tài liệu")
        if keywords and (getattr(digest, "source_language", "") or "").lower() != "vi":
            monolingual = [
                k for k in keywords if (k.display or "").strip() == (k.keyword or "").strip()
            ]
            if len(monolingual) * 2 >= len(keywords):
                warnings.append(
                    f"§2.3 {len(monolingual)}/{len(keywords)} từ khóa chưa có dạng song ngữ "
                    "«Tiếng Việt (nguyên bản)»"
                )

        # §2.2 unit selection — a tree whose levels come from a percentile cut can
        # yield hundreds of pseudo-chapters, and that used to ship silently.
        details = (mc.details or {}) if mc else {}
        unit_tier = details.get("unit_selection_tier")
        median_unit_chars = details.get("median_unit_chars") or 0
        coverage_ratio = details.get("coverage_ratio")
        chapter_count = len(digest.chapters)
        # The ceiling scales with document length, so read the one actually applied
        # rather than re-deriving it from settings.
        max_units = details.get("max_units") or settings.main_content_max_units
        if max_units and chapter_count > max_units:
            warnings.append(
                f"§2.2 có {chapter_count} mục (ngưỡng {max_units}) — "
                "nghi ngờ phân mạch theo tiêu đề"
            )
        if median_unit_chars and median_unit_chars < settings.main_content_min_unit_chars:
            warnings.append(
                f"§2.2 các mục quá nhỏ (trung vị {median_unit_chars} ký tự) — "
                "nội dung có thể bị phân mảnh"
            )
        if unit_tier == "mass_segmentation":
            warnings.append(
                "§2.2 không nhận diện được tiêu đề chương — đã chia theo khối lượng nội dung"
            )
        if coverage_ratio is not None and coverage_ratio < settings.main_content_unit_coverage_min:
            warnings.append(f"§2.2 chỉ bao phủ {coverage_ratio:.0%} nội dung tài liệu")
        listed = set(details.get("contents_chapters") or [])
        if listed:
            present = {
                _entry_field(c, "heading_ordinal")
                for c in digest.chapters
                if _entry_field(c, "heading_kind") == "chapter"
            }
            absent = sorted(listed - present)
            if absent:
                warnings.append(
                    "§2.2 thiếu chương "
                    + ", ".join(str(n) for n in absent)
                    + " so với mục lục của tài liệu"
                )
        degraded_chapters = (mc.details or {}).get("degraded_chapters", 0) if mc else 0
        if degraded_chapters:
            warnings.append(f"{degraded_chapters} chương dùng văn bản gốc do lỗi LLM khi tóm tắt")
        raw_passthrough_chapters = (
            (mc.details or {}).get("raw_passthrough_chapters", 0) if mc else 0
        )
        if raw_passthrough_chapters:
            warnings.append(
                f"{raw_passthrough_chapters} chương chỉ có tiêu đề gốc do nội dung quá ngắn (chưa qua tóm tắt LLM)"
            )
        auxiliary_sections = (mc.details or {}).get("auxiliary_sections", 0) if mc else 0
        gate_degraded = bool((mc.details or {}).get("gate_degraded")) if mc else False
        if gate_degraded:
            warnings.append(
                "Bước phân loại đề mục §2.2 thất bại — giữ nguyên toàn bộ đề mục, "
                "không gộp phần phụ trợ"
            )

        # Thể loại — mẫu tổng thuật có hai chế độ và chọn nhầm thì §2.1/§2.2
        # sai về thể loại chứ không chỉ sai câu chữ.
        doc_kind = details.get("doc_kind") or BOOK
        doc_kind_source = details.get("doc_kind_source")
        if details.get("doc_kind_degraded"):
            warnings.append(
                "Không phân loại được thể loại tài liệu (LLM lỗi) — đang tổng thuật "
                "theo dạng sách; đặt lại qua PUT /api/v2/documents/{id}/digest/kind"
            )
        if doc_kind == PROCEEDINGS:
            if unit_tier == "mass_segmentation":
                warnings.append(
                    "§2.2 kỷ yếu nhưng ranh giới BBKH cắt theo khối lượng — "
                    "các mục nhiều khả năng không trùng ranh giới bài báo"
                )
            if doc_kind_source == "llm":
                # §2.1 chốt thể loại bằng bằng chứng tất định vì chạy song song
                # với §2.2 — nguồn `llm` nghĩa là từ vựng không bắt được gì, nên
                # tóm tắt chắc chắn vẫn đang viết theo dạng sách.
                warnings.append(
                    "Thể loại «kỷ yếu» do LLM suy đoán (không có từ khóa nào trên bìa), "
                    "nên §2.1 vẫn viết theo dạng sách — xác nhận qua PUT "
                    "/api/v2/documents/{id}/digest/kind rồi chạy lại summarize"
                )

        ok = "abstract" not in digest.missing and "main_content" not in digest.missing

        return {
            "ok": ok,
            "missing": digest.missing,
            "warnings": warnings,
            "doc_kind": doc_kind,
            "doc_kind_source": doc_kind_source,
            "tree_used": tree_used,
            "has_tree_index": has_tree,
            "abstract_sentence_count": abstract_sentences,
            "chapter_count": chapter_count,
            "unit_selection_tier": unit_tier,
            "median_unit_chars": median_unit_chars,
            "coverage_ratio": coverage_ratio,
            "max_units": max_units,
            "raw_passthrough_chapters": raw_passthrough_chapters,
            "auxiliary_sections": auxiliary_sections,
            "gate_degraded": gate_degraded,
            "stage_failures": dict(stage_failures or {}),
            "tree_fallback": tree_fallback,
            "tree_quality": tree_quality,
            "tree_schema_version": tree_config.get("tree_schema_version"),
            "keyword_diagnostics": keyword_diag,
            "ocr_failures": ocr_failures,
        }
