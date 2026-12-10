"""The digest's "Thông tin quản trị CSDL" block.

Free-text fields a librarian fills in — who wrote the digest, who approved it,
when it entered the catalogue, and the codes of the page footnote. They are
stored per document and rendered as-is, except that once the document is
approved an empty summariser / reviewer / entry-date field takes the value the
approval implies (services.document_review_service.approval_admin_values).
"""

from __future__ import annotations

# `catalog_number`, `group` and `summarizer_code` make up the page footnote
# (utils.digest_format.format_footer_code).
DIGEST_ADMIN_KEYS = (
    "reviewer",
    "reviewer_approved",
    "entry_date",
    "catalog_number",
    "group",
    "summarizer_code",
)


def digest_admin_defaults() -> dict:
    return {k: "" for k in DIGEST_ADMIN_KEYS}


def normalize_digest_admin(data) -> dict:
    """Validate a stored or uploaded admin block into its canonical shape."""
    if data is None:
        return digest_admin_defaults()
    if not isinstance(data, dict):
        raise ValueError("Thông tin quản trị phải là một JSON object")

    cleaned = digest_admin_defaults()
    for key in DIGEST_ADMIN_KEYS:
        if key not in data:
            continue
        value = data[key]
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"Trường '{key}' phải là chuỗi")
        cleaned[key] = value.strip()
    return cleaned


def with_approval_values(manual: dict, approval: dict) -> dict:
    """The block as rendered: a typed value wins; an empty field takes the approval's.

    `approval` is empty while the document is a draft, so a draft shows only what
    was typed — exactly as before approval existed.
    """
    return {k: manual.get(k) or approval.get(k, "") for k in DIGEST_ADMIN_KEYS}
