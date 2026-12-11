"""Who may see and change which documents.

Library staff split in two: the summariser (LIBRARY + MEMBER) works on their own
uploads like a teacher does; the reviewer ("Hiệu đính, phê duyệt", LIBRARY +
REVIEWER) uploads nothing and runs nothing, but sees every document owned by a
LIBRARY-group account — library staff and the integration service account — and
is the only one who approves and pushes to the library; ADMIN manages accounts,
not content decisions. A teacher's documents are never shown to a reviewer.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select

from data.db_models import Document, User

MEMBER, REVIEWER, ADMIN = "MEMBER", "REVIEWER", "ADMIN"
ROLES = (MEMBER, REVIEWER, ADMIN)
# The only group a reviewer works on; also the only group a reviewer may belong to.
REVIEWED_GROUP = "LIBRARY"

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_DOC = "/api/v2/documents/{document_id}"
# Writes a reviewer may make: the digest (POST /digest only assembles it), the
# approval and the library push. Anything else under /api/v2/documents is refused.
_REVIEWER_WRITES = frozenset(
    {
        ("POST", f"{_DOC}/digest"),
        ("PATCH", f"{_DOC}/digest"),
        ("PUT", f"{_DOC}/digest/admin"),
        ("PUT", f"{_DOC}/digest/termbase"),
        ("PUT", f"{_DOC}/digest/kind"),
        ("PUT", f"{_DOC}/review"),
        ("POST", f"{_DOC}/library-sync"),
    }
)


def can_approve(user) -> bool:
    """Approve / unapprove a document and push it to the library."""
    return user.role == REVIEWER


def visible_documents(user):
    """SQL filter on `Document` for what `user` may list; None means everything."""
    if user.role == ADMIN:
        return None
    if user.role == REVIEWER:
        return Document.user_id.in_(select(User.id).where(User.group == REVIEWED_GROUP))
    return Document.user_id == user.id


def can_see(user, doc: Document) -> bool:
    """`visible_documents` for one loaded document."""
    if user.role == ADMIN:
        return True
    if user.role == REVIEWER:
        owner: Optional[User] = doc.user
        return owner is not None and owner.group == REVIEWED_GROUP
    return doc.user_id == user.id


def reviewer_may_call(method: str, route_path: str) -> bool:
    """Whether a reviewer may call this document route (its template path)."""
    return method in _SAFE_METHODS or (method, route_path) in _REVIEWER_WRITES
