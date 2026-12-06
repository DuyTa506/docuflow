"""What every digest stage knows about its document's specialty and terminology.

``DomainProfileService`` writes it; the other stages read it here and put
``clause()`` in their prompts. A document without a profile (the stage failed,
or it predates it) gives an empty clause, so the stages behave exactly as before.
"""

import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict

from data.database import get_db_manager
from utils.digest_format import DEFAULT_DIGEST_LENGTH, normalize_digest_length
from utils.domain_profile import domain_clause, termbase_glossary
from utils.glossary import glossary_clause
from utils.output_script import set_vietnamese_output

logger = logging.getLogger(__name__)

PROMPT_MAX_TERMS = 40


@dataclass
class DomainContext:
    profile: Dict[str, Any] = field(default_factory=dict)
    termbase: Dict[str, Any] = field(default_factory=dict)
    source_language: str = ""
    digest_length: str = DEFAULT_DIGEST_LENGTH

    def clause(self, text: str = "") -> str:
        """Domain line plus the termbase entries that occur in ``text`` (all of them if no text)."""
        glossary = termbase_glossary(self.termbase)
        terms = glossary_clause(glossary, text, PROMPT_MAX_TERMS) if text else ""
        if not text and glossary:
            terms = glossary_clause(glossary, " ".join(glossary), PROMPT_MAX_TERMS)
        return f"{domain_clause(self.profile)}{terms}"


def load_domain_context(document_id: str) -> DomainContext:
    try:
        from data.db_models import Document

        with get_db_manager().session() as db:
            row = db.query(Document).filter(Document.id == document_id).first()
            if row is None:
                return DomainContext()
            return DomainContext(
                row.domain_profile or {},
                row.termbase or {},
                row.source_language or "",
                normalize_digest_length(getattr(row, "digest_length", None)),
            )
    except Exception as exc:  # the profile only improves wording; never block a stage on it
        logger.warning("domain context unavailable for %s: %s", document_id, exc)
        return DomainContext()


# The document a stage is running for. A ContextVar is per asyncio task, so two
# documents processed in one worker never see each other's terms — and the many
# prompt builders below a stage's entry point need no extra parameter.
_current: ContextVar[DomainContext] = ContextVar("domain_context", default=DomainContext())


def use_domain_context(document_id: str) -> DomainContext:
    """Load the document's context and make it current for this task.

    Every caller is a stage that writes Vietnamese, so this also turns on the
    foreign-script token ban (unless the document itself is zh/ja/ko/th).
    """
    ctx = load_domain_context(document_id)
    _current.set(ctx)
    set_vietnamese_output(ctx.source_language)
    return ctx


def current_domain_clause(text: str = "") -> str:
    return _current.get().clause(text)


def current_glossary() -> Dict[str, str]:
    """The current document's ``{source term: Vietnamese}`` termbase view."""
    return termbase_glossary(_current.get().termbase)


def current_digest_length() -> str:
    """The current document's digest length: short, concise or detailed."""
    return _current.get().digest_length
