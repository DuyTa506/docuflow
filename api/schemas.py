"""
Pydantic schemas for API request/response validation.

Covers: auth, documents, tasks, translations, summaries, keywords,
research directions, main content, search.

This is the single source of truth for ALL Pydantic I/O schemas.
Duplicate definitions in serving/workflow_api.py have been removed.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ── Existing schemas (preserved) ────────────────────────────────────


class TreeIndexRequest(BaseModel):
    """Request body for building tree index."""

    if_thinning: bool = True
    min_token_threshold: int = 5000
    if_add_node_summary: str = "yes"
    summary_token_threshold: int = 200
    model: str = "gpt-4o-2024-11-20"
    if_add_doc_description: str = "no"
    if_add_node_text: str = "no"
    if_add_node_id: str = "yes"
    llm_provider: str = "openai"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: int = 300
    use_spatial_metadata: bool = True
    discover_implicit_sections: bool = True
    spatial_weights: Optional[Dict[str, float]] = None


class DocumentResponse(BaseModel):
    """Response for document metadata."""

    id: str
    filename: str
    file_type: str
    total_pages: int
    created_at: str
    markdown: Optional[str] = None


class LayoutElementResponse(BaseModel):
    """Response for layout element."""

    id: str
    label: str
    text_content: Optional[str]
    bbox: dict
    bbox_normalized: Optional[dict]
    page_number: int
    page_id: str


# ── Auth schemas ────────────────────────────────────────────────────


class RegisterRequest(BaseModel):
    """
    Self-registration request.

    group: TEACHER (academic staff) or LIBRARY (library staff)
    role:  MEMBER (standard) — ADMIN accounts are created out-of-band only.
    All self-registered accounts start as PENDING_APPROVAL until an admin activates them.
    """

    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8, max_length=72)
    full_name: Optional[str] = None
    email: Optional[str] = None
    group: Literal["TEACHER", "LIBRARY"] = Field(
        default="TEACHER",
        description="User group: TEACHER (academic) or LIBRARY (library staff).",
    )
    role: Literal["MEMBER", "REVIEWER", "ADMIN"] = Field(
        default="MEMBER",
        description=(
            "Permission level. Self-registration is MEMBER only; an ADMIN caller "
            "may create any valid group/role pair (account is ACTIVE at once)."
        ),
    )


class SetRoleRequest(BaseModel):
    """ADMIN sets a user's role. REVIEWER = "Hiệu đính, phê duyệt" (LIBRARY group only)."""

    role: Literal["MEMBER", "REVIEWER", "ADMIN"]


class AdminUpdateUserRequest(BaseModel):
    """ADMIN edits another user's profile. Omitted fields stay as they are.

    group and role are validated as the resulting pair (REVIEWER needs LIBRARY).
    """

    full_name: Optional[str] = None
    email: Optional[str] = None
    group: Optional[Literal["TEACHER", "LIBRARY"]] = None
    role: Optional[Literal["MEMBER", "REVIEWER", "ADMIN"]] = None


class AdminCreateUserRequest(BaseModel):
    """ADMIN creates an ACTIVE account directly (no approval step)."""

    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8, max_length=72)
    full_name: Optional[str] = None
    email: Optional[str] = None
    group: Literal["TEACHER", "LIBRARY"] = "TEACHER"
    role: Literal["MEMBER", "REVIEWER", "ADMIN"] = "MEMBER"


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    id: str
    username: str
    full_name: Optional[str]
    email: Optional[str] = None
    group: str
    role: str
    status: str
    created_at: Optional[str] = None


class UpdateProfileRequest(BaseModel):
    full_name: Optional[str] = None
    email: Optional[str] = None


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8, max_length=72)


# ── Task schemas ────────────────────────────────────────────────────


class TaskStageProgress(BaseModel):
    phase: str = "active"
    unit_kind: Optional[str] = None
    units_done: Optional[int] = None
    units_total: Optional[int] = None
    attempt: int = 1
    progress: int = 0


class TaskProgressMeta(BaseModel):
    version: Literal[1] = 1
    pipeline: Literal["extract", "translate", "digest"]
    phase: str
    mode: Optional[str] = None
    stage: Optional[str] = None
    unit_kind: Optional[str] = None
    units_done: Optional[int] = None
    units_total: Optional[int] = None
    attempt: int = 1
    target_language: Optional[str] = None
    feature_bucket: Optional[str] = None
    checkpoint_units: Optional[int] = None
    stages: Optional[Dict[str, TaskStageProgress]] = None


class TaskEta(BaseModel):
    state: Literal[
        "unknown",
        "active",
        "waiting_upstream",
        "exporting",
        "stalled",
        "terminal",
    ]
    low_seconds: Optional[int] = None
    high_seconds: Optional[int] = None
    confidence: float = 0.0
    estimated_finish_at: Optional[str] = None
    calculated_at: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    document_id: Optional[str] = None
    task_type: str
    status: str
    progress: int = 0
    message: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    progress_meta: Optional[TaskProgressMeta] = None
    eta: Optional[TaskEta] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class TaskSubmittedResponse(BaseModel):
    """Returned when a background task is created.

    `resource_id` is the id of the job/result row created up-front (e.g. translation_id,
    summary_id, main_content_id, keyword_extraction_id, research_extraction_id).
    Clients can immediately GET that resource and see status=PENDING/IN_PROGRESS/COMPLETED.
    """

    task_id: str
    status: str = "PENDING"
    message: str = "Task submitted"
    resource_id: Optional[str] = None


# ── Document V2 schemas ─────────────────────────────────────────────


class DocumentUploadResponse(BaseModel):
    document_id: str
    title: str
    format: Optional[str] = None
    total_pages: int
    processing_status: str
    # Set when extraction was auto-triggered on upload (auto_extract_on_upload);
    # None if auto-trigger is off or the submit failed (upload still succeeds).
    extract_task_id: Optional[str] = None


ReviewStatus = Literal["PENDING", "APPROVED"]
SyncStatus = Literal["NOT_SYNCED", "SYNCED"]


class PageQualitySummary(BaseModel):
    """Per-document roll-up of ``pages.ocr_quality``."""

    counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Pages per flag: ok | blank | empty_text | recovered | degenerate | "
        "text_layer | unknown (not flagged)",
    )
    reocr_pages: List[int] = Field(
        default_factory=list,
        description="Pages worth re-OCRing: ink but no text (empty_text) or degenerate",
    )


class DocumentDetailResponse(BaseModel):
    id: str
    title: str
    display_title: Optional[str] = Field(
        default=None,
        description="Book title from the digest («Gốc (Việt)»); null when none was found",
    )
    original_filename: Optional[str] = None
    source_language: Optional[str] = None
    format: Optional[str] = None
    file_type: Optional[str] = None
    total_pages: int
    processing_status: str
    user_id: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    review_status: str = "PENDING"
    sync_status: str = "NOT_SYNCED"
    library_record_id: Optional[str] = None
    digest_length: str = Field(default="concise", description="short | concise | detailed")
    ocr_quality: Optional[PageQualitySummary] = None


class DocumentTextResponse(BaseModel):
    document_id: str
    ocr_content: Optional[str] = None
    normalized_content: Optional[str] = None
    truncated: bool = False
    total_pages: Optional[int] = None
    page_from: Optional[int] = None
    page_to: Optional[int] = None


class PageResponse(BaseModel):
    id: str
    page_number: int
    markdown_content: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None


# ── Translation schemas ─────────────────────────────────────────────


class TranslationRequest(BaseModel):
    target_language: str = "vi"
    domain: Literal["general", "military", "education", "science"] = "general"


class TranslationResponse(BaseModel):
    id: str
    document_id: str
    target_language: str
    translated_content: Optional[str] = None
    translation_mode: Optional[str] = None
    status: str
    truncated: bool = False
    total_pages: Optional[int] = None
    page_from: Optional[int] = None
    page_to: Optional[int] = None
    # Units kept in the source language because the model's output was unusable
    # (wrong language / degenerate). None: none recorded.
    degraded_units: Optional[int] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


# ── Summary schemas ──────────────────────────────────────────────────


class SummaryRequest(BaseModel):
    summary_type: str = "short"  # short | detailed | hierarchical


class SummaryResponse(BaseModel):
    id: str
    document_id: str
    summary_type: str
    content: Optional[str] = None
    status: str = "COMPLETED"
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


# ── Main Content schemas ─────────────────────────────────────────────


class MainContentResponse(BaseModel):
    id: str
    document_id: str
    details: Optional[Dict] = None
    status: str = "COMPLETED"
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class MainContentListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/main-content."""

    id: str
    document_id: str
    status: str
    has_details: bool = False
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


# ── Keyword schemas ──────────────────────────────────────────────────


class KeywordWithWeight(BaseModel):
    keyword: str
    weight: float


class KeywordsRequest(BaseModel):
    max_keywords: int = 20


class KeywordExtractionListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/keywords/extractions."""

    id: str
    document_id: str
    status: str
    max_keywords: int
    total_keywords: Optional[int] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class KeywordsResponse(BaseModel):
    document_id: str
    keywords: List[KeywordWithWeight]
    latest_extraction: Optional[KeywordExtractionListItem] = None


# ── Research Direction schemas ───────────────────────────────────────


class ResearchDirectionItem(BaseModel):
    direction_name: str
    confidence: float
    reasoning: Optional[str] = None
    is_predefined: bool = True


class ResearchExtractionListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/research-directions/extractions."""

    id: str
    document_id: str
    status: str
    total_directions: Optional[int] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ResearchDirectionsResponse(BaseModel):
    document_id: str
    directions: List[ResearchDirectionItem]
    latest_extraction: Optional[ResearchExtractionListItem] = None


class CatalogDirectionRequest(BaseModel):
    direction_name: str


class CatalogDirectionResponse(BaseModel):
    id: str
    direction_name: str
    is_predefined: bool
    created_at: Optional[str] = None


# ── List-endpoint schemas (Phase 4 additions) ────────────────────────


class DocumentListResponse(BaseModel):
    """Paginated response for GET /api/v2/documents."""

    items: List["DocumentListItem"]
    total: int
    page: int
    limit: int
    total_pages: int


class DocumentListItem(BaseModel):
    """Single row returned by GET /api/v2/documents."""

    id: str
    title: str
    display_title: Optional[str] = Field(
        default=None,
        description="Book title from the digest («Gốc (Việt)»); null when none was found",
    )
    original_filename: Optional[str] = None
    format: Optional[str] = None
    total_pages: int
    processing_status: str
    source_language: Optional[str] = None
    created_at: Optional[str] = None
    review_status: str = "PENDING"
    sync_status: str = "NOT_SYNCED"
    library_record_id: Optional[str] = None
    digest_length: str = Field(default="concise", description="short | concise | detailed")
    task_summary: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "Latest status of each pipeline task for this document. "
            "Keys: EXTRACT, BUILD_TREE, TRANSLATE, SUMMARIZE, KEYWORDS, RESEARCH_DIRECTIONS, MAIN_CONTENT. "
            "Values: PENDING | RUNNING | COMPLETED | FAILED. Absent key = never started."
        ),
    )
    snippet: Optional[str] = Field(
        default=None,
        description="Search hit excerpt (GET /api/v2/search only).",
    )
    match_field: Optional[str] = Field(
        default=None,
        description="Field that matched the query: title, content, keywords, translations.",
    )


class SearchResponse(DocumentListResponse):
    """Same envelope as GET /api/v2/documents, plus the query string."""

    query: str


class PageListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/pages."""

    id: str
    page_number: int
    markdown_content: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    ocr_quality: Optional[str] = None


class ElementListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/elements."""

    id: str
    label: str
    text_content: Optional[str] = None
    bbox: dict
    bbox_normalized: Optional[dict] = None
    page_number: Optional[int] = None
    page_id: str
    sequence_order: Optional[int] = None
    has_crop_image: bool = False


class SummaryListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/summaries."""

    id: str
    document_id: str
    summary_type: str
    content: Optional[str] = None
    status: str = "COMPLETED"
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DigestResponse(BaseModel):
    """Response for POST /api/v2/documents/{id}/digest."""

    document_id: str
    title: Optional[str] = None
    abstract: Optional[str] = None
    main_content: Optional[dict] = None
    keywords: Optional[list] = None
    research_directions: Optional[list] = None
    missing: Optional[list] = None


class TranslationListItem(BaseModel):
    """Single row returned by GET /api/v2/documents/{id}/translations."""

    id: str
    document_id: str
    target_language: str
    translation_mode: Optional[str] = None
    status: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ResearchListItem(BaseModel):
    """Single item in research-directions response."""

    direction_name: str
    confidence: float
    reasoning: Optional[str] = None
    is_predefined: bool = True


class ResearchDirectionsResponse(BaseModel):
    """Response for GET /api/v2/documents/{id}/research-directions."""

    document_id: str
    directions: List[ResearchListItem]
    latest_extraction: Optional[ResearchExtractionListItem] = (
        None  # noqa: F811 (re-defined for clarity)
    )


class CatalogListItem(BaseModel):
    """Single row returned by GET /api/v2/research-directions/catalog."""

    id: str
    direction_name: str
    is_predefined: bool
    created_at: Optional[str] = None


class TaskListItem(BaseModel):
    """Single row returned by GET /api/v2/tasks."""

    task_id: str
    document_id: Optional[str] = None
    task_type: str
    status: str
    progress: int = 0
    message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    progress_meta: Optional[TaskProgressMeta] = None
    eta: Optional[TaskEta] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class PipelineStatusResponse(BaseModel):
    document_id: str
    workflow_id: Optional[str] = None
    pipeline_id: Optional[str] = None
    task_id: Optional[str] = None
    state: str
    stage: str = ""
    stage_label: str = ""
    progress: int = 0
    message: str = ""
    quality_report: Optional[Dict[str, Any]] = None
    parent_task: Optional[TaskListItem] = None


class CtdtCatalogResponse(BaseModel):
    """State of the CTĐT catalog used by digest §3.

    `source` is "uploaded" | "bundled" | "none" — the last one means §3 will be
    empty because no programme list was loaded, not because none matched.
    """

    source: str
    upload_path: str
    has_entries: bool
    counts: Dict[str, int]
    catalog: Dict[str, Any]
