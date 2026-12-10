"""Pipeline status for digest workflow (UI polling)."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.dependencies import get_authorized_document, get_current_user, get_db
from api.schemas import PipelineStatusResponse
from data.db_models import Document, Task, User
from services.pipeline.constants import STAGE_LABELS
from services.task_manager import TaskManager

router = APIRouter(prefix="/api/v2/documents", tags=["pipeline"])


@router.get("/{document_id}/pipeline-status", response_model=PipelineStatusResponse)
async def get_pipeline_status(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Aggregate digest pipeline status from documents.pipeline_* mirror."""
    # DB work runs in a thread; only the Temporal reconcile stays on the loop.
    await asyncio.to_thread(get_authorized_document, document_id, _user, db)

    # Lazy reconcile: a workflow that died without finalising leaves this
    # mirror RUNNING forever. Correcting it when somebody looks costs one
    # Temporal describe() and only when a row is actually still open.
    from services.pipeline.reconcile import reconcile_document_tasks

    if await reconcile_document_tasks(document_id):
        db.expire_all()
    return await asyncio.to_thread(_pipeline_status, document_id, db)


def _pipeline_status(document_id: str, db: Session) -> dict:
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    parent = (
        db.query(Task)
        .filter(
            Task.document_id == document_id,
            Task.task_type == "DIGEST_PIPELINE",
        )
        .order_by(Task.created_at.desc())
        .first()
    )

    stage = doc.pipeline_stage or ""
    return {
        "document_id": document_id,
        "workflow_id": doc.pipeline_workflow_id,
        "pipeline_id": doc.pipeline_workflow_id,
        "task_id": parent.id if parent else None,
        "state": doc.pipeline_state or "IDLE",
        "stage": stage,
        "stage_label": STAGE_LABELS.get(stage, stage),
        "progress": doc.pipeline_progress or 0,
        "message": doc.pipeline_message or "",
        "quality_report": doc.quality_report,
        "parent_task": (
            TaskManager.serialize_task(parent, include_result=False) if parent else None
        ),
    }
