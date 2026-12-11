"""
Authentication & user management endpoints.

POST  /api/v2/auth/register
POST  /api/v2/auth/login
POST  /api/v2/auth/refresh          — new token with the current DB role/group
GET   /api/v2/auth/me
PATCH /api/v2/auth/me
PUT   /api/v2/auth/me/password
POST  /api/v2/auth/approve/{user_id}
GET   /api/v2/auth/users?q=...          — list / search by username (partial)
PUT   /api/v2/auth/users/{user_id}/role — set MEMBER / REVIEWER / ADMIN (ADMIN)
DELETE /api/v2/auth/users/{user_id}    — delete user (ADMIN)
"""

import time
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from api.dependencies import (
    get_current_user,
    get_db,
    get_optional_admin,
    oauth2_scheme,
    require_role,
)
from api.schemas import (
    AdminCreateUserRequest,
    AdminUpdateUserRequest,
    ChangePasswordRequest,
    LoginRequest,
    RegisterRequest,
    SetRoleRequest,
    TokenResponse,
    UpdateProfileRequest,
    UserResponse,
)
from data.db_models import User
from services.auth_service import AuthService
from serving.security import login_limiter

router = APIRouter(prefix="/api/v2/auth", tags=["auth"])

_auth = AuthService()


def _to_user_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        full_name=user.full_name,
        email=user.email,
        group=user.group,
        role=user.role,
        status=user.status,
        created_at=user.created_at.isoformat() if user.created_at else None,
    )


# ── Register ────────────────────────────────────────────────────────


@router.post("/register", response_model=UserResponse, status_code=201)
def register(
    body: RegisterRequest,
    db: Session = Depends(get_db),
    admin: Optional[User] = Depends(get_optional_admin),
):
    """Register a new user.

    Anonymous: MEMBER only, PENDING_APPROVAL until an admin activates it.
    Called by a signed-in ADMIN (the user manager's "create" form): the account
    is ACTIVE at once with the requested group/role (REVIEWER needs LIBRARY).
    """
    try:
        if admin is not None:
            user = _auth.admin_create_user(
                db,
                username=body.username,
                password=body.password,
                full_name=body.full_name,
                email=body.email,
                group=body.group,
                role=body.role,
            )
            return _to_user_response(user)
        if body.role != "MEMBER":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only an admin can create REVIEWER or ADMIN accounts",
            )
        user = _auth.register_user(
            db,
            username=body.username,
            password=body.password,
            full_name=body.full_name,
            email=body.email,
            group=body.group,
            role=body.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return _to_user_response(user)


# ── Login ───────────────────────────────────────────────────────────


@router.post("/login", response_model=TokenResponse)
def login(request: Request, body: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate and receive a JWT access token."""
    client = request.client.host if request.client else "unknown"
    wait = login_limiter.retry_after(client, body.username)
    if wait:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed attempts. Try again later.",
            headers={"Retry-After": str(wait)},
        )
    user = _auth.authenticate(db, body.username, body.password)
    if user is None:
        login_limiter.record_failure(client, body.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    login_limiter.record_success(client, body.username)
    if user.status != "ACTIVE":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account is {user.status}",
        )
    token = _auth.create_access_token({"sub": user.id, "role": user.role, "group": user.group})
    return TokenResponse(access_token=token)


# ── Refresh ─────────────────────────────────────────────────────────


@router.post("/refresh", response_model=TokenResponse)
def refresh(
    user: User = Depends(get_current_user),
    current: Optional[str] = Depends(oauth2_scheme),
):
    """Issue a new token carrying the role and group currently in the DB.

    Needs a valid token of an ACTIVE user. Call it when a response carries
    ``X-Auth-Stale: 1`` (an admin changed the role/group), instead of logging in again.
    The new token keeps the old one's expiry: refresh updates claims, it does not
    extend the session.
    """
    expires_delta = None
    claims = _auth.decode_token(current) if current else None
    if claims and claims.get("exp"):
        expires_delta = timedelta(seconds=max(0, int(claims["exp"]) - int(time.time())))
    token = _auth.create_access_token(
        {"sub": user.id, "role": user.role, "group": user.group}, expires_delta=expires_delta
    )
    return TokenResponse(access_token=token)


# ── Current user profile ────────────────────────────────────────────


@router.get("/me", response_model=UserResponse)
def me(user: User = Depends(get_current_user)):
    """Return the current authenticated user profile."""
    return _to_user_response(user)


# ── Update own profile ──────────────────────────────────────────────


@router.patch("/me", response_model=UserResponse)
def update_profile(
    body: UpdateProfileRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Update the current user's full_name and/or email."""
    try:
        updated = _auth.update_profile(db, user.id, body.full_name, body.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _to_user_response(updated)


# ── Change own password ─────────────────────────────────────────────


@router.put("/me/password", status_code=204)
def change_password(
    body: ChangePasswordRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Change the current user's password. Requires the current password."""
    try:
        _auth.change_password(db, user.id, body.current_password, body.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(status_code=204)


# ── Approve user (ADMIN) ────────────────────────────────────────────


@router.post("/approve/{user_id}", response_model=UserResponse)
def approve_user(
    user_id: str,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_role("ADMIN")),
):
    """Approve a pending user (ADMIN only)."""
    try:
        user = _auth.approve_user(db, user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return _to_user_response(user)


# ── List / search users (ADMIN) ───────────────────────────────────────


@router.get("/users", response_model=list[UserResponse])
def list_users(
    q: Optional[str] = Query(
        None,
        min_length=1,
        description="Filter by username (case-insensitive partial match)",
    ),
    db: Session = Depends(get_db),
    _admin: User = Depends(require_role("ADMIN")),
):
    """List all users, or search by username when ``q`` is provided (ADMIN only)."""
    users = _auth.list_users(db, username=q)
    return [_to_user_response(u) for u in users]


# ── Set role (ADMIN) ────────────────────────────────────────────────


@router.put("/users/{user_id}/role", response_model=UserResponse)
def set_user_role(
    user_id: str,
    body: SetRoleRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("ADMIN")),
):
    """Grant or revoke a role (ADMIN only). REVIEWER is for LIBRARY accounts only.

    The user's token keeps the old role claim until they log in again; the API
    itself reads the role from the database on every request.
    """
    try:
        user = _auth.set_role(db, user_id, body.role, requesting_user_id=admin.id)
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    return _to_user_response(user)


# ── Create a user (ADMIN) ───────────────────────────────────────────


@router.post("/users", response_model=UserResponse, status_code=201)
def admin_create_user(
    body: AdminCreateUserRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_role("ADMIN")),
):
    """Create an ACTIVE account with its group and role (ADMIN only).

    Self-registration only makes pending MEMBER accounts; this is how an admin
    adds a reviewer (LIBRARY/REVIEWER) or another admin directly.
    """
    try:
        user = _auth.admin_create_user(
            db,
            username=body.username,
            password=body.password,
            full_name=body.full_name,
            email=body.email,
            group=body.group,
            role=body.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _to_user_response(user)


# ── Edit another user (ADMIN) ───────────────────────────────────────


@router.patch("/users/{user_id}", response_model=UserResponse)
def admin_update_user(
    user_id: str,
    body: AdminUpdateUserRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("ADMIN")),
):
    """Edit a user's full name, email, group or role (ADMIN only).

    Group and role are checked as the resulting pair: TEACHER/MEMBER →
    LIBRARY/REVIEWER is one call. An admin cannot change their own role.
    """
    try:
        user = _auth.admin_update_user(
            db,
            user_id,
            full_name=body.full_name,
            email=body.email,
            group=body.group,
            role=body.role,
            requesting_user_id=admin.id,
        )
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    return _to_user_response(user)


# ── Delete user (ADMIN) ─────────────────────────────────────────────


@router.delete("/users/{user_id}", status_code=204)
async def delete_user(
    user_id: str,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("ADMIN")),
):
    """Permanently delete a user and their documents (ADMIN only)."""
    from data.db_models import Document
    from services.pipeline.temporal_client import terminate_document_workflows

    doc_ids = [
        row[0] for row in db.query(Document.id).filter(Document.user_id == user_id).all()
    ]
    # Refusals (self, last admin, unknown id) come first, so a refused request
    # leaves the admin's own running workflows alone.
    try:
        _auth.delete_user(db, user_id, requesting_user_id=admin.id)
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    for doc_id in doc_ids:
        await terminate_document_workflows(doc_id)
    return Response(status_code=204)
