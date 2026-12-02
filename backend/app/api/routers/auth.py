from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import RedirectResponse

from app.api.dependencies import get_auth_service, get_optional_token
from app.api.schemas import (
    GoogleExchangeRequest,
    LoginRequest,
    RegisterRequest,
    SessionSchema,
    UserSchema,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


def _session_response(token: str, user: object) -> SessionSchema:
    return SessionSchema(
        token=token,
        user=UserSchema.model_validate(user, from_attributes=True),
    )


@router.post("/login", response_model=SessionSchema)
def login(
    payload: LoginRequest,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> SessionSchema:
    """Authenticate with email and password and issue a Bearer session token."""
    token, user = auth.login(email=str(payload.email), password=payload.password)
    return _session_response(token, user)


@router.post("/register", response_model=SessionSchema, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> SessionSchema:
    """Create a new creator account with email and password."""
    token, user = auth.register(
        name=payload.name,
        email=str(payload.email),
        password=payload.password,
    )
    return _session_response(token, user)


@router.get("/google/start")
def google_start(
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> RedirectResponse:
    """Redirect browser to Google OAuth consent screen (or dev callback)."""
    target = auth.start_google_oauth()
    return RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)


@router.get("/google/callback")
async def google_callback(
    auth: Annotated[AuthService, Depends(get_auth_service)],
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
) -> RedirectResponse:
    """Handle Google OAuth redirect and forward a one-time code to the frontend."""
    target = await auth.complete_google_callback(code=code, state=state)
    return RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)


@router.post("/google/exchange", response_model=SessionSchema)
def google_exchange(
    payload: GoogleExchangeRequest,
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> SessionSchema:
    """Exchange a short-lived one-time code for a CreatorPilot session."""
    token, user = auth.exchange_google_code(payload.code)
    return _session_response(token, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    token: Annotated[str | None, Depends(get_optional_token)],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> Response:
    """Revoke the active session token."""
    auth.logout(token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
