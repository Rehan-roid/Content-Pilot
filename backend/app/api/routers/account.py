from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_account_service, get_current_user
from app.api.schemas import AccountSchema, PreferencesSchema
from app.db.models import User
from app.services.account_service import AccountService

router = APIRouter(prefix="/me", tags=["account"])


@router.get("", response_model=AccountSchema)
def read_account(
    user: Annotated[User, Depends(get_current_user)],
    accounts: Annotated[AccountService, Depends(get_account_service)],
) -> AccountSchema:
    """Return the creator's profile, connected channel, preferences, and monthly usage."""
    return AccountSchema.model_validate(accounts.get_account(user))


@router.put("/preferences", response_model=PreferencesSchema)
def update_preferences(
    payload: PreferencesSchema,
    user: Annotated[User, Depends(get_current_user)],
    accounts: Annotated[AccountService, Depends(get_account_service)],
) -> PreferencesSchema:
    """Save niche, language, goal, and daily brief delivery preferences."""
    updated = accounts.update_preferences(
        user,
        niche=payload.niche,
        language=payload.language,
        goal=payload.goal,
        brief_time=payload.brief_time,
        email_brief=payload.email_brief,
    )
    return PreferencesSchema.model_validate(updated)
