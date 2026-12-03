from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_brief_service, get_current_user
from app.api.schemas import ContentKitSchema, IdeaSchema, TodayBriefSchema
from app.db.models import User
from app.services.brief_service import BriefService

router = APIRouter(tags=["briefs"])


@router.get("/today", response_model=TodayBriefSchema)
async def read_today_brief(
    user: Annotated[User, Depends(get_current_user)],
    briefs: Annotated[BriefService, Depends(get_brief_service)],
    channel_id: str | None = Query(default=None),
) -> TodayBriefSchema:
    """Return the creator's daily niche brief, channel snapshot, ranked ideas, and news."""
    data = await briefs.get_today_brief(user, channel_id=channel_id)
    return TodayBriefSchema.model_validate(data)


@router.get("/ideas/{idea_id}", response_model=IdeaSchema)
def read_idea(
    idea_id: str,
    user: Annotated[User, Depends(get_current_user)],
    briefs: Annotated[BriefService, Depends(get_brief_service)],
) -> IdeaSchema:
    """Return a single scored video idea with its supporting evidence."""
    return IdeaSchema.model_validate(briefs.get_idea(user, idea_id))


@router.post("/ideas/{idea_id}/kit", response_model=ContentKitSchema)
def create_content_kit(
    idea_id: str,
    user: Annotated[User, Depends(get_current_user)],
    briefs: Annotated[BriefService, Depends(get_brief_service)],
) -> ContentKitSchema:
    """Build or retrieve the ready-to-publish content kit for an idea."""
    return ContentKitSchema.model_validate(briefs.get_or_create_content_kit(user, idea_id))
