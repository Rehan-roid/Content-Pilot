from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile, status
from fastapi.responses import FileResponse

from app.api.dependencies import get_app_settings, get_current_user, get_media_service
from app.api.schemas import (
    AnalysisResultSchema,
    ClipsResultSchema,
    JobStartedSchema,
    ThumbnailCheckSchema,
)
from app.core.config import Settings
from app.db.models import User
from app.services.media_service import (
    MediaService,
    run_analysis_job,
    run_repurposing_job,
)

router = APIRouter(tags=["media"])


@router.post(
    "/analysis",
    response_model=JobStartedSchema,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_analysis(
    background_tasks: BackgroundTasks,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    file: Annotated[UploadFile | None, File()] = None,
    script: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
    niche: Annotated[str | None, Form()] = None,
) -> JobStartedSchema:
    """Queue a video or script review job and return its tracking ID."""
    job_id = await media.start_analysis(
        user,
        file=file,
        script=script,
        title=title,
        niche=niche,
    )
    background_tasks.add_task(run_analysis_job, job_id, settings)
    return JobStartedSchema(id=job_id)


@router.get("/analysis/{job_id}", response_model=AnalysisResultSchema)
def get_analysis(
    job_id: str,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
) -> AnalysisResultSchema:
    """Poll the status and scored feedback of a video/script review job."""
    return AnalysisResultSchema.model_validate(media.get_analysis_result(user, job_id))


@router.post("/thumbnails/check", response_model=ThumbnailCheckSchema)
async def check_thumbnail(
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
    image: Annotated[UploadFile | None, File()] = None,
    title: Annotated[str | None, Form()] = None,
) -> ThumbnailCheckSchema:
    """Audit a thumbnail image for mobile legibility, focus, contrast, face, and safe zones."""
    result = await media.check_thumbnail(user, image=image, title=title)
    return ThumbnailCheckSchema.model_validate(result)


@router.post(
    "/repurposing",
    response_model=JobStartedSchema,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_repurposing(
    background_tasks: BackgroundTasks,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    file: Annotated[UploadFile | None, File()] = None,
) -> JobStartedSchema:
    """Queue a long-form video repurposing job to extract short-form clips."""
    job_id = await media.start_repurposing(user, file=file)
    background_tasks.add_task(run_repurposing_job, job_id, settings)
    return JobStartedSchema(id=job_id)


@router.get("/repurposing/{job_id}", response_model=ClipsResultSchema)
def get_repurposing(
    job_id: str,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
) -> ClipsResultSchema:
    """Poll the status and extracted Shorts candidates for a repurposing job."""
    return ClipsResultSchema.model_validate(media.get_repurposing_result(user, job_id))


@router.get("/repurposing/{job_id}/clips/{clip_id}/preview")
def preview_repurposing_clip(
    job_id: str,
    clip_id: str,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
) -> FileResponse:
    """Stream a rendered clip only to its owning authenticated creator."""
    path = media.get_repurposing_clip_path(user, job_id, clip_id)
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"{clip_id}.mp4",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/repurposing/{job_id}/clips/{clip_id}/download")
def download_repurposing_clip(
    job_id: str,
    clip_id: str,
    user: Annotated[User, Depends(get_current_user)],
    media: Annotated[MediaService, Depends(get_media_service)],
) -> FileResponse:
    """Download a rendered clip after checking job ownership."""
    path = media.get_repurposing_clip_path(user, job_id, clip_id)
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"{clip_id}.mp4",
        content_disposition_type="attachment",
        headers={"Cache-Control": "private, no-store"},
    )
