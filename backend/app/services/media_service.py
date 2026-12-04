from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError, BadRequestError, NotFoundError, PayloadTooLargeError
from app.core.security import generate_id
from app.db.models import ProcessingJob, ThumbnailAudit, User, UserPreferences
from app.db.session import DatabaseRuntime, get_runtime
from app.services.account_service import AccountService
from app.services.adapters import resolve_feature_extractor, resolve_scoring_intelligence

logger = logging.getLogger(__name__)

_ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
_CHUNK_SIZE = 1024 * 1024


async def _stream_upload_to_disk(
    upload: UploadFile,
    dest_path: Path,
    *,
    max_bytes: int,
    max_mb: int,
) -> int:
    total = 0
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        f"Videos up to {max_mb} MB for now.",
                        code="file_too_large",
                    )
                out.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    if total == 0:
        dest_path.unlink(missing_ok=True)
        raise BadRequestError(
            "Choose a non-empty video file first.",
            title="Empty file",
            code="empty_file",
        )
    return total


def _safe_video_extension(filename: str | None) -> str:
    if not filename:
        return ".mp4"
    ext = Path(filename).suffix.lower()
    return ext if ext in _ALLOWED_VIDEO_EXTS else ".mp4"


# The timeline is drawn as a bar per segment; a short clip that M2 merges into
# two windows is still worth showing at the display granularity below. Only the
# boundaries are subdivided — risk, reason and fix always come from M2.
_TIMELINE_MIN_SEGMENTS = 4


def _ensure_timeline(segments: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
    """Shape M2's drop-off segments to a readable timeline without inventing risk."""
    rows = [dict(s) for s in segments if isinstance(s, dict)]
    if not rows or duration_s <= 0:
        return rows
    while len(rows) < _TIMELINE_MIN_SEGMENTS:
        idx = max(
            range(len(rows)),
            key=lambda i: float(rows[i].get("end_s", 0)) - float(rows[i].get("start_s", 0)),
        )
        row = rows[idx]
        start = float(row.get("start_s", 0))
        end = float(row.get("end_s", 0))
        if end - start < 0.5:
            break
        mid = round((start + end) / 2, 1)
        left = dict(row)
        left["end_s"] = mid
        right = dict(row)
        right["start_s"] = mid
        rows[idx : idx + 1] = [left, right]
    return sorted(rows, key=lambda r: float(r.get("start_s", 0)))


def reconcile_stale_jobs(
    runtime: DatabaseRuntime,
    *,
    stale_after_minutes: int = 60,
) -> int:
    """Fail jobs an earlier process left queued or processing.

    A job runs as an in-process background task, so a restart, a crash or a
    killed container leaves its row behind with no worker to finish it. The UI
    would poll that row forever; marking it failed tells the creator to retry
    and explains why. Returns the number of rows marked failed.
    """
    cutoff = datetime.now(UTC) - timedelta(minutes=stale_after_minutes)
    with runtime.session_factory() as db:
        stale = db.scalars(
            select(ProcessingJob).where(
                ProcessingJob.status.in_(("queued", "processing")),
                ProcessingJob.updated_at < cutoff,
            )
        ).all()
        if not stale:
            return 0
        for job in stale:
            if job.input_path:
                Path(job.input_path).unlink(missing_ok=True)
            job.input_path = None
            job.status = "failed"
            job.progress = 1.0
            job.error = "We lost track of this job while the server restarted. Try again."
            job.completed_at = datetime.now(UTC)
        db.commit()
        logger.warning("Marked %d stale job(s) as failed", len(stale))
        return len(stale)


class MediaService:
    """Orchestrates video/script reviews, thumbnail audits, and clip repurposing jobs."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        accounts: AccountService,
    ) -> None:
        self._db = db
        self._settings = settings
        self._accounts = accounts
        self._features = resolve_feature_extractor(settings)
        self._scoring = resolve_scoring_intelligence()

    async def start_analysis(
        self,
        user: User,
        *,
        file: UploadFile | None,
        script: str | None,
        title: str | None,
        niche: str | None,
    ) -> str:
        clean_script = (script or "").strip()
        has_file = file is not None and bool(file.filename)
        if not has_file and not clean_script:
            raise BadRequestError(
                "Add a video or paste a script first.",
                title="Missing video or script",
                code="missing_input",
            )

        prefs = self._accounts.get_or_create_preferences(user)
        resolved_niche = (niche or "").strip() or prefs.niche
        job_id = generate_id("anl")
        saved_path: str | None = None

        if has_file and file is not None:
            ext = _safe_video_extension(file.filename)
            dest = self._settings.uploads_dir / f"{job_id}{ext}"
            max_bytes = self._settings.max_upload_mb * 1024 * 1024
            await _stream_upload_to_disk(
                file,
                dest,
                max_bytes=max_bytes,
                max_mb=self._settings.max_upload_mb,
            )
            saved_path = str(dest)

        self._accounts.consume_usage(user, "reviews")
        job = ProcessingJob(
            id=job_id,
            user_id=user.id,
            kind="analysis",
            status="queued",
            progress=0.05,
            input_title=(title or "").strip() or None,
            input_niche=resolved_niche,
            input_path=saved_path,
            input_text=clean_script if clean_script else None,
        )
        self._db.add(job)
        self._db.commit()
        return job_id

    def get_analysis_result(self, user: User, job_id: str) -> dict[str, Any]:
        job = self._db.scalar(
            select(ProcessingJob).where(
                ProcessingJob.id == job_id,
                ProcessingJob.user_id == user.id,
                ProcessingJob.kind == "analysis",
            )
        )
        if job is None:
            raise NotFoundError(
                "We couldn't find that video review job.",
                title="Review not found",
                code="analysis_not_found",
            )

        if job.status == "done" and isinstance(job.result_json, dict):
            return {
                "id": job.id,
                "status": "done",
                "progress": 1.0,
                "overall_score": job.result_json.get("overall_score"),
                "duration_s": job.result_json.get("duration_s", 0),
                "breakdown": job.result_json.get("breakdown", []),
                "strengths": job.result_json.get("strengths", []),
                "fixes": job.result_json.get("fixes", []),
                "dropoff": job.result_json.get("dropoff", []),
                "error": None,
            }

        return {
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "overall_score": None,
            "duration_s": 0,
            "breakdown": [],
            "strengths": [],
            "fixes": [],
            "dropoff": [],
            "error": job.error,
        }

    async def check_thumbnail(
        self,
        user: User,
        *,
        image: UploadFile | None,
        title: str | None,
    ) -> dict[str, Any]:
        if image is None:
            raise BadRequestError(
                "Choose a thumbnail image first.",
                title="Missing image",
                code="missing_image",
            )

        max_bytes = self._settings.max_thumbnail_mb * 1024 * 1024
        raw = await image.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise PayloadTooLargeError(
                f"Thumbnail images must be under {self._settings.max_thumbnail_mb} MB.",
                code="image_too_large",
            )
        if not raw:
            raise BadRequestError(
                "Choose a thumbnail image first.",
                title="Empty image",
                code="empty_image",
            )

        features = await run_in_threadpool(
            self._features.extract_thumbnail_features,
            raw,
            title=(title or "").strip() or None,
        )
        assessment = self._scoring.evaluate_thumbnail(features)

        self._accounts.consume_usage(user, "thumbnails")
        audit = ThumbnailAudit(
            id=generate_id("thm"),
            user_id=user.id,
            title=(title or "").strip() or None,
            overall_score=assessment.overall,
            checks_json=assessment.checks,
        )
        self._db.add(audit)
        self._db.commit()

        return {
            "overall": assessment.overall,
            "checks": assessment.checks,
        }

    async def start_repurposing(
        self,
        user: User,
        *,
        file: UploadFile | None,
    ) -> str:
        if file is None or not file.filename:
            raise BadRequestError(
                "Choose a video file first.",
                title="Missing video file",
                code="missing_video",
            )

        job_id = generate_id("clip")
        ext = _safe_video_extension(file.filename)
        dest = self._settings.uploads_dir / f"{job_id}{ext}"
        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        await _stream_upload_to_disk(
            file,
            dest,
            max_bytes=max_bytes,
            max_mb=self._settings.max_upload_mb,
        )

        self._accounts.consume_usage(user, "clips")
        job = ProcessingJob(
            id=job_id,
            user_id=user.id,
            kind="repurposing",
            status="queued",
            progress=0.05,
            input_path=str(dest),
        )
        self._db.add(job)
        self._db.commit()
        return job_id

    def get_repurposing_result(self, user: User, job_id: str) -> dict[str, Any]:
        job = self._db.scalar(
            select(ProcessingJob).where(
                ProcessingJob.id == job_id,
                ProcessingJob.user_id == user.id,
                ProcessingJob.kind == "repurposing",
            )
        )
        if job is None:
            raise NotFoundError(
                "We couldn't find that clip job.",
                title="Clip job not found",
                code="repurposing_not_found",
            )

        if job.status == "done" and isinstance(job.result_json, dict):
            return {
                "id": job.id,
                "status": "done",
                "progress": 1.0,
                "clips": job.result_json.get("clips", []),
                "error": None,
            }

        return {
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "clips": [],
            "error": job.error,
        }


def run_analysis_job(job_id: str, settings: Settings) -> None:
    """Background worker that runs video or script analysis and persists results."""
    runtime = get_runtime(settings)
    features_port = resolve_feature_extractor(settings)
    scoring_port = resolve_scoring_intelligence()

    with runtime.session_factory() as db:
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        if job is None:
            return
        file_path = Path(job.input_path) if job.input_path else None
        try:
            job.status = "processing"
            job.progress = 0.25
            db.commit()

            niche = job.input_niche or "Creator education"
            feature_bundle: dict[str, Any] | None = None
            if job.input_path:
                bundle_fn = getattr(features_port, "extract_video_with_bundle", None)
                if callable(bundle_fn):
                    video_feats, feature_bundle = bundle_fn(
                        job.input_path,
                        title=job.input_title,
                        niche=niche,
                        media_id=job.id,
                    )
                else:
                    video_feats = features_port.extract_video_features(
                        job.input_path,
                        title=job.input_title,
                        niche=niche,
                    )
                job.progress = 0.7
                db.commit()
                assessment = scoring_port.evaluate_video_analysis(video_feats)
            elif job.input_text:
                script_feats = features_port.extract_script_features(
                    job.input_text,
                    title=job.input_title,
                    niche=niche,
                )
                job.progress = 0.7
                db.commit()
                assessment = scoring_port.evaluate_script_analysis(script_feats)
            else:
                raise BadRequestError("No video or script found for this review.")

            result_payload: dict[str, Any] = {
                "overall_score": assessment.overall_score,
                "duration_s": assessment.duration_s,
                "breakdown": assessment.breakdown,
                "strengths": assessment.strengths,
                "fixes": assessment.fixes,
                "dropoff": _ensure_timeline(assessment.dropoff, assessment.duration_s),
            }
            if feature_bundle is not None:
                result_payload["feature_bundle"] = feature_bundle

            job.result_json = result_payload
            job.status = "done"
            job.progress = 1.0
            job.error = None
            job.completed_at = datetime.now(UTC)
            db.commit()
        except AppError as exc:
            job.status = "failed"
            job.progress = 1.0
            job.error = exc.detail
            job.completed_at = datetime.now(UTC)
            db.commit()
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception("Analysis job %s failed", job_id, exc_info=exc)
            job.status = "failed"
            job.progress = 1.0
            job.error = "We couldn't finish analyzing that draft. Try uploading MP4 or MOV."
            job.completed_at = datetime.now(UTC)
            db.commit()
        finally:
            if file_path is not None:
                file_path.unlink(missing_ok=True)
            # The temp upload is gone; keep the row honest about what still exists.
            job.input_path = None
            db.commit()


def run_repurposing_job(job_id: str, settings: Settings) -> None:
    """Background worker that finds short-form clips in an uploaded video."""
    runtime = get_runtime(settings)
    features_port = resolve_feature_extractor(settings)
    scoring_port = resolve_scoring_intelligence()

    with runtime.session_factory() as db:
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        if job is None:
            return
        file_path = Path(job.input_path) if job.input_path else None
        try:
            job.status = "processing"
            job.progress = 0.25
            db.commit()

            if not job.input_path:
                raise BadRequestError("No uploaded video found for clip extraction.")

            # Resolve user's current niche/language for tailored hashtags
            prefs = db.scalar(select(UserPreferences).where(UserPreferences.user_id == job.user_id))
            niche = prefs.niche if prefs else "Creator education"
            language = prefs.language if prefs else "English"

            feature_bundle: dict[str, Any] | None = None
            bundle_fn = getattr(features_port, "extract_video_with_bundle", None)
            if callable(bundle_fn):
                video_feats, feature_bundle = bundle_fn(
                    job.input_path,
                    title=job.input_title,
                    niche=niche,
                    media_id=job.id,
                )
            else:
                video_feats = features_port.extract_video_features(
                    job.input_path,
                    title=job.input_title,
                    niche=niche,
                )
            job.progress = 0.7
            db.commit()

            clips = scoring_port.score_clips(video_feats, niche=niche, language=language)
            result_payload: dict[str, Any] = {
                "clips": [
                    {
                        "id": c.id,
                        "start_s": c.start_s,
                        "end_s": c.end_s,
                        "title": c.title,
                        "hook": c.hook,
                        "hashtags": c.hashtags,
                        "score": c.score,
                    }
                    for c in clips
                ]
            }
            if feature_bundle is not None:
                result_payload["feature_bundle"] = feature_bundle
            job.result_json = result_payload
            job.status = "done"
            job.progress = 1.0
            job.error = None
            job.completed_at = datetime.now(UTC)
            db.commit()
        except AppError as exc:
            job.status = "failed"
            job.progress = 1.0
            job.error = exc.detail
            job.completed_at = datetime.now(UTC)
            db.commit()
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception("Repurposing job %s failed", job_id, exc_info=exc)
            job.status = "failed"
            job.progress = 1.0
            job.error = "We couldn't extract clips from that video. Try uploading MP4 or MOV."
            job.completed_at = datetime.now(UTC)
            db.commit()
        finally:
            if file_path is not None:
                file_path.unlink(missing_ok=True)
            # The temp upload is gone; keep the row honest about what still exists.
            job.input_path = None
            db.commit()
