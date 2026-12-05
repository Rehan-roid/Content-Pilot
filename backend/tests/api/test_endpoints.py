from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from tests.conftest import create_test_video


def _png_bytes() -> bytes:
    img = Image.new("RGB", (640, 360), color=(20, 30, 50))
    draw = ImageDraw.Draw(img)
    draw.rectangle([180, 70, 460, 290], fill=(242, 180, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_cors(client: TestClient) -> None:
    resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_auth_login_logout_and_google_oauth_flow(client: TestClient) -> None:
    # Login creates a user on first sign-in in non-production and returns JWT session
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "amaan@example.com", "password": "password123"},
    )
    assert login_resp.status_code == 200
    session = login_resp.json()
    token = session["token"]
    assert session["user"]["email"] == "amaan@example.com"

    # Wrong password returns RFC 9457 401 with creator-friendly detail
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "amaan@example.com", "password": "wrong-password"},
    )
    assert bad_login.status_code == 401
    assert bad_login.headers["content-type"].startswith("application/problem+json")
    assert "don't match" in bad_login.json()["detail"]

    # Authenticated /me works with Bearer token
    me_resp = client.get("/api/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["user"]["email"] == "amaan@example.com"

    # Logout revokes token
    logout_resp = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert logout_resp.status_code == 204
    revoked_me = client.get("/api/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert revoked_me.status_code == 401

    # Dev Google OAuth start -> one-time code -> exchange once
    start_resp = client.get("/api/v1/auth/google/start", follow_redirects=False)
    assert start_resp.status_code == 302
    location = start_resp.headers["location"]
    assert "/auth/callback?code=" in location
    one_time_code = location.split("code=", 1)[1].split("&", 1)[0]

    exchange_resp = client.post("/api/v1/auth/google/exchange", json={"code": one_time_code})
    assert exchange_resp.status_code == 200
    assert exchange_resp.json()["token"]

    # Code cannot be reused
    replay_resp = client.post("/api/v1/auth/google/exchange", json={"code": one_time_code})
    assert replay_resp.status_code == 401


def test_anonymous_demo_flow_channels_today_ideas_and_kit(client: TestClient) -> None:
    # Preferences work without Authorization header (demo user mode)
    me_initial = client.get("/api/v1/me")
    assert me_initial.status_code == 200
    assert me_initial.json()["channel"] is None

    # Connect channel
    chn_resp = client.post(
        "/api/v1/channels",
        json={"url": "https://youtube.com/@mumbaihistory", "language": "Hinglish"},
    )
    assert chn_resp.status_code == 200
    channel = chn_resp.json()
    assert channel["handle"] == "@mumbaihistory"
    assert channel["language"] == "Hinglish"

    # Update preferences
    pref_resp = client.put(
        "/api/v1/me/preferences",
        json={
            "niche": "Indian history",
            "language": "Hinglish",
            "goal": "grow",
            "brief_time": "07:00",
            "email_brief": True,
        },
    )
    assert pref_resp.status_code == 200
    assert pref_resp.json()["niche"] == "Indian history"

    # Today brief
    today_resp = client.get(f"/api/v1/today?channel_id={channel['id']}")
    assert today_resp.status_code == 200
    brief = today_resp.json()
    assert brief["niche"] == "Indian history"
    assert len(brief["ideas"]) == 3
    assert brief["rpm"]["currency"] == "INR"
    assert len(brief["upcoming"]) >= 1

    idea_id = brief["ideas"][0]["id"]
    idea_resp = client.get(f"/api/v1/ideas/{idea_id}")
    assert idea_resp.status_code == 200
    assert idea_resp.json()["id"] == idea_id

    # Content kit generation + idempotency on usage count
    kit_resp = client.post(f"/api/v1/ideas/{idea_id}/kit")
    assert kit_resp.status_code == 200
    kit = kit_resp.json()
    assert kit["idea_id"] == idea_id
    assert len(kit["titles"]) == 5
    assert {t["angle"] for t in kit["titles"]} == {
        "curiosity",
        "benefit",
        "number",
        "question",
        "contrarian",
    }

    # Repeat call returns cached kit without charging another monthly kit
    client.post(f"/api/v1/ideas/{idea_id}/kit")
    me_after = client.get("/api/v1/me").json()
    kits_usage = next(item for item in me_after["usage"]["items"] if item["key"] == "kits")
    assert kits_usage["used"] == 1


def test_script_analysis_thumbnail_check_and_repurposing(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Script analysis
    start_resp = client.post(
        "/api/v1/analysis",
        data={
            "script": (
                "Why did Mumbai's oldest port vanish from textbooks? "
                "In 1665, traders used a narrow creek that handled thousands of cargo boats. "
                "Today we trace every dock on the map and reveal why it shaped the modern city."
            ),
            "title": "The forgotten port that built Bombay",
        },
    )
    assert start_resp.status_code == 202
    job_id = start_resp.json()["id"]

    result_resp = client.get(f"/api/v1/analysis/{job_id}")
    assert result_resp.status_code == 200
    result = result_resp.json()
    assert result["status"] == "done"
    assert result["progress"] == 1.0
    assert 0 <= result["overall_score"] <= 100
    assert len(result["breakdown"]) == 5
    assert len(result["dropoff"]) >= 3

    # Missing input returns RFC 9457 400
    empty_resp = client.post("/api/v1/analysis", data={"script": "   "})
    assert empty_resp.status_code == 400
    assert empty_resp.headers["content-type"].startswith("application/problem+json")

    # 2. Thumbnail check
    thumb_resp = client.post(
        "/api/v1/thumbnails/check",
        files={"image": ("thumb.png", _png_bytes(), "image/png")},
        data={"title": "Forgotten port"},
    )
    assert thumb_resp.status_code == 200
    thumb_data = thumb_resp.json()
    assert 0 <= thumb_data["overall"] <= 100
    assert len(thumb_data["checks"]) == 6

    bad_thumb = client.post(
        "/api/v1/thumbnails/check",
        files={"image": ("bad.png", b"not-a-real-image", "image/png")},
    )
    assert bad_thumb.status_code == 400
    assert bad_thumb.json()["code"] == "invalid_image"

    # 3. Video repurposing (with ffmpeg-generated MP4 if available, plus invalid-video failure)
    video_file = create_test_video(tmp_path / "clip_source.mp4", duration_s=30)
    if video_file is not None:
        from app.services import media_service

        real_render_clip = media_service.render_clip
        source_paths_seen_during_render: list[Path] = []

        def verify_source_lifecycle(source: Path, destination: Path, **kwargs: object) -> float:
            assert source.is_file()
            duration = real_render_clip(source, destination, **kwargs)  # type: ignore[arg-type]
            assert source.is_file()
            source_paths_seen_during_render.append(source)
            return duration

        monkeypatch.setattr(media_service, "render_clip", verify_source_lifecycle)
        with video_file.open("rb") as fh:
            rep_start = client.post(
                "/api/v1/repurposing",
                files={"file": ("clip_source.mp4", fh, "video/mp4")},
            )
        assert rep_start.status_code == 202
        rep_id = rep_start.json()["id"]
        rep_done = client.get(f"/api/v1/repurposing/{rep_id}")
        assert rep_done.status_code == 200
        assert rep_done.json()["status"] == "done", rep_done.json().get("error")
        assert len(rep_done.json()["clips"]) >= 1
        clip = rep_done.json()["clips"][0]
        assert clip["rendering_status"] == "ready"
        assert clip["preview_url"].endswith("/preview")
        assert clip["download_url"].endswith("/download")
        preview = client.get(clip["preview_url"])
        download = client.get(clip["download_url"])
        assert preview.status_code == 200 and preview.headers["content-type"] == "video/mp4"
        assert download.status_code == 200
        assert "attachment" in download.headers["content-disposition"]
        rendered = Path(client.app.state.settings.rendered_clips_dir) / rep_id / f"{clip['id']}.mp4"
        from app.services.clip_renderer import probe_video

        info = probe_video(rendered)
        assert info["duration_seconds"] == pytest.approx(clip["end_s"] - clip["start_s"], abs=0.5)
        video_stream = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
        assert (video_stream["width"], video_stream["height"]) == (1080, 1920)
        assert any(stream["codec_type"] == "audio" for stream in info["streams"])
        assert source_paths_seen_during_render
        assert not (Path(client.app.state.settings.uploads_dir) / f"{rep_id}.mp4").exists()

        private_user = client.post(
            "/api/v1/auth/register",
            json={
                "name": "Private creator",
                "email": "private@example.com",
                "password": "strongpassword123",
            },
        ).json()
        private_token = private_user["token"]
        private_preview = client.get(
            clip["preview_url"], headers={"Authorization": f"Bearer {private_token}"}
        )
        assert private_preview.status_code == 404

    # Corrupt video fails job gracefully with creator-readable message
    bad_video_start = client.post(
        "/api/v1/repurposing",
        files={"file": ("corrupt.mp4", b"invalid-video-bytes", "video/mp4")},
    )
    assert bad_video_start.status_code == 202
    bad_rep = client.get(f"/api/v1/repurposing/{bad_video_start.json()['id']}").json()
    assert bad_rep["status"] == "failed"
    assert bad_rep["error"]
    assert not list(
        Path(client.app.state.settings.uploads_dir).glob(f"{bad_video_start.json()['id']}.*")
    )

    # Real video upload analysis
    if video_file is not None:
        with video_file.open("rb") as fh:
            vid_anl = client.post(
                "/api/v1/analysis",
                files={"file": ("clip_source.mp4", fh, "video/mp4")},
                data={"title": "Test upload analysis"},
            )
        assert vid_anl.status_code == 202
        anl_done = client.get(f"/api/v1/analysis/{vid_anl.json()['id']}").json()
        assert anl_done["status"] == "done"
        assert anl_done["duration_s"] >= 25

    # Monthly free-tier clip limit (3 clips max): we already ran 2 (or 1 if no ffmpeg)
    # Run until 4th attempt returns 429 RFC 9457 Problem Details
    for _ in range(5):
        resp = client.post(
            "/api/v1/repurposing",
            files={"file": ("extra.mp4", b"invalid-video-bytes", "video/mp4")},
        )
        if resp.status_code == 429:
            assert resp.headers["content-type"].startswith("application/problem+json")
            assert resp.json()["code"] == "monthly_limit_reached"
            break
    else:
        raise AssertionError(
            "Expected 429 monthly_limit_reached once free-tier clip limit exceeded"
        )


def test_register_validation_and_404_problem_details(client: TestClient) -> None:
    # Register + duplicate email conflict
    reg = client.post(
        "/api/v1/auth/register",
        json={"name": "Deep", "email": "deep@example.com", "password": "strongpassword123"},
    )
    assert reg.status_code == 201
    assert reg.json()["user"]["name"] == "Deep"

    dup = client.post(
        "/api/v1/auth/register",
        json={"name": "Deep", "email": "deep@example.com", "password": "strongpassword123"},
    )
    assert dup.status_code == 409
    assert dup.json()["code"] == "email_already_registered"

    # 422 validation error returns string `detail` in RFC 9457 format
    invalid_pref = client.put(
        "/api/v1/me/preferences",
        json={
            "niche": "a",
            "language": "Spanish",
            "goal": "grow",
            "brief_time": "bad",
            "email_brief": True,
        },
    )
    assert invalid_pref.status_code == 422
    assert invalid_pref.headers["content-type"].startswith("application/problem+json")
    assert isinstance(invalid_pref.json()["detail"], str)
    assert invalid_pref.json()["code"] == "validation_error"

    # 404 lookups
    for path in ("/api/v1/ideas/nope", "/api/v1/analysis/nope", "/api/v1/repurposing/nope"):
        miss = client.get(path)
        assert miss.status_code == 404
        assert miss.headers["content-type"].startswith("application/problem+json")
        assert isinstance(miss.json()["detail"], str)


def test_production_requires_sign_in_for_anonymous_callers(tmp_path: Path) -> None:
    from app.core.config import Settings
    from app.db.session import reset_runtime
    from app.main import create_app

    production = Settings(
        app_env="production",
        allow_anonymous_demo_user=False,
        secret_key="production-secret-key-at-least-32-bytes",
        database_url=f"sqlite:///{(tmp_path / 'prod.db').as_posix()}",
        db_fallback_to_sqlite=False,
        redis_url="",
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        sqlite_fallback_path=tmp_path / "prod.db",
        youtube_api_key="",
        news_api_key="",
        rss_feed_urls="",
    )
    assert production.allow_anonymous_demo_user is False

    reset_runtime()
    try:
        with TestClient(create_app(production)) as prod_client:
            resp = prod_client.get("/api/v1/me")
            assert resp.status_code == 401
            assert resp.headers["content-type"].startswith("application/problem+json")
            assert resp.json()["code"] == "missing_token"
    finally:
        reset_runtime()


def test_production_refuses_placeholder_secret_key() -> None:
    import pytest

    from app.core.config import Settings

    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(app_env="production")
