"""Initial CreatorPilot schema.

Revision ID: 20261202_0001
Revises:
Create Date: 2026-12-02 00:00:00+00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261202_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=True),
        sa.Column("avatar_url", sa.String(length=512), nullable=True),
        sa.Column("plan", sa.String(length=16), nullable=False),
        sa.Column("is_demo", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "user_preferences",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("niche", sa.String(length=160), nullable=False),
        sa.Column("language", sa.String(length=32), nullable=False),
        sa.Column("goal", sa.String(length=32), nullable=False),
        sa.Column("brief_time", sa.String(length=8), nullable=False),
        sa.Column("email_brief", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "channels",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("external_channel_id", sa.String(length=128), nullable=True),
        sa.Column("url", sa.String(length=512), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("handle", sa.String(length=120), nullable=False),
        sa.Column("niche", sa.String(length=160), nullable=False),
        sa.Column("language", sa.String(length=32), nullable=False),
        sa.Column("subscribers", sa.Integer(), nullable=False),
        sa.Column("subscribers_change_30d", sa.Integer(), nullable=False),
        sa.Column("median_views", sa.Integer(), nullable=False),
        sa.Column("uploads_30d", sa.Integer(), nullable=False),
        sa.Column("best_recent_json", sa.JSON(), nullable=True),
        sa.Column("recent_videos_json", sa.JSON(), nullable=False),
        sa.Column("analytics_connected", sa.Boolean(), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("last_synced_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_channels_user_id", "channels", ["user_id"], unique=False)

    op.create_table(
        "usage_records",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("period_ym", sa.String(length=16), nullable=False),
        sa.Column("kits_used", sa.Integer(), nullable=False),
        sa.Column("reviews_used", sa.Integer(), nullable=False),
        sa.Column("thumbnails_used", sa.Integer(), nullable=False),
        sa.Column("clips_used", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("user_id", "period_ym", name="uq_usage_user_period"),
    )
    op.create_index("ix_usage_records_user_id", "usage_records", ["user_id"], unique=False)

    op.create_table(
        "revoked_tokens",
        sa.Column("jti", sa.String(length=64), primary_key=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "oauth_codes",
        sa.Column("code", sa.String(length=128), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "oauth_states",
        sa.Column("state", sa.String(length=128), primary_key=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "ideas",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "channel_id",
            sa.String(length=64),
            sa.ForeignKey("channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("niche", sa.String(length=160), nullable=False),
        sa.Column("language", sa.String(length=32), nullable=False),
        sa.Column("goal", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("why", sa.Text(), nullable=False),
        sa.Column("reasons_json", sa.JSON(), nullable=False),
        sa.Column("signals_json", sa.JSON(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=False),
        sa.Column("sources_json", sa.JSON(), nullable=False),
        sa.Column("brief_date", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ideas_channel_id", "ideas", ["channel_id"], unique=False)
    op.create_index("ix_ideas_user_id", "ideas", ["user_id"], unique=False)
    op.create_index("ix_ideas_brief_date", "ideas", ["brief_date"], unique=False)

    op.create_table(
        "content_kits",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "idea_id",
            sa.String(length=64),
            sa.ForeignKey("ideas.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("titles_json", sa.JSON(), nullable=False),
        sa.Column("hook", sa.Text(), nullable=False),
        sa.Column("outline_json", sa.JSON(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("hashtags_json", sa.JSON(), nullable=False),
        sa.Column("tags_json", sa.JSON(), nullable=False),
        sa.Column("thumbnail_concepts_json", sa.JSON(), nullable=False),
        sa.Column("best_time", sa.String(length=120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("progress", sa.Float(), nullable=False),
        sa.Column("input_title", sa.String(length=300), nullable=True),
        sa.Column("input_niche", sa.String(length=160), nullable=True),
        sa.Column("input_path", sa.String(length=512), nullable=True),
        sa.Column("input_text", sa.Text(), nullable=True),
        sa.Column("result_json", sa.JSON(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_processing_jobs_user_id", "processing_jobs", ["user_id"], unique=False)
    op.create_index("ix_processing_jobs_kind", "processing_jobs", ["kind"], unique=False)

    op.create_table(
        "thumbnail_audits",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(length=64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(length=300), nullable=True),
        sa.Column("overall_score", sa.Integer(), nullable=False),
        sa.Column("checks_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_thumbnail_audits_user_id", "thumbnail_audits", ["user_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_thumbnail_audits_user_id", table_name="thumbnail_audits")
    op.drop_table("thumbnail_audits")
    op.drop_index("ix_processing_jobs_kind", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_user_id", table_name="processing_jobs")
    op.drop_table("processing_jobs")
    op.drop_table("content_kits")
    op.drop_index("ix_ideas_brief_date", table_name="ideas")
    op.drop_index("ix_ideas_user_id", table_name="ideas")
    op.drop_index("ix_ideas_channel_id", table_name="ideas")
    op.drop_table("ideas")
    op.drop_table("oauth_states")
    op.drop_table("oauth_codes")
    op.drop_table("revoked_tokens")
    op.drop_index("ix_usage_records_user_id", table_name="usage_records")
    op.drop_table("usage_records")
    op.drop_index("ix_channels_user_id", table_name="channels")
    op.drop_table("channels")
    op.drop_table("user_preferences")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
