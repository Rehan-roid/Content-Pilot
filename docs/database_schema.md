# Database schema

The schema is declared once, in `backend/app/db/models.py`, and created by
`init_database(runtime)` when the API starts. There is no migration history in the
repository: a column change is applied to an existing database by hand or by a migration tool
you add, and a development database can be deleted and recreated.

SQLite is the local default (`var/data/creatorpilot.db`). Postgres is the deployed database;
`DATABASE_URL` selects it, and a development process falls back to SQLite when Postgres is down
(`DB_FALLBACK_TO_SQLITE`).

Timestamps are `DateTime(timezone=True)` in UTC. `created_at` / `updated_at` are set by
`TimestampMixin` (or per table) and never by the request body.

## Tables

### `users`

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `name` | string(120) | |
| `email` | string(255) | Unique, indexed |
| `password_hash` | string(255) | Nullable: an OAuth-only account has none |
| `avatar_url` | string(512) | Nullable |
| `plan` | string(16) | Default `free` |
| `is_demo` | bool | The seeded demo account |
| `created_at`, `updated_at` | timestamp | `TimestampMixin` |

### `user_preferences`

One row per user (`user_id` is unique), created on first use rather than at sign-up.

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE` |
| `niche` | string(160) | Default `Creator education` |
| `language` | string(32) | Default `English` |
| `goal` | string(32) | Default `grow` |
| `brief_time` | string(8) | Local briefing time, default `07:00` |
| `email_brief` | bool | Default true |
| `updated_at` | timestamp | |

### `channels`

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE`, indexed |
| `external_channel_id` | string(128) | Nullable |
| `url`, `name`, `handle`, `niche`, `language` | string | |
| `subscribers`, `subscribers_change_30d`, `median_views`, `uploads_30d` | int | Default 0 |
| `best_recent_json`, `recent_videos_json` | JSON | Synced snapshot, not computed at read time |
| `analytics_connected` | bool | Real retention requires YouTube Analytics |
| `source` | string(64) | Default `youtube` |
| `last_synced_at` | timestamp | |
| `created_at`, `updated_at` | timestamp | `TimestampMixin` |

### `usage_records`

Monthly quota counters, one row per user and month (`uq_usage_user_period`).

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE`, indexed |
| `period_ym` | string(16) | `YYYY-MM` |
| `kits_used`, `reviews_used`, `thumbnails_used`, `clips_used` | int | Default 0 |
| `updated_at` | timestamp | |

### `revoked_tokens`

Revocation list by JWT `jti`. Rows are removed once `expires_at` has passed.

| Column | Type | Notes |
|--------|------|-------|
| `jti` | string(64) | Primary key |
| `expires_at` | timestamp | The token's own expiry |
| `revoked_at` | timestamp | |

### `oauth_codes`, `oauth_states`

Single-use OAuth values, each with its own expiry; `oauth_codes` also records
`consumed_at`.

| Table | Primary key | Columns |
|-------|-------------|---------|
| `oauth_codes` | `code` string(128) | `user_id` FK, `expires_at`, `consumed_at`, `created_at` |
| `oauth_states` | `state` string(128) | `expires_at`, `created_at` |

### `ideas`

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `channel_id` | string(64) | FK `channels.id`, `ON DELETE CASCADE`, indexed |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE`, indexed |
| `niche`, `language`, `goal` | string | Request context the idea was ranked for |
| `title` | string(300) | |
| `why` | text | The reasoning shown to the creator |
| `reasons_json`, `signals_json`, `sources_json` | JSON | Evidence and provenance |
| `score` | int | 0–100 |
| `brief_date` | string(16) | Indexed |
| `created_at` | timestamp | |

### `content_kits`

One row per idea (`idea_id` is unique).

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `idea_id` | string(64) | FK `ideas.id`, `ON DELETE CASCADE`, unique |
| `titles_json`, `outline_json`, `hashtags_json`, `tags_json`, `thumbnail_concepts_json` | JSON | |
| `hook`, `description` | text | |
| `best_time` | string(120) | |
| `created_at` | timestamp | |

### `processing_jobs`

Both the analysis and the repurposing pipeline use this table, discriminated by `kind`.

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE`, indexed |
| `kind` | string(32) | `analysis` or `repurposing`, indexed |
| `status` | string(32) | `queued`, `processing`, `done`, `failed` |
| `progress` | float | `0.05` → `0.25` → `0.7` → `1.0` |
| `input_title`, `input_niche` | string | |
| `input_path` | string(512) | Cleared when the upload is deleted |
| `input_text` | text | The pasted script, if any |
| `result_json` | JSON | Score, breakdown, strengths, fixes, drop-off, feature bundle |
| `error` | text | The user-facing failure message |
| `completed_at` | timestamp | |
| `created_at`, `updated_at` | timestamp | `TimestampMixin` |

See [integration_status.md](integration_status.md) for the worker's lifecycle and
`reconcile_stale_jobs`.

### `thumbnail_audits`

| Column | Type | Notes |
|--------|------|-------|
| `id` | string(64) | Primary key |
| `user_id` | string(64) | FK `users.id`, `ON DELETE CASCADE`, indexed |
| `title` | string(300) | Nullable |
| `overall_score` | int | 0–100 |
| `checks_json` | JSON | Per-check results |
| `created_at` | timestamp | |

## Rules

- Deleting a user cascades to preferences, channels, usage, ideas, kits and jobs; nothing
  is orphaned.
- A JSON column holds a payload the engines produced; it is not a cache of a live external
  call, and it is never rewritten to look fresher than it is.
- No table stores a credential, a provider token or a full uploaded file.
