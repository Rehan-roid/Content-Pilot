# API contract (frontend ↔ FastAPI)

What the frontend calls and what it expects back. The exact field types are in
`src/lib/types.ts`; this file is the human-readable version for the backend team.

- Base path: `/api/v1`. JSON, `snake_case` fields, ISO-8601 UTC timestamps.
- Scores shown to creators are integers 0–100. Signals are floats 0–1 with a `label`
  (`Low`, `Medium`, `High`).
- Errors: any non-2xx with a JSON body `{ "title", "detail", "code" }`. The frontend shows
  `detail` to the creator, so write it for them ("That channel link doesn't exist"), never a
  stack trace.
- CORS: allow `http://localhost:3000` in development.
- Auth is **off for now** (`NEXT_PUBLIC_AUTH_ENABLED=false`): requests arrive with no
  `Authorization` header, so treat them all as one demo user. `/me` and `/me/preferences`
  still need to work for the Settings page.
- When auth is on, calls made from the Next.js server send `Authorization: Bearer <token>`. The token
  comes from sign-in and lives in an httpOnly cookie, so browser JavaScript never sees it.

## Endpoints

| Method | Path | Body | Returns | Owner |
|---|---|---|---|---|
| POST | `/auth/login` | `{ email, password }` | `Session { token, user }` | Backend |
| GET | `/auth/google/start` | (browser redirect) | Redirects to Google, then to the frontend's `/auth/callback?code=…` | Backend |
| POST | `/auth/google/exchange` | `{ code }` | `Session` (the code is one-time, short-lived) | Backend |
| POST | `/auth/logout` | | `204` | Backend |
| GET | `/me` | | `Account { user, channel, preferences, usage }` | Backend |
| PUT | `/me/preferences` | `Preferences` | `Preferences` | Backend |
| POST | `/channels` | `{ url, language }` | `Channel` | Data |
| GET | `/today?channel_id=` | | `TodayBrief` | Data + Scoring |
| GET | `/ideas/{id}` | | `Idea` | Scoring |
| POST | `/ideas/{id}/kit` | | `ContentKit` | AI |
| POST | `/analysis` | multipart: `file` (video) **or** `script` (text), `title?` | `{ id }` | Media |
| GET | `/analysis/{id}` | | `AnalysisResult` | Media + AI |
| POST | `/thumbnails/check` | multipart: `image`, `title?` | `ThumbnailCheck` | Media + AI |
| POST | `/repurposing` | multipart: `file` | `{ id }` | Media |
| GET | `/repurposing/{id}` | | `ClipsResult` | Media |

## Long jobs

`/analysis` and `/repurposing` return an `id` straight away. The frontend then polls the GET
endpoint every 1.5 s until `status` is `done` or `failed`:

```json
{ "id": "a1", "status": "processing", "progress": 0.4, "error": null, "...": "rest empty until done" }
```

`status`: `queued` → `processing` → `done` | `failed`. `progress` is 0–1. On `failed`, put a
creator-readable reason in `error`.

## Auth notes

- Sign-in failures: return `401` with a `detail` the creator can read, like "That email and
  password don't match."
- The upload and job endpoints (`/analysis`, `/thumbnails/check`, `/repurposing`) are called
  straight from the browser, so they don't carry the token yet. Fine for the hackathon; to lock
  them down later, either set a backend session cookie with `credentials: "include"`, or route
  uploads through a Next.js Route Handler that adds the token.

## Shapes in brief

```ts
User         { id, name, email, avatar_url, plan: free|pro, created_at }
Session      { token, user: User }
Preferences  { niche, language: English|Hindi|Hinglish, goal: grow|earn|consistency, brief_time: "HH:MM", email_brief }
Account      { user, channel: Channel & { analytics_connected } | null, preferences,
               usage{ resets_at, items[{key,label,used,limit|null}] } }
Idea         { id, title, why, reasons[], signals{demand,competition,earning}, score, sources[{label,url}] }
TodayBrief   { niche, updated_at, snapshot: ChannelSnapshot, ideas: Idea[], news: NewsItem[],
               upcoming: UpcomingDate[], rpm{low,high,currency,is_personal} }
ChannelSnapshot { subscribers, subscribers_change_30d, median_views (last 10 videos), uploads_30d,
               best_recent: { title, url, views, multiple (views ÷ median) } | null }
UpcomingDate { id, date: "YYYY-MM-DD", title, why (one line), kind: anniversary|festival|event }
ContentKit   { idea_id, titles[{text,angle,score}], hook, outline[], description, hashtags[], tags[],
               thumbnail_concepts[], best_time }
AnalysisResult { id, status, progress, overall_score, duration_s, breakdown[{key,label,score,note}],
               strengths[{at_s,text}], fixes[{at_s,text,priority}], dropoff[{start_s,end_s,risk,reason,fix}], error }
ThumbnailCheck { overall, checks[{key,label,status: pass|warn|fail,detail}] }
ClipsResult  { id, status, progress, clips[{id,start_s,end_s,title,hook,hashtags[],score}], error }
```

`src/mocks/api.ts` has a complete example of each, useful as a target when building endpoints.
