# Deployment

Two images and one compose file. Nothing here deploys itself: there is no CI deploy job, no
managed database and no reverse proxy — a deployment is these steps run against a host you
control.

## What ships

| Image | Dockerfile | Serves |
|-------|------------|--------|
| API | `backend/Dockerfile` | `uvicorn app.main:app` on port 8000 |
| Web | `frontend/Dockerfile` | `npm start` (Next.js) on port 3000 |

The API image copies `ai-engine/`, `intelligence/`, `recommendation-engine/` and `ml-engine/`
next to `backend/`. The M1/M2 adapters import them from the repository, not from a package;
without those directories the container still starts but degrades to the fallback engines.
The API image also installs FFmpeg/FFprobe. Locally, both binaries must be on `PATH`. Uploaded
sources are removed after clip rendering; generated MP4 files remain under `DATA_DIR/clips/`.
Mount `DATA_DIR` on durable storage shared by every API process that serves the jobs. The existing
Compose `api_data` volume already persists this directory. Jobs still run in the API process, so
run one API replica unless a shared worker/storage design is added.

The web image inlines every `NEXT_PUBLIC_*` value at build time. An image built without an API
origin cannot be pointed at one with a run-time environment variable: rebuild it.
`API_INTERNAL_URL` is the one exception, and it is server-side only: it is read at run time
and tells the Next.js server where to reach the API, while the browser keeps using
`NEXT_PUBLIC_API_URL`.

## Local, with compose

```bash
docker compose up -d                              # Postgres + Redis
docker compose --profile api up -d --build        # + the API on :8000
docker compose --profile web up -d --build        # + the web app on :3000
```

`web` does not declare `depends_on`: profiles are independent, so start `api` first.
The browser loads the app from `localhost`, so `NEXT_PUBLIC_API_URL=http://localhost:8000`
is correct, and compose gives the container `API_INTERNAL_URL=http://api:8000` for the
server-side calls it makes over the compose network.

## Building by hand

```bash
docker build -f backend/Dockerfile -t creatorpilot-api .
docker build -f frontend/Dockerfile \
    --build-arg NEXT_PUBLIC_API_URL=https://api.example.com \
    --build-arg NEXT_PUBLIC_USE_MOCKS=false \
    -t creatorpilot-web ./frontend
```

The API context is the repository root (it needs the four engine directories); the web context
is `frontend/` alone (its `.dockerignore` keeps `node_modules` and `.next` out of the context).

## Environment

`.env.example` is the full list. The values a production deployment must set:

| Variable | Why it cannot be left at the default |
|----------|--------------------------------------|
| `APP_ENV=production` | Turns on every production check below |
| `SECRET_KEY` | Startup fails without a unique random value of at least 32 bytes |
| `DATABASE_URL` | Point it at Postgres; SQLite is the local fallback |
| `CORS_ORIGINS` | Must include the browser origin, or the app cannot call the API |
| `FRONTEND_URL` | The origin used in link-building and OAuth redirects |
| `ALLOW_ANONYMOUS_DEMO_USER` | Leave `false`: anonymous requests get `401 missing_token` |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI` | Sign-in with Google |
| `ALLOW_DEV_GOOGLE_OAUTH` | Leave `false` in production |
| `MAX_UPLOAD_MB`, `MAX_THUMBNAIL_MB` | Upload limits in the API, not only the UI |
| `CLIP_CAPTION_FONT_SIZE` | Transcript caption size (12–48); defaults to 22 |
| `CLIP_CAPTION_COLOR` | Caption color: `white` or `yellow`; defaults to white |
| `CLIP_BURNED_SUBTITLES` | Burn captions from available M1 transcript timestamps; defaults to `true` |

Generate a key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

## After it is up

- `GET /health` and `GET /api/v1/health` are the liveness probes; both are safe to poll.
- A product route without a token must answer `401` with code `missing_token`; anything else
  means demo access is still on.
- Upload a video and poll `/api/v1/repurposing/{id}` through `done`; play a clip using its preview
  URL and verify its download endpoint. The API container includes FFmpeg and FFprobe.
- Check the API logs for `db_fallback=true`: the API served from SQLite, so `DATABASE_URL` is
  wrong or Postgres is unreachable.

## What this does not include

- TLS termination and a reverse proxy: terminate HTTPS in front of both ports.
- A managed database, backups or migrations: the schema is created by `init_database` at
  startup; see [database_schema.md](database_schema.md).
- A task queue: jobs run in the API process, and a restart fails stale ones on startup.
- Object storage: uploaded sources and rendered clips use the existing local persistent `DATA_DIR`
  volume. Configure durable storage and backups for production; sources are deleted after rendering.
- A deployment pipeline: the images are built by hand or by whatever CI you add.
