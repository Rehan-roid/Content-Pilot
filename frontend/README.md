# CreatorPilot frontend

Next.js (App Router) + TypeScript + Tailwind CSS v4.

## Run it

```bash
cd frontend
npm install
cp .env.example .env.local   # Windows: copy .env.example .env.local
npm run dev                  # http://localhost:3000
```

With no backend running, leave `NEXT_PUBLIC_USE_MOCKS=true`. Every screen then uses
sample data from `src/mocks/api.ts`, and a yellow banner says so. When the FastAPI backend
is up, set `NEXT_PUBLIC_USE_MOCKS=false` and `NEXT_PUBLIC_API_URL=http://localhost:8000`.

| Command | What it does |
|---|---|
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Production build (also type-checks) |
| `npm run lint` | ESLint |

## Screens

| URL | Screen | File |
|---|---|---|
| `/login` | Sign in (Google or email). Off for now, see below | `src/app/login/page.tsx` |
| `/` | Connect your channel | `src/app/page.tsx` |
| `/today` | Channel snapshot, today's 3 ideas, upcoming dates, niche news | `src/app/(app)/today/page.tsx` |
| `/ideas/[id]` | Evidence + content kit | `src/app/(app)/ideas/[id]/page.tsx` |
| `/review` | Review a video or script, drop-off map | `src/app/(app)/review/page.tsx` |
| `/thumbnails` | Phone-size preview + checklist | `src/app/(app)/thumbnails/page.tsx` |
| `/clips` | Long video into Shorts | `src/app/(app)/clips/page.tsx` |
| `/account` | Settings: channel, personalization, usage (+ profile and sign out when sign-in is on) | `src/app/(app)/account/page.tsx` |

## How the code is laid out

```
src/
├── app/                  # routes (each folder = a URL)
│   ├── page.tsx          # onboarding
│   ├── actions.ts        # Server Actions: sign in/out, connect channel, save preferences
│   ├── login/            # sign-in screen
│   ├── auth/callback/    # Route Handler: finishes Google sign-in
│   └── (app)/            # route group: shared sidebar layout, no "/app" in the URL
│       ├── layout.tsx
│       └── today/ ideas/[id]/ review/ thumbnails/ clips/
│           └── page.tsx, loading.tsx, error.tsx
├── proxy.ts              # sends signed-out visitors to /login
├── components/           # UI pieces (Sidebar, SignalBar, DropOffTimeline…)
├── lib/
│   ├── types.ts          # the API contract: every shape the UI reads
│   ├── api.ts            # every backend call; switches to mocks
│   ├── config.ts         # API URL, mock switch, cookie names
│   ├── session.ts        # read/clear the session cookies (server only)
│   ├── theme.ts          # Light / Dark / System
│   ├── sidebar.ts        # sidebar expanded / collapsed
│   ├── useJob.ts         # start a long job and poll it
│   └── format.ts         # times, money, "2 hours ago"
└── mocks/api.ts          # sample data, clearly fake
```

## Next.js ideas used here (worth learning)

- **Server Components by default.** `today/page.tsx` is an `async` function that fetches on the
  server. No `useEffect`, no loading flags.
- **`loading.tsx` and `error.tsx`.** Next.js wraps each page in Suspense and an error boundary
  for you. Look at `today/` for both.
- **Streaming with `<Suspense>`.** On `ideas/[id]` the idea shows instantly and the slower
  content kit streams in after it.
- **Server Actions.** The onboarding form posts straight to `connectChannelAction` in
  `actions.ts`, which sets a cookie and redirects. No API route.
- **Client Components (`"use client"`)** only where there's interaction: uploads, copy
  buttons, the timeline.
- **Cache Components** is on (`next.config.ts`). Anything that reads cookies or the URL at
  request time sits inside `<Suspense>`; the build tells you if it doesn't.
- `params` is a Promise in this version: `const { id } = await params`.
- **Proxy** (`src/proxy.ts`, called Middleware before v16) runs before each request and sends
  signed-out visitors to `/login`.
- **Route Handlers** (`auth/callback/route.ts`) are plain HTTP endpoints inside the app.
- **`refresh()`** in `savePreferencesAction` re-renders the page with the saved values.

## Sign-in and sessions

**Sign-in is switched off for now.** Anyone can open the app, connect a channel and use every
screen. `/login` forwards to the start, and Account becomes **Settings** (channel,
personalization, usage) without the profile card or sign out. To turn it back on, set
`NEXT_PUBLIC_AUTH_ENABLED=true` in `.env.local` and restart `npm run dev`. The switch lives in
`src/lib/config.ts`; nothing was deleted.

When it's on: sign-in calls the backend, which returns a token. A Server Action stores it in an httpOnly
cookie, so browser JavaScript can't read it, and server-side API calls send it as
`Authorization: Bearer`. In sample mode, any email with an 8+ character password works, and
"Continue with Google" signs you in as a sample creator.

## Dark mode

Light / Dark / System, from the sidebar or Account › Personalization. The choice is saved in
`localStorage`; a tiny script in `<head>` applies it before the first paint so there's no white
flash. Colours are CSS variables: `globals.css` redefines them under `[data-theme="dark"]`, so
components never need `dark:` classes. Text on marigold uses `text-on-marigold`, and text on
`bg-ink` uses `text-canvas`, so both stay readable in either theme.

## Sidebar

On desktop the sidebar folds into an icon rail with the button next to the logo; the choice is
remembered on the device. Like the theme, a script in `<head>` sets `data-sidebar="collapsed"`
before the page paints, and the `collapsed:` Tailwind variant (defined in `globals.css`) does the
layout, so there's no jump on load. Example: `w-60 collapsed:w-[76px]`. On phones it becomes a
top bar with a slide-out menu (closes on Escape, on tapping outside, or after choosing a page).

## Design tokens (Option B, "Signal")

Defined once in `src/app/globals.css` under `@theme`, used as Tailwind classes:
`bg-canvas`, `bg-surface`, `text-ink`, `text-muted`, `bg-marigold` (main actions only),
`bg-steel` (competition), `text-on-marigold`, `font-display` (Bricolage Grotesque), `font-sans` (Inter).

## Rules of thumb

- Screens never call `fetch` directly; add a function to `src/lib/api.ts`.
- A new field from the backend goes in `src/lib/types.ts` and `API_CONTRACT.md` first.
- The UI never invents scores or copy. The backend produces them; the UI shows them.
- Every screen that loads data has a loading, empty and error state.
