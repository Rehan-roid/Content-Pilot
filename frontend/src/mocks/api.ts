/**
 * SAMPLE DATA for building screens before the backend exists.
 *
 * Nothing here is real: the ideas, numbers and news are made up to look
 * like an Indian history channel. The app shows a "Sample data" banner
 * whenever these are in use. Delete nothing here; the real API simply
 * replaces it when NEXT_PUBLIC_USE_MOCKS is off.
 */
import type {
  Account,
  AnalysisResult,
  Channel,
  ClipsResult,
  ContentKit,
  Idea,
  Preferences,
  Session,
  ThumbnailCheck,
  TodayBrief,
} from "@/lib/types";

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

const ideas: Idea[] = [
  {
    id: "dabbawalas",
    title: "Why Mumbai's dabbawalas never get lost",
    why: "Searches are rising, few recent videos exist, and small channels like yours are beating their usual views on it.",
    reasons: [
      "Searches for this topic rose this week",
      "Only 3 videos on it in the past year",
      "Two similar small channels got 4–5× their average views",
    ],
    signals: {
      demand: { value: 0.86, label: "High" },
      competition: { value: 0.22, label: "Low" },
      earning: { value: 0.55, label: "Medium" },
    },
    score: 82,
    sources: [{ label: "Google Trends", url: "https://trends.google.com" }],
  },
  {
    id: "forgotten-port",
    title: "The forgotten port that built Bombay",
    why: "The top results are old with weak production, and the topic fits the format of your best videos.",
    reasons: [
      "Top 5 results are over 4 years old",
      "Matches your two best-performing videos",
      "History explainers in this niche earn above average",
    ],
    signals: {
      demand: { value: 0.6, label: "Medium" },
      competition: { value: 0.25, label: "Low" },
      earning: { value: 0.72, label: "High" },
    },
    score: 76,
    sources: [{ label: "YouTube search", url: "https://www.youtube.com" }],
  },
  {
    id: "first-airline",
    title: "What happened to India's first airline?",
    why: "There's a news hook this week and viewers keep asking about it in comments, though bigger channels are starting to cover it.",
    reasons: [
      "A news story this week mentions it",
      "Asked about 12 times in comments on similar channels",
      "Two large channels posted on it this month",
    ],
    signals: {
      demand: { value: 0.75, label: "High" },
      competition: { value: 0.55, label: "Medium" },
      earning: { value: 0.5, label: "Medium" },
    },
    score: 71,
    sources: [{ label: "News feed", url: "https://news.google.com" }],
  },
];

// --- Account ------------------------------------------------------------------
// Kept in server memory so changes survive page loads until the dev server restarts.

let user: Session["user"] = {
  id: "sample-user",
  name: "Sample Creator",
  email: "creator@example.com",
  avatar_url: null,
  plan: "free",
  created_at: "2026-11-01T00:00:00Z",
};

let channel: Account["channel"] = null;

let preferences: Preferences = {
  niche: "Indian history",
  language: "Hinglish",
  goal: "grow",
  brief_time: "07:00",
  email_brief: true,
};

export async function signIn(email: string): Promise<Session> {
  await wait(600);
  const local = email.split("@")[0] || "creator";
  const name = local
    .split(/[._-]+/)
    .filter(Boolean)
    .map((w) => w[0].toUpperCase() + w.slice(1))
    .join(" ");
  user = { ...user, email: email || user.email, name: name || user.name };
  return { token: "sample-token", user };
}

export async function signOut(): Promise<void> {
  await wait(200);
}

export async function getAccount(): Promise<Account> {
  await wait(400);
  return {
    user,
    channel,
    preferences,
    usage: {
      resets_at: new Date(new Date().getFullYear(), new Date().getMonth() + 1, 1).toISOString(),
      items: [
        { key: "kits", label: "Content kits", used: 12, limit: 30 },
        { key: "reviews", label: "Video reviews", used: 4, limit: 10 },
        { key: "thumbnails", label: "Thumbnail checks", used: 9, limit: 30 },
        { key: "clips", label: "Clip jobs", used: 3, limit: 3 },
      ],
    },
  };
}

export async function updatePreferences(next: Preferences): Promise<Preferences> {
  await wait(500);
  preferences = next;
  if (channel) channel = { ...channel, niche: next.niche, language: next.language };
  return preferences;
}

export async function connectChannel(url: string, language: string): Promise<Channel> {
  await wait(700);
  const handle = url.match(/@([\w.-]+)/)?.[1] ?? "yourchannel";
  const lang = (["English", "Hindi", "Hinglish"].includes(language) ? language : "English") as Preferences["language"];
  preferences = { ...preferences, language: lang };
  channel = {
    id: "sample-channel",
    name: "Sample history channel",
    handle: `@${handle}`,
    niche: preferences.niche,
    language: lang,
    subscribers: 48000,
    analytics_connected: false,
  };
  return channel;
}

/** Next time a month/day comes round, as YYYY-MM-DD. */
function next(month: number, day: number) {
  const now = new Date();
  let year = now.getFullYear();
  if (new Date(year, month - 1, day) < new Date(now.getFullYear(), now.getMonth(), now.getDate())) year += 1;
  return `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

export async function getToday(): Promise<TodayBrief> {
  await wait(500);
  return {
    niche: preferences.niche,
    updated_at: new Date().toISOString(),
    snapshot: {
      subscribers: channel?.subscribers ?? 48000,
      subscribers_change_30d: 1240,
      median_views: 9200,
      uploads_30d: 3,
      best_recent: {
        title: "The trains that built Mumbai",
        url: "#",
        views: 29400,
        multiple: 3.2,
      },
    },
    upcoming: [
      { id: "u1", date: next(12, 16), title: "Vijay Diwas", why: "Searches on 1971 history rise every year in the week before.", kind: "anniversary" },
      { id: "u2", date: next(12, 19), title: "Goa Liberation Day", why: "Fits your colonial-era videos; little recent coverage.", kind: "anniversary" },
      { id: "u3", date: next(1, 26), title: "Republic Day", why: "Biggest history search spike of the year. Plan 3 weeks ahead.", kind: "event" },
    ],
    ideas,
    news: [
      { id: "n1", title: "Heritage walk route announced for the Fort district", source: "Sample news", url: "#", kind: "news", published_at: new Date(Date.now() - 2 * 3600e3).toISOString() },
      { id: "n2", title: "New excavation report on a Harappan site", source: "Sample blog", url: "#", kind: "blog", published_at: new Date(Date.now() - 5 * 3600e3).toISOString() },
      { id: "n3", title: "Festival searches lift Mumbai food history", source: "Sample trend", url: "#", kind: "trend", published_at: new Date(Date.now() - 9 * 3600e3).toISOString() },
    ],
    rpm: { low: 45, high: 110, currency: "INR", is_personal: false },
  };
}

export async function getIdea(id: string): Promise<Idea> {
  await wait(300);
  const idea = ideas.find((i) => i.id === id);
  if (!idea) throw new Error("Idea not found");
  return idea;
}

export async function getContentKit(id: string): Promise<ContentKit> {
  await wait(1200);
  return {
    idea_id: id,
    titles: [
      { text: "How 5,000 dabbawalas deliver lunch without a single app", angle: "number", score: 84 },
      { text: "Mumbai's lunch system that almost never gets lost", angle: "curiosity", score: 79 },
      { text: "Why can't tech beat the dabbawalas?", angle: "question", score: 77 },
      { text: "The dabbawala code: Mumbai's 130-year-old delivery secret", angle: "benefit", score: 72 },
      { text: "Delivery apps are slower than this 1890s system", angle: "contrarian", score: 68 },
    ],
    hook: "Every day, lunch crosses half of Mumbai and almost never reaches the wrong desk. No app, no GPS. Here's how.",
    outline: [
      "Hook: the scale and the error rate",
      "Origin story in the 1890s",
      "The colour-and-number code, explained on screen",
      "A single tiffin's journey, station by station",
      "What delivery apps borrowed from them",
      "Payoff: why it still works today",
    ],
    description:
      "How do Mumbai's dabbawalas move thousands of lunches a day without losing them? We follow one tiffin across the city and decode the system behind it.",
    hashtags: ["#Mumbai", "#Dabbawala", "#IndianHistory"],
    tags: ["mumbai dabbawala", "dabbawala system", "mumbai history", "indian history hindi"],
    thumbnail_concepts: [
      "Close-up of a coded tiffin lid, big text: 'NO GPS'",
      "Your face, surprised, next to a stack of tiffins on a train",
    ],
    best_time: "Saturday, 6–8 pm",
  };
}

// --- Jobs: analysis and clips progress over a few seconds -------------------

const jobs = new Map<string, number>();
const JOB_SECONDS = 5;

function progressOf(id: string) {
  const started = jobs.get(id) ?? Date.now();
  return Math.min(1, (Date.now() - started) / (JOB_SECONDS * 1000));
}

export async function startAnalysis(form: FormData): Promise<{ id: string }> {
  await wait(400);
  if (!form.get("file") && !form.get("script")) {
    throw new Error("Add a video or paste a script first.");
  }
  const id = `analysis-${Date.now()}`;
  jobs.set(id, Date.now());
  return { id };
}

export async function getAnalysis(id: string): Promise<AnalysisResult> {
  await wait(200);
  const progress = progressOf(id);
  const done = progress >= 1;
  return {
    id,
    status: done ? "done" : progress < 0.1 ? "queued" : "processing",
    progress,
    overall_score: done ? 68 : null,
    duration_s: 420,
    breakdown: done
      ? [
          { key: "hook", label: "Hook", score: 82, note: "Clear question in the first 4 seconds." },
          { key: "pacing", label: "Pacing", score: 54, note: "Intro runs long before the main point." },
          { key: "packaging", label: "Title & thumbnail fit", score: 74, note: "Title promise is paid off at 5:10." },
          { key: "demand", label: "Topic demand", score: 81, note: "Searches rising in your niche." },
          { key: "quality", label: "Audio & visuals", score: 61, note: "Two long stretches with no visual change." },
        ]
      : [],
    strengths: done
      ? [
          { at_s: 3, text: "Strong curiosity hook" },
          { at_s: 150, text: "Clear story arc through the middle" },
        ]
      : [],
    fixes: done
      ? [
          { at_s: 12, text: "Intro takes 40 s to reach the main point. Cut it to 15 s.", priority: 1 },
          { at_s: 250, text: "Same explanation repeated. Cut the second one.", priority: 2 },
          { at_s: 330, text: "No visual change for 45 s. Add a map or b-roll.", priority: 2 },
        ]
      : [],
    dropoff: done
      ? [
          { start_s: 0, end_s: 10, risk: "low", reason: "Strong hook", fix: null },
          { start_s: 10, end_s: 50, risk: "high", reason: "Slow intro before the main point", fix: "Cut to 15 s" },
          { start_s: 50, end_s: 240, risk: "low", reason: "Story moves quickly", fix: null },
          { start_s: 240, end_s: 280, risk: "medium", reason: "Repeated explanation", fix: "Remove the repeat" },
          { start_s: 280, end_s: 320, risk: "low", reason: "New reveal", fix: null },
          { start_s: 320, end_s: 365, risk: "high", reason: "No visual change", fix: "Add a map or b-roll" },
          { start_s: 365, end_s: 420, risk: "medium", reason: "Payoff comes late", fix: "Tease it earlier" },
        ]
      : [],
    error: null,
  };
}

export async function checkThumbnail(): Promise<ThumbnailCheck> {
  await wait(1000);
  return {
    overall: 64,
    checks: [
      { key: "readability", label: "Readable on a phone", status: "warn", detail: "Text gets hard to read at small size. Use fewer, bigger words." },
      { key: "focus", label: "One clear subject", status: "pass", detail: "The tiffin stack stands out." },
      { key: "text", label: "Short text", status: "fail", detail: "7 words. Aim for 3 or fewer." },
      { key: "face", label: "Expressive face", status: "warn", detail: "No face found. Faces often help in this niche." },
      { key: "contrast", label: "Stands out on light and dark", status: "pass", detail: "Good contrast on both backgrounds." },
      { key: "timestamp", label: "Clear of the timestamp", status: "pass", detail: "Nothing important in the bottom-right corner." },
    ],
  };
}

export async function startClips(): Promise<{ id: string }> {
  await wait(400);
  const id = `clips-${Date.now()}`;
  jobs.set(id, Date.now());
  return { id };
}

export async function getClips(id: string): Promise<ClipsResult> {
  await wait(200);
  const progress = progressOf(id);
  const done = progress >= 1;
  return {
    id,
    status: done ? "done" : "processing",
    progress,
    clips: done
      ? [
          { id: "c1", start_s: 62, end_s: 104, title: "The code on every tiffin", hook: "This lid tells a stranger exactly where to go.", hashtags: ["#Mumbai", "#Shorts"], score: 88 },
          { id: "c2", start_s: 180, end_s: 221, title: "One lunch, four hands", hook: "Your lunch changes hands four times before noon.", hashtags: ["#Dabbawala", "#Shorts"], score: 81 },
          { id: "c3", start_s: 290, end_s: 318, title: "Faster than an app?", hook: "Delivery apps studied these men. Here's why.", hashtags: ["#IndianHistory", "#Shorts"], score: 74 },
        ]
      : [],
    error: null,
  };
}
