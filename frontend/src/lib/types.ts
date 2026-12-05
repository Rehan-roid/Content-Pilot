/**
 * API contract between the frontend and the FastAPI backend.
 *
 * Every shape the UI reads lives here. The backend returns these exact
 * fields (snake_case) from the endpoints listed in API_CONTRACT.md.
 * Change this file and API_CONTRACT.md together.
 */

/** A 0–1 signal shown as a bar. `label` is what the creator reads. */
export type Signal = {
  value: number;
  label: "Low" | "Medium" | "High";
};

export type Source = {
  label: string;
  url: string;
};

export type Channel = {
  id: string;
  name: string;
  handle: string;
  niche: string;
  language: string;
  subscribers: number;
};

export type User = {
  id: string;
  name: string;
  email: string;
  avatar_url: string | null;
  plan: "free" | "pro";
  created_at: string;
};

/** Returned by sign-in. The token goes in an httpOnly cookie, never in JS. */
export type Session = {
  token: string;
  user: User;
};

export type Goal = "grow" | "earn" | "consistency";

export type Preferences = {
  niche: string;
  language: "English" | "Hindi" | "Hinglish";
  goal: Goal;
  /** "HH:MM", creator's local time */
  brief_time: string;
  email_brief: boolean;
};

export type UsageItem = {
  key: "kits" | "reviews" | "thumbnails" | "clips";
  label: string;
  used: number;
  /** null = unlimited */
  limit: number | null;
};

export type Account = {
  user: User;
  channel: (Channel & { analytics_connected: boolean }) | null;
  preferences: Preferences;
  usage: {
    resets_at: string;
    items: UsageItem[];
  };
};

export type Idea = {
  id: string;
  title: string;
  /** One sentence: why this idea, in plain words. */
  why: string;
  /** Specific evidence behind the score, e.g. "Only 3 videos in the past year". */
  reasons: string[];
  signals: {
    demand: Signal;
    competition: Signal;
    earning: Signal;
  };
  /** 0–100 */
  score: number;
  sources: Source[];
};

export type NewsItem = {
  id: string;
  title: string;
  source: string;
  url: string;
  kind: "news" | "blog" | "trend";
  published_at: string;
};

export type RpmRange = {
  low: number;
  high: number;
  currency: "INR" | "USD";
  /** True once the creator connects YouTube Analytics. */
  is_personal: boolean;
};

/** The connected channel at a glance, shown at the top of Today. */
export type ChannelSnapshot = {
  subscribers: number;
  subscribers_change_30d: number;
  /** Median views of the last 10 long videos. */
  median_views: number;
  uploads_30d: number;
  /** Most recent video that beat the median by the widest margin. */
  best_recent: {
    title: string;
    url: string;
    views: number;
    /** views ÷ median_views, e.g. 3.2 */
    multiple: number;
  } | null;
};

/** A date coming up that the niche could make a timely video about. */
export type UpcomingDate = {
  id: string;
  /** YYYY-MM-DD */
  date: string;
  title: string;
  /** One line: why it matters to this niche. */
  why: string;
  kind: "anniversary" | "festival" | "event";
};

export type TodayBrief = {
  niche: string;
  updated_at: string;
  snapshot: ChannelSnapshot;
  ideas: Idea[];
  news: NewsItem[];
  upcoming: UpcomingDate[];
  rpm: RpmRange;
};

export type TitleOption = {
  text: string;
  angle: "curiosity" | "benefit" | "number" | "question" | "contrarian";
  /** 0–100 */
  score: number;
};

export type ContentKit = {
  idea_id: string;
  titles: TitleOption[];
  hook: string;
  outline: string[];
  description: string;
  hashtags: string[];
  tags: string[];
  thumbnail_concepts: string[];
  best_time: string;
};

export type JobStatus = "queued" | "processing" | "done" | "failed";

export type ScorePart = {
  key: "hook" | "pacing" | "packaging" | "demand" | "quality";
  label: string;
  /** 0–100 */
  score: number;
  note: string;
};

export type TimedNote = {
  /** Seconds from the start of the video. */
  at_s: number;
  text: string;
};

export type DropOffSegment = {
  start_s: number;
  end_s: number;
  risk: "low" | "medium" | "high";
  reason: string;
  fix: string | null;
};

export type AnalysisResult = {
  id: string;
  status: JobStatus;
  /** 0–1 while processing */
  progress: number;
  /** "potential" score, 0–100 */
  overall_score: number | null;
  duration_s: number;
  breakdown: ScorePart[];
  strengths: TimedNote[];
  fixes: (TimedNote & { priority: 1 | 2 | 3 })[];
  dropoff: DropOffSegment[];
  error: string | null;
};

export type ThumbnailCheck = {
  /** 0–100 */
  overall: number;
  checks: {
    key: "readability" | "focus" | "text" | "face" | "contrast" | "timestamp";
    label: string;
    status: "pass" | "warn" | "fail";
    detail: string;
  }[];
};

export type Clip = {
  id: string;
  start_s: number;
  end_s: number;
  title: string;
  hook: string;
  hashtags: string[];
  /** 0–100 */
  score: number;
  rendering_status: "queued" | "rendering" | "ready" | "failed";
  preview_url: string | null;
  download_url: string | null;
};

export type ClipsResult = {
  id: string;
  status: JobStatus;
  progress: number;
  clips: Clip[];
  error: string | null;
};
