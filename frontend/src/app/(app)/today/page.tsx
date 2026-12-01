import type { Metadata } from "next";
import { IdeaCard, TopPickCard } from "@/components/IdeaCards";
import { EmptyState } from "@/components/states";
import { Card, PageHeader, SectionTitle } from "@/components/ui";
import { getToday } from "@/lib/api";
import { formatCount, formatMoney, timeAgo } from "@/lib/format";
import { requireChannelId, requireSession } from "@/lib/session";
import type { ChannelSnapshot, RpmRange, UpcomingDate } from "@/lib/types";

export const metadata: Metadata = { title: "Today" };

/**
 * A Server Component: it fetches on the server and sends finished HTML.
 * While it waits, Next.js shows ./loading.tsx; if it throws, ./error.tsx.
 */
export default async function TodayPage() {
  const token = await requireSession();
  const channelId = await requireChannelId();
  const brief = await getToday(channelId, token);
  const [topPick, ...rest] = brief.ideas;

  return (
    <div className="flex flex-col gap-6">
      <PageHeader title="Make this today" subtitle={`${brief.niche} niche, updated ${timeAgo(brief.updated_at)}`} />

      <Snapshot snapshot={brief.snapshot} rpm={brief.rpm} />

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
        <section aria-label="Ideas" className="flex min-w-0 flex-col gap-5">
          {!topPick ? (
            <EmptyState title="No strong ideas today">
              Nothing in your niche cleared the bar this morning. Check back tomorrow, or review a draft you already
              have.
            </EmptyState>
          ) : (
            <>
              <TopPickCard idea={topPick} />
              {rest.length > 0 && (
                <div className="grid gap-5 md:grid-cols-2">
                  {rest.map((idea) => (
                    <IdeaCard key={idea.id} idea={idea} />
                  ))}
                </div>
              )}
            </>
          )}
        </section>

        <aside aria-label="Your niche" className="grid items-start gap-5 md:grid-cols-2 xl:grid-cols-1">
          <Upcoming dates={brief.upcoming} />

          <Card as="section" className="flex flex-col gap-3">
            <SectionTitle>In your niche today</SectionTitle>
            {brief.news.length === 0 ? (
              <p className="text-muted">No news in your niche since yesterday.</p>
            ) : (
              <ul className="-mx-2 flex flex-col">
                {brief.news.map((item) => (
                  <li key={item.id}>
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noreferrer"
                      className="block rounded-xl px-2 py-2.5 hover:bg-chip"
                    >
                      <span className="block font-medium leading-snug">{item.title}</span>
                      <span className="text-sm text-muted">
                        {item.source}, {timeAgo(item.published_at)}
                      </span>
                    </a>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </aside>
      </div>
    </div>
  );
}

/** The channel at a glance: one band split into cells, not four separate cards. */
function Snapshot({ snapshot, rpm }: { snapshot: ChannelSnapshot; rpm: RpmRange }) {
  const change = snapshot.subscribers_change_30d;
  return (
    // gap-px over a tinted background draws the dividers between cells at every width.
    <section className="grid gap-px overflow-hidden rounded-2xl bg-track sm:grid-cols-2 xl:grid-cols-[1fr_1fr_0.8fr_1.3fr_1.8fr]">
      <h2 className="sr-only">Your channel at a glance</h2>
      <Stat label="Subscribers" value={formatCount(snapshot.subscribers)}>
        <span className={change >= 0 ? "text-good" : "text-bad"}>
          {change >= 0 ? "+" : "−"}
          {formatCount(Math.abs(change))}
        </span>{" "}
        in 30 days
      </Stat>
      <Stat label="Typical views" value={formatCount(snapshot.median_views)}>
        Median of your last 10 videos
      </Stat>
      <Stat label="Uploads" value={String(snapshot.uploads_30d)}>
        In the last 30 days
      </Stat>
      <Stat
        label="Estimated RPM"
        value={`${formatMoney(rpm.low, rpm.currency)}–${formatMoney(rpm.high, rpm.currency)}`}
      >
        {rpm.is_personal ? "Per 1,000 views, from your Analytics" : "Per 1,000 views, niche estimate"}
      </Stat>
      <div className="bg-surface px-6 py-5 sm:col-span-2 xl:col-span-1">
        <p className="text-sm font-semibold text-muted">Your best recent video</p>
        {snapshot.best_recent ? (
          <>
            <a
              href={snapshot.best_recent.url}
              target="_blank"
              rel="noreferrer"
              className="mt-1 block truncate font-display text-lg font-extrabold hover:underline"
            >
              {snapshot.best_recent.title}
            </a>
            <p className="mt-1 text-sm text-muted">
              {formatCount(snapshot.best_recent.views)} views,{" "}
              <strong className="text-ink">{snapshot.best_recent.multiple.toFixed(1)}×</strong> your typical video.
              Today’s ideas lean on what made it work.
            </p>
          </>
        ) : (
          <p className="mt-1 text-sm text-muted">Nothing has beaten your typical views lately.</p>
        )}
      </div>
    </section>
  );
}

function Stat({ label, value, children }: { label: string; value: string; children: React.ReactNode }) {
  return (
    <div className="bg-surface px-6 py-5">
      <p className="text-sm font-semibold text-muted">{label}</p>
      <p className="mt-1 font-display text-3xl font-extrabold">{value}</p>
      <p className="mt-1 text-sm text-muted">{children}</p>
    </div>
  );
}

const kindLabel = { anniversary: "Anniversary", festival: "Festival", event: "Event" };

function Upcoming({ dates }: { dates: UpcomingDate[] }) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  return (
    <Card as="section" className="flex flex-col gap-3">
      <SectionTitle>Coming up</SectionTitle>
      {dates.length === 0 ? (
        <p className="text-muted">No dates in your niche in the next few weeks.</p>
      ) : (
        <ul className="flex flex-col gap-4">
          {dates.map((d) => {
            const when = new Date(`${d.date}T00:00:00`);
            const days = Math.round((when.getTime() - today.getTime()) / 86400000);
            return (
              <li key={d.id} className="flex gap-4">
                <div className="flex w-14 shrink-0 flex-col items-center rounded-xl bg-chip py-2 leading-none">
                  <span className="text-xs font-semibold text-muted">
                    {when.toLocaleDateString("en-IN", { month: "short" })}
                  </span>
                  <span className="mt-1 font-display text-2xl font-extrabold">{when.getDate()}</span>
                </div>
                <div className="min-w-0">
                  <p className="font-semibold leading-snug">{d.title}</p>
                  <p className="text-sm text-muted">{d.why}</p>
                  <p className="mt-1 text-xs font-semibold text-muted">
                    {kindLabel[d.kind]}, {days === 0 ? "today" : days === 1 ? "tomorrow" : `in ${days} days`}
                  </p>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}
