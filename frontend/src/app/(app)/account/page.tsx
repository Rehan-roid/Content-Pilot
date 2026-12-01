import type { Metadata } from "next";
import Link from "next/link";
import { PreferencesForm } from "@/components/PreferencesForm";
import { SignOutButton } from "@/components/SignOutButton";
import { EmptyState } from "@/components/states";
import { Card, PageHeader, Pill, SectionTitle, buttonClass } from "@/components/ui";
import { getAccount } from "@/lib/api";
import { AUTH_ENABLED } from "@/lib/config";
import { formatCount } from "@/lib/format";
import { requireSession } from "@/lib/session";
import type { UsageItem } from "@/lib/types";

export const metadata: Metadata = { title: AUTH_ENABLED ? "Account" : "Settings" };

function formatDate(iso: string) {
  return new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "long", year: "numeric" }).format(new Date(iso));
}

function UsageRow({ item }: { item: UsageItem }) {
  const ratio = item.limit ? Math.min(1, item.used / item.limit) : 0;
  const full = item.limit !== null && item.used >= item.limit;
  const fill = full ? "bg-bad" : ratio >= 0.8 ? "bg-marigold" : "bg-ink";
  return (
    <li>
      <div className="mb-1.5 flex items-baseline justify-between gap-3">
        <span className="font-semibold">{item.label}</span>
        <span className="tabular-nums text-muted">
          {item.limit === null ? `${item.used} used` : `${item.used} of ${item.limit}`}
        </span>
      </div>
      {item.limit !== null && (
        <div
          className="h-2 rounded-full bg-track"
          role="meter"
          aria-label={item.label}
          aria-valuemin={0}
          aria-valuemax={item.limit}
          aria-valuenow={item.used}
        >
          <div className={`h-full rounded-full ${fill}`} style={{ width: `${ratio * 100}%` }} />
        </div>
      )}
      {full && <p className="mt-1.5 text-sm text-bad">Limit reached for this month.</p>}
    </li>
  );
}

export default async function AccountPage() {
  const token = await requireSession();
  const { user, channel, preferences, usage } = await getAccount(token);

  return (
    <div className="flex flex-col gap-7">
      <PageHeader
        title={AUTH_ENABLED ? "Account" : "Settings"}
        subtitle={
          AUTH_ENABLED ? "Your details, channel, preferences and usage." : "Your channel, preferences and usage."
        }
      />

      <div className={`grid items-stretch gap-5 lg:grid-cols-2 ${AUTH_ENABLED ? "2xl:grid-cols-3" : ""}`}>
        {/* Profile only makes sense once people sign in. */}
        {AUTH_ENABLED && (
          <Card as="section" className="flex flex-col gap-5">
            <SectionTitle>Profile</SectionTitle>
            <div className="flex items-center gap-4">
              <span
                aria-hidden="true"
                className="flex h-16 w-16 shrink-0 items-center justify-center rounded-full bg-marigold font-display text-2xl font-extrabold text-on-marigold"
              >
                {user.name
                  .split(/\s+/)
                  .slice(0, 2)
                  .map((w) => w[0]?.toUpperCase())
                  .join("")}
              </span>
              <div className="min-w-0">
                <p className="truncate font-display text-xl font-extrabold">{user.name}</p>
                <p className="truncate text-muted">{user.email}</p>
              </div>
            </div>
            <dl className="grid grid-cols-2 gap-4 text-sm">
              <div>
                <dt className="text-muted">Plan</dt>
                <dd className="mt-1">
                  <Pill tone={user.plan === "pro" ? "highlight" : "neutral"}>
                    {user.plan === "pro" ? "Pro" : "Free"}
                  </Pill>
                </dd>
              </div>
              <div>
                <dt className="text-muted">Member since</dt>
                <dd className="mt-1 font-semibold">{formatDate(user.created_at)}</dd>
              </div>
            </dl>
          </Card>
        )}

        <Card as="section" className="flex flex-col gap-5">
          <SectionTitle>Channel</SectionTitle>
          {channel ? (
            <>
              <div>
                <p className="font-display text-xl font-extrabold">{channel.name}</p>
                <p className="text-muted">{channel.handle}</p>
              </div>
              <dl className="grid grid-cols-3 gap-4 text-sm">
                <div>
                  <dt className="text-muted">Subscribers</dt>
                  <dd className="mt-1 font-semibold">{formatCount(channel.subscribers)}</dd>
                </div>
                <div>
                  <dt className="text-muted">Language</dt>
                  <dd className="mt-1 font-semibold">{channel.language}</dd>
                </div>
                <div>
                  <dt className="text-muted">Analytics</dt>
                  <dd className="mt-1">
                    <Pill tone={channel.analytics_connected ? "good" : "neutral"}>
                      {channel.analytics_connected ? "Connected" : "Not connected"}
                    </Pill>
                  </dd>
                </div>
              </dl>
              <div className="mt-auto flex flex-wrap gap-3">
                {!channel.analytics_connected && (
                  <button type="button" disabled className={buttonClass("secondary")} title="Coming soon">
                    Connect YouTube Analytics
                  </button>
                )}
                <Link href="/" className={buttonClass("ghost")}>
                  Change channel
                </Link>
              </div>
            </>
          ) : (
            <EmptyState title="No channel connected">
              <Link href="/" className="font-semibold text-ink underline">
                Connect your channel
              </Link>{" "}
              to get daily ideas.
            </EmptyState>
          )}
        </Card>

        <Card as="section" className={AUTH_ENABLED ? "lg:col-span-2 2xl:col-span-1" : ""}>
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <SectionTitle>Usage this month</SectionTitle>
            <p className="text-sm text-muted">Resets on {formatDate(usage.resets_at)}</p>
          </div>
          <ul className="mt-5 grid gap-x-10 gap-y-5 sm:grid-cols-2">
            {usage.items.map((item) => (
              <UsageRow key={item.key} item={item} />
            ))}
          </ul>
        </Card>
      </div>

      <Card as="section">
        <SectionTitle>Personalization</SectionTitle>
        <p className="mb-6 mt-1 text-sm text-muted">These shape which ideas you see and how they’re ranked.</p>
        <PreferencesForm prefs={preferences} />
      </Card>


      {AUTH_ENABLED && (
        <Card as="section" className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <SectionTitle>Sign out</SectionTitle>
            <p className="mt-1 text-sm text-muted">You’ll need to sign in again to see your ideas on this device.</p>
          </div>
          <SignOutButton />
        </Card>
      )}
    </div>
  );
}
