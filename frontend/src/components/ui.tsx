/**
 * Small building blocks shared by every screen.
 * Keep styling here so screens stay readable.
 */
import type { ReactNode } from "react";

type Variant = "primary" | "secondary" | "ghost" | "danger";

/** Class names for buttons and links that look like buttons. */
export function buttonClass(variant: Variant = "secondary", size: "md" | "lg" = "md") {
  const base =
    "inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50";
  const sizes = { md: "min-h-11 px-4", lg: "min-h-12 px-6" };
  const variants = {
    primary: "bg-marigold text-on-marigold hover:bg-marigold-hover",
    secondary: "border border-line bg-surface text-ink hover:bg-chip",
    ghost: "text-muted hover:bg-chip hover:text-ink",
    danger: "border border-line bg-surface text-bad hover:bg-bad-soft",
  };
  return `${base} ${sizes[size]} ${variants[variant]}`;
}

export function Card({
  children,
  className = "",
  as: Tag = "div",
}: {
  children: ReactNode;
  className?: string;
  as?: "div" | "section" | "article";
}) {
  return <Tag className={`rounded-2xl bg-surface p-6 ${className}`}>{children}</Tag>;
}

export function PageHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="font-display text-4xl font-extrabold leading-tight tracking-tight sm:text-[44px]">
          {title}
        </h1>
        {subtitle && <p className="mt-2 text-muted">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

export function Pill({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "highlight" | "good" | "warn" | "bad";
}) {
  const tones = {
    neutral: "bg-chip text-muted",
    highlight: "bg-marigold-soft text-marigold-ink",
    good: "bg-good-soft text-good",
    warn: "bg-warn-soft text-warn",
    bad: "bg-bad-soft text-bad",
  };
  return (
    <span className={`inline-block rounded-md px-2.5 py-0.5 text-[13px] font-semibold ${tones[tone]}`}>
      {children}
    </span>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h2 className="font-display text-xl font-extrabold">{children}</h2>;
}
