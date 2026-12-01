import type { ReactNode } from "react";
import { CheckIcon } from "./icons";

/** A side panel explaining what a tool gives back. Fills the space beside forms on wide screens. */
export function GuidePanel({
  title,
  items,
  footer,
}: {
  title: string;
  items: { title: string; text: string }[];
  footer?: ReactNode;
}) {
  return (
    <aside className="rounded-2xl border border-line p-6 xl:sticky xl:top-8">
      <h2 className="font-display text-xl font-extrabold">{title}</h2>
      <ul className="mt-5 flex flex-col gap-4">
        {items.map((item) => (
          <li key={item.title} className="flex gap-3">
            <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-marigold-soft text-marigold-ink">
              <CheckIcon width={16} height={16} strokeWidth={2.4} />
            </span>
            <span>
              <span className="block font-semibold">{item.title}</span>
              <span className="block text-sm text-muted">{item.text}</span>
            </span>
          </li>
        ))}
      </ul>
      {footer && <div className="mt-6 rounded-xl bg-chip p-4 text-sm text-muted">{footer}</div>}
    </aside>
  );
}
