"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore, type ComponentType, type SVGProps } from "react";
import { isCollapsed, setCollapsed, subscribeSidebar } from "@/lib/sidebar";
import { ClipsIcon, CloseIcon, MenuIcon, PanelIcon, ReviewIcon, ThumbnailIcon, TodayIcon } from "./icons";
import { ThemeToggle } from "./ThemeToggle";

type NavItem = { href: string; label: string; icon: ComponentType<SVGProps<SVGSVGElement>> };

const links: NavItem[] = [
  { href: "/today", label: "Today", icon: TodayIcon },
  { href: "/review", label: "Review a draft", icon: ReviewIcon },
  { href: "/thumbnails", label: "Thumbnails", icon: ThumbnailIcon },
  { href: "/clips", label: "Clips", icon: ClipsIcon },
];

function initials(name: string) {
  return name
    .split(/\s+/)
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase() ?? "")
    .join("");
}

type Props = {
  userName?: string;
  authEnabled: boolean;
  isActive: (href: string) => boolean;
};

/**
 * The links, shared by the desktop sidebar and the phone menu.
 * `rail` = inside the desktop sidebar, so it shrinks to icons when collapsed.
 */
function NavLinks({
  isActive,
  rail,
  collapsed,
  onNavigate,
}: {
  isActive: (href: string) => boolean;
  rail: boolean;
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  return (
    <ul className="flex flex-col gap-1">
      {links.map(({ href, label, icon: Icon }) => {
        const active = isActive(href);
        return (
          <li key={href}>
            <Link
              href={href}
              onClick={onNavigate}
              aria-current={active ? "page" : undefined}
              title={rail && collapsed ? label : undefined}
              className={`flex min-h-11 items-center gap-3 rounded-xl px-3 transition-colors ${
                rail ? "collapsed:justify-center collapsed:px-0" : ""
              } ${active ? "bg-ink font-semibold text-canvas" : "text-muted hover:bg-chip hover:text-ink"}`}
            >
              <Icon className="shrink-0" />
              <span className={rail ? "collapsed:sr-only" : ""}>{label}</span>
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

function AccountLink({
  userName,
  authEnabled,
  active,
  rail,
  collapsed,
  onNavigate,
}: {
  userName?: string;
  authEnabled: boolean;
  active: boolean;
  rail: boolean;
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  // With sign-in off, this link shows the channel instead of a person.
  const name = userName ?? (authEnabled ? "Your account" : "Your channel");
  const hint = authEnabled ? "Account and settings" : "Channel and settings";
  return (
    <Link
      href="/account"
      onClick={onNavigate}
      aria-current={active ? "page" : undefined}
      title={rail && collapsed ? `${name}, ${hint.toLowerCase()}` : undefined}
      className={`flex items-center gap-3 rounded-xl p-2 transition-colors ${
        rail ? "collapsed:justify-center" : ""
      } ${active ? "bg-chip" : "hover:bg-chip"}`}
    >
      <span
        aria-hidden="true"
        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-marigold font-display text-sm font-extrabold text-on-marigold"
      >
        {userName ? initials(userName) : ""}
      </span>
      <span className={`min-w-0 ${rail ? "collapsed:sr-only" : ""}`}>
        <span className="block truncate font-semibold">{name}</span>
        <span className="block text-xs text-muted">{hint}</span>
      </span>
    </Link>
  );
}

function SidebarView({ userName, authEnabled, isActive }: Props) {
  const collapsed = useSyncExternalStore(subscribeSidebar, isCollapsed, () => false);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);

  function closeMenu() {
    setMenuOpen(false);
    menuButton.current?.focus();
  }

  // While the phone menu is open: focus it, stop the page behind scrolling, close on Escape.
  useEffect(() => {
    if (!menuOpen) return;
    closeButton.current?.focus();
    const { overflow } = document.body.style;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMenuOpen(false);
        menuButton.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = overflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const accountActive = isActive("/account");

  return (
    <>
      {/* Phones and small tablets: a top bar with a menu button. */}
      <header className="sticky top-0 z-30 flex items-center justify-between gap-4 border-b border-line bg-canvas/90 px-4 py-2.5 backdrop-blur md:hidden">
        <Link href="/today" className="font-display text-xl font-extrabold">
          CreatorPilot
        </Link>
        <button
          ref={menuButton}
          type="button"
          onClick={() => setMenuOpen(true)}
          aria-expanded={menuOpen}
          aria-controls="phone-menu"
          className="flex min-h-11 min-w-11 items-center justify-center rounded-xl hover:bg-chip"
        >
          <MenuIcon />
          <span className="sr-only">Open menu</span>
        </button>
      </header>

      {menuOpen && (
        <div className="fixed inset-0 z-40 md:hidden">
          <div aria-hidden="true" className="absolute inset-0 bg-black/45" onClick={closeMenu} />
          <div
            id="phone-menu"
            role="dialog"
            aria-modal="true"
            aria-label="Menu"
            className="absolute inset-y-0 left-0 flex w-[min(20rem,85vw)] flex-col gap-6 bg-surface p-4 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <span className="font-display text-xl font-extrabold">CreatorPilot</span>
              <button
                ref={closeButton}
                type="button"
                onClick={closeMenu}
                className="flex min-h-11 min-w-11 items-center justify-center rounded-xl hover:bg-chip"
              >
                <CloseIcon />
                <span className="sr-only">Close menu</span>
              </button>
            </div>
            <nav aria-label="Main">
              <NavLinks isActive={isActive} rail={false} collapsed={false} onNavigate={() => setMenuOpen(false)} />
            </nav>
            <div className="mt-auto flex flex-col gap-3">
              <ThemeToggle />
              <AccountLink
                userName={userName}
                authEnabled={authEnabled}
                active={accountActive}
                rail={false}
                collapsed={false}
                onNavigate={() => setMenuOpen(false)}
              />
            </div>
          </div>
        </div>
      )}

      {/* Desktop: a sidebar that folds into an icon rail. Width comes from CSS, so no jump on load. */}
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col gap-6 border-r border-line bg-surface/60 px-3 py-5 transition-[width] duration-200 md:flex collapsed:w-[76px]">
        <div className="flex items-center justify-between gap-2 px-1 collapsed:flex-col collapsed:px-0">
          <Link href="/today" className="flex items-center gap-2.5" title={collapsed ? "CreatorPilot" : undefined}>
            <span
              aria-hidden="true"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-ink font-display text-sm font-extrabold text-canvas"
            >
              CP
            </span>
            <span className="font-display text-xl font-extrabold collapsed:sr-only">CreatorPilot</span>
          </Link>
          <button
            type="button"
            onClick={() => setCollapsed(!collapsed)}
            aria-expanded={!collapsed}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="flex min-h-10 min-w-10 items-center justify-center rounded-xl text-muted hover:bg-chip hover:text-ink"
          >
            <PanelIcon />
          </button>
        </div>

        <nav aria-label="Main">
          <NavLinks isActive={isActive} rail collapsed={collapsed} />
        </nav>

        <div className="mt-auto flex flex-col gap-3 collapsed:items-center">
          <div className="px-1 collapsed:hidden">
            <ThemeToggle compact />
          </div>
          <div className="hidden collapsed:block">
            <ThemeToggle compact vertical />
          </div>
          <AccountLink
            userName={userName}
            authEnabled={authEnabled}
            active={accountActive}
            rail
            collapsed={collapsed}
          />
        </div>
      </aside>
    </>
  );
}

/** Highlights the current page. Reads the URL, so it renders at request time. */
export function Sidebar({ userName, authEnabled }: { userName?: string; authEnabled: boolean }) {
  const pathname = usePathname();
  return (
    <SidebarView
      userName={userName}
      authEnabled={authEnabled}
      // Idea pages open from Today, so Today stays highlighted there.
      isActive={(href) => pathname.startsWith(href) || (href === "/today" && pathname.startsWith("/ideas"))}
    />
  );
}

/** Same sidebar with nothing highlighted, shown for an instant while the real one loads. */
export function SidebarFallback({ authEnabled }: { authEnabled: boolean }) {
  return <SidebarView authEnabled={authEnabled} isActive={() => false} />;
}
