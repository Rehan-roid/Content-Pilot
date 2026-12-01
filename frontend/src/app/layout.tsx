import type { Metadata, Viewport } from "next";
// Fonts are self-hosted from npm packages, so they work offline and need no
// request to Google at build time.
import "@fontsource-variable/inter";
import "@fontsource-variable/bricolage-grotesque";
import { SIDEBAR_SCRIPT } from "@/lib/sidebar";
import { THEME_SCRIPT } from "@/lib/theme";
import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "CreatorPilot",
    template: "%s | CreatorPilot",
  },
  description: "A daily co-pilot that tells creators what to make, why, and what it could earn.",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f4f5f8" },
    { media: "(prefers-color-scheme: dark)", color: "#11141d" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // The script sets data-theme (and data-sidebar) before React loads, so the server's
    // HTML and the browser's differ on purpose; suppressHydrationWarning
    // tells React that's expected for this one element.
    <html lang="en" className="h-full antialiased" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT + SIDEBAR_SCRIPT }} />
      </head>
      <body className="min-h-full font-sans text-[15px] leading-normal">{children}</body>
    </html>
  );
}
