"use client";

import { useState } from "react";
import { buttonClass } from "./ui";

export function CopyButton({
  text,
  label = "Copy",
  variant = "ghost",
}: {
  text: string;
  label?: string;
  variant?: "primary" | "secondary" | "ghost";
}) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard can be blocked (e.g. no HTTPS); the text is still on screen to select.
    }
  }

  return (
    <button type="button" onClick={copy} className={buttonClass(variant)} aria-live="polite">
      {copied ? "Copied" : label}
    </button>
  );
}
