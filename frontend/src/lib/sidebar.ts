/**
 * Desktop sidebar: expanded or collapsed to an icon rail.
 *
 * Works like the theme: the choice is in localStorage, a tiny script in
 * <head> sets <html data-sidebar="collapsed"> before the first paint, and
 * CSS (the `collapsed:` Tailwind variant in globals.css) does the layout.
 * So the page never jumps from wide to narrow on load.
 */
const KEY = "cp-sidebar";

export const SIDEBAR_SCRIPT = `(function(){try{if(localStorage.getItem("${KEY}")==="collapsed")document.documentElement.dataset.sidebar="collapsed";}catch(e){}})();`;

const listeners = new Set<() => void>();

export function isCollapsed() {
  return document.documentElement.dataset.sidebar === "collapsed";
}

export function setCollapsed(collapsed: boolean) {
  const root = document.documentElement;
  if (collapsed) root.dataset.sidebar = "collapsed";
  else delete root.dataset.sidebar;
  try {
    localStorage.setItem(KEY, collapsed ? "collapsed" : "expanded");
  } catch {
    // Storage blocked: still works for this visit.
  }
  listeners.forEach((l) => l());
}

export function subscribeSidebar(onChange: () => void) {
  listeners.add(onChange);
  return () => {
    listeners.delete(onChange);
  };
}
