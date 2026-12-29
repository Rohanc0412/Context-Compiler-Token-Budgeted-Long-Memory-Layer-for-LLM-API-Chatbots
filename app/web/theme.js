"use strict";

// Run before the stylesheets load so a saved theme is used on the first paint.
(() => {
  const key = "context-compiler.theme";
  const system = matchMedia("(prefers-color-scheme: dark)");
  const root = document.documentElement;
  function readPreference() {
    try {
      const saved = localStorage.getItem(key);
      if (saved === "light" || saved === "dark") return saved;
    } catch {
      // Storage may be disabled. The switch still works for this page.
    }
  }
  let preference = readPreference();
  let restoreTransitions;

  function applyTheme() {
    const mode = preference ?? (system.matches ? "dark" : "light");
    const button = document.getElementById("theme");
    if (button && root.dataset.theme !== mode) {
      // Text and its background must switch on the same frame.
      root.classList.add("switching-theme");
      cancelAnimationFrame(restoreTransitions);
      restoreTransitions = requestAnimationFrame(() => {
        restoreTransitions = requestAnimationFrame(() => root.classList.remove("switching-theme"));
      });
    }
    root.dataset.theme = mode;
    if (button) {
      button.title = mode === "dark" ? "Switch to light mode" : "Switch to dark mode";
      button.setAttribute("aria-label", button.title);
    }
  }

  applyTheme();
  system.addEventListener("change", applyTheme);
  window.addEventListener("storage", (event) => {
    if (event.key !== key && event.key !== null) return;
    preference = readPreference();
    applyTheme();
  });
  document.addEventListener("DOMContentLoaded", () => {
    applyTheme();
    document.getElementById("theme").onclick = () => {
      preference = root.dataset.theme === "dark" ? "light" : "dark";
      applyTheme();
      try {
        localStorage.setItem(key, preference);
      } catch {
        // Keep the in-memory choice if persistence is unavailable.
      }
    };
  });
})();
