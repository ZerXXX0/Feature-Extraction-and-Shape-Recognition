(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("pcd_theme");
  if (saved === "light" || saved === "dark") {
    root.setAttribute("data-theme", saved);
  }

  function updateThemeLabel() {
    const btn = document.getElementById("themeToggle");
    if (!btn) return;
    const current = root.getAttribute("data-theme");
    btn.textContent = current === "dark" ? "Light mode" : current === "light" ? "Dark mode" : "Toggle theme";
  }

  document.addEventListener("DOMContentLoaded", function () {
    const btn = document.getElementById("themeToggle");
    if (btn) {
      btn.addEventListener("click", function () {
        const cur = root.getAttribute("data-theme");
        let next = "dark";
        if (cur === "dark") next = "light";
        else if (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches) next = "light";
        root.setAttribute("data-theme", next);
        localStorage.setItem("pcd_theme", next);
        updateThemeLabel();
      });
      updateThemeLabel();
    }
  });
})();
