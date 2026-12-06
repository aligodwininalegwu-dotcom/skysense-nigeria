"use strict";

// Light / dark theme
document.getElementById("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
  document.dispatchEvent(new Event("themechange"));
});

// Background rain whose strength follows the predicted chance of rain
window.sky = (() => {
  const canvas = document.getElementById("rain");
  const ctx = canvas.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let drops = [], running = false;

  const resize = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  addEventListener("resize", resize);
  resize();

  function frame() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!drops.length) { running = false; return; }
    ctx.strokeStyle = document.documentElement.dataset.theme === "light" ? "rgba(29,78,216,.22)" : "rgba(147,197,253,.28)";
    ctx.beginPath();
    for (const d of drops) {
      ctx.moveTo(d.x, d.y);
      ctx.lineTo(d.x - 2, d.y + d.len);
      d.y += d.speed; d.x -= d.speed * 0.15;
      if (d.y > canvas.height) { d.y = -d.len; d.x = Math.random() * (canvas.width + 200); }
    }
    ctx.stroke();
    requestAnimationFrame(frame);
  }

  return {
    rain(percent) {
      const count = still || percent < 35 ? 0 : Math.round(percent * 1.4);
      drops = Array.from({ length: count }, () => ({
        x: Math.random() * (canvas.width + 200), y: Math.random() * canvas.height,
        len: 10 + Math.random() * 14, speed: 7 + Math.random() * 7,
      }));
      if (!running) { running = true; requestAnimationFrame(frame); }
    },
  };
})();

// Follow a running administrator task
const status = document.getElementById("status");
if (status && status.dataset.running === "yes") {
  const timer = setInterval(async () => {
    try {
      const response = await fetch(status.dataset.url);
      const state = await response.json();
      status.textContent = state.message;
      if (!state.running) { clearInterval(timer); setTimeout(() => location.assign("/admin"), 1200); }
    } catch { status.textContent = "Waiting for the server…"; }
  }, 1500);
}

// The online server can take a moment, so a form marked "once" ignores further presses.
document.querySelectorAll("form[data-once]").forEach((form) => {
  const button = form.querySelector("button[type=submit]"), label = button.textContent.trim();
  form.addEventListener("submit", (event) => {
    if (button.disabled) { event.preventDefault(); return; }
    button.disabled = true;
    button.firstElementChild.textContent = "Signing in…";
  });
  addEventListener("pageshow", () => { button.disabled = false; button.firstElementChild.textContent = label; });
});
