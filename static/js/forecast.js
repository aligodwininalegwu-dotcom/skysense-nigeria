"use strict";

const $ = (id) => document.getElementById(id);
const form = $("picker"), button = form.querySelector("button");
let data = null, shown = 0, charts = [], request = 0;

const nice = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });
const short = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const value = (v, unit) => (v === null ? "not available" : `${v} ${unit}`);

function count(element, target, decimals) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || document.hidden) {
    element.textContent = target.toFixed(decimals); return;
  }
  const start = performance.now();
  const step = (now) => {
    const t = Math.min((now - start) / 900, 1);
    element.textContent = (target * (1 - Math.pow(1 - t, 3))).toFixed(decimals);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function showComparison(day) {
  const real = day.forecast;
  $("compare").hidden = !real;
  if (!real) return;
  const rows = [["Day high", day.high, real.high, "°C", 1], ["Average", day.temperature, real.temperature, "°C", 1],
    ["Night low", day.low, real.low, "°C", 1], ["Chance of rain", day.rain_probability, real.rain_chance, "%", 0]];
  $("compare-rows").replaceChildren(...rows.map(([label, ours, theirs, unit, places]) => {
    const row = document.createElement("tr");
    const text = (v) => (v === null ? "not available" : `${v.toFixed(places)}${unit === "%" ? "%" : " °C"}`);
    const gap = theirs === null ? "–" : `${Math.abs(ours - theirs).toFixed(places)}${unit === "%" ? " points" : " °C"}`;
    [label, text(ours), text(theirs), gap].forEach((value, i) => {
      const cell = document.createElement(i ? "td" : "th");
      if (!i) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    });
    return row;
  }));
}

function showDay(index) {
  shown = index;
  const day = data.days[index];
  $("when").textContent = `Prediction for ${nice(day.date)}`;
  count($("temperature"), day.temperature, 1);
  count($("chance"), day.rain_probability, 0);
  $("high").textContent = day.high.toFixed(1);
  $("low").textContent = day.low.toFixed(1);
  showComparison(day);
  $("arc").style.strokeDashoffset = 100 - day.rain_probability;
  $("verdict").textContent = day.rain_expected ? "☔ Rain is likely" : "☀️ Rain is unlikely";
  $("note").textContent = (day.provisional
    ? "Tomorrow’s prediction uses today’s weather, which is still partly estimated until the day ends. "
    : "Today’s prediction uses completed days only. ")
    + `Models: ${data.models.temperature} for temperature, ${data.models.rain} for rain (${data.models.accuracy}% accurate on test data). Rain means at least 1 mm in the day.`;
  document.querySelectorAll("[data-day]").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.day === index)));
  window.sky.rain(day.rain_probability);
}

function drawCharts() {
  charts.forEach((c) => c.destroy());
  charts = [];
  if (!window.Chart || !data) return;
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const h = data.history, labels = h.dates.map(short);
  const options = (legend) => ({
    responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
    plugins: { legend: { display: legend, labels: { color: color("--muted"), usePointStyle: true } } },
    scales: {
      x: { ticks: { color: color("--muted"), maxRotation: 0, autoSkipPadding: 12 }, grid: { display: false } },
      y: { ticks: { color: color("--muted") }, grid: { color: color("--line") } },
    },
  });
  const line = (label, key, c) => ({ label, data: h[key], borderColor: c, backgroundColor: c, tension: 0.35, pointRadius: 2, borderWidth: 2.5 });
  charts.push(new Chart($("temp-chart"), { type: "line", options: options(true), data: { labels, datasets: [
    line("High", "temp_max", color("--warm")), line("Average", "temp_mean", color("--accent")), line("Low", "temp_min", color("--accent2")),
  ] } }));
  const rainOptions = options(false);
  rainOptions.scales.y.beginAtZero = true;
  rainOptions.scales.y.suggestedMax = 5;
  charts.push(new Chart($("rain-chart"), { type: "bar", options: rainOptions, data: { labels, datasets: [
    { label: "Rainfall (mm)", data: h.rainfall, backgroundColor: color("--accent2"), borderRadius: 6 },
  ] } }));
}

function render() {
  $("place").textContent = data.location.name;
  $("mae").textContent = data.models.mae;
  const o = data.observed;
  $("observed-date").textContent = nice(o.date);
  $("o-range").textContent = `${o.temp_max ?? "–"}° / ${o.temp_min ?? "–"}°`;
  $("o-rain").textContent = value(o.rainfall, "mm");
  $("o-humidity").textContent = value(o.humidity, "%");
  $("o-wind").textContent = value(o.wind_speed, "km/h");
  $("o-pressure").textContent = value(o.pressure, "hPa");
  $("o-cloud").textContent = value(o.cloud_cover, "%");
  $("result").hidden = false;
  showDay(shown);
  drawCharts();
}

// The online server shares its address with many other sites, so the weather service sometimes
// refuses it. The visitor's browser then collects the same data and passes it to the model.
async function requestForecast(location) {
  let response = await fetch(`/api/forecast?location_id=${encodeURIComponent(location)}`);
  let body = await response.json();
  if (!response.ok && body.fallback) {
    const weather = await fetch(body.fallback).catch(() => null);
    if (weather && weather.ok) {
      response = await fetch("/api/forecast", { method: "POST", body: new URLSearchParams({
        location_id: location, csrf: form.dataset.csrf, weather: await weather.text() }) });
      body = await response.json();
    }
  }
  if (!response.ok) throw new Error(body.error || "The prediction could not be made.");
  return body;
}

async function load() {
  const id = ++request;
  $("error").hidden = true; $("result").hidden = true; $("loading").hidden = false;
  button.disabled = true;
  window.sky.rain(0);
  try {
    const body = await requestForecast($("location").value);
    if (id !== request) return;
    data = body; shown = 0; render();
  } catch (error) {
    $("error").textContent = error instanceof TypeError || error instanceof SyntaxError
      ? "The server could not be reached. Please try again." : error.message;
    $("error").hidden = false;
  } finally {
    $("loading").hidden = true;
    button.disabled = false;
  }
}

form.addEventListener("submit", (event) => { event.preventDefault(); load(); });
document.querySelectorAll("[data-day]").forEach((b) => b.addEventListener("click", () => showDay(+b.dataset.day)));
document.addEventListener("themechange", () => data && drawCharts());
load();
