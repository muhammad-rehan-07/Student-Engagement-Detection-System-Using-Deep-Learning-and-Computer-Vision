/* ---------- Edit this block before presenting ---------- */
const SITE = {
  accuracy: null, // e.g. 87.5 (percent). Leave null to show "--".
  // Sample training curves + class counts: REPLACE with your real values.
  history: {
    accuracy: [0.41, 0.52, 0.6, 0.66, 0.71, 0.75, 0.78, 0.8],
    valAccuracy: [0.4, 0.49, 0.56, 0.61, 0.64, 0.67, 0.69, 0.7],
    loss: [1.3, 1.1, 0.95, 0.82, 0.7, 0.6, 0.52, 0.46],
    valLoss: [1.32, 1.15, 1.02, 0.94, 0.88, 0.85, 0.84, 0.83],
  },
  classCounts: [120, 480, 2400, 2100], // Very Low, Low, High, Very High
  team: [
    { name: "Student Name 1", role: "Model Development", id: "ID-0000001", photo: "" },
    { name: "Student Name 2", role: "Backend Engineer", id: "ID-0000002", photo: "" },
    { name: "Student Name 3", role: "Frontend Developer", id: "ID-0000003", photo: "" },
    { name: "Student Name 4", role: "Data Preprocessing", id: "ID-0000004", photo: "" },
  ],
  contact: {
    university: "Air University, Kharian, Pakistan",
    email: "muhammadrehan13.july@gmail.com",
    github: "https://github.com/muhammad-rehan-07/Student-Engagement-Detection-System-Using-Deep-Learning-and-Computer-Vision",
    linkedin: "https://www.linkedin.com/in/your-profile",
  },
};
/* ------------------------------------------------------- */

const LEVELS = {
  "Very Low Engagement": { short: "Very Low", color: "#e5484d" },
  "Low Engagement": { short: "Low", color: "#f59e0b" },
  "High Engagement": { short: "High", color: "#7ccf4a" },
  "Very High Engagement": { short: "Very High", color: "#15803d" },
};
const $ = (id) => document.getElementById(id);

/* theme */
const root = document.documentElement;
function setTheme(t) {
  root.dataset.theme = t;
  $("themeToggle").innerHTML = t === "dark" ? '<i class="fa-solid fa-sun"></i>' : '<i class="fa-solid fa-moon"></i>';
  try { localStorage.setItem("theme", t); } catch (e) {}
  drawCharts();
}
let saved = null;
try { saved = localStorage.getItem("theme"); } catch (e) {}
$("themeToggle").addEventListener("click", () => setTheme(root.dataset.theme === "dark" ? "light" : "dark"));

/* mobile menu */
$("menuBtn").addEventListener("click", () => $("navLinks").classList.toggle("open"));
$("navLinks").addEventListener("click", (e) => { if (e.target.tagName === "A") $("navLinks").classList.remove("open"); });

/* upload + predict */
let file = null;
const dz = $("dropzone"), input = $("fileInput");
const show = (id) => ["resIdle", "resLoading", "resDone"].forEach((x) => ($(x).hidden = x !== id));

function showError(msg) { $("errorMsg").textContent = msg; $("errorMsg").hidden = !msg; }

function setFile(f) {
  showError("");
  if (!f) return;
  const okType = ["image/jpeg", "image/png"].includes(f.type) || /\.(jpe?g|png)$/i.test(f.name);
  if (!okType) return showError("Unsupported format. Use JPG, JPEG or PNG.");
  if (f.size > 8 * 1024 * 1024) return showError("Image is larger than 8 MB.");
  file = f;
  const url = URL.createObjectURL(f);
  $("preview").src = url; $("preview").hidden = false; $("dzEmpty").hidden = true;
  $("analyzeBtn").disabled = false; $("resetBtn").hidden = false;
  show("resIdle");
}
function reset() {
  file = null; input.value = "";
  $("preview").hidden = true; $("dzEmpty").hidden = false;
  $("analyzeBtn").disabled = true; $("resetBtn").hidden = true;
  showError(""); show("resIdle");
}
input.addEventListener("change", () => setFile(input.files[0]));
$("resetBtn").addEventListener("click", (e) => { e.preventDefault(); reset(); });
$("heroUpload").addEventListener("click", () => setTimeout(() => input.click(), 700));
dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

$("analyzeBtn").addEventListener("click", async () => {
  if (!file) return;
  showError(""); show("resLoading"); $("analyzeBtn").disabled = true;
  const fd = new FormData(); fd.append("image", file);
  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");
    renderResult(data);
  } catch (err) {
    show("resIdle");
    showError(err.message || "Could not reach the server. Make sure the Flask app is running.");
  } finally {
    $("analyzeBtn").disabled = false;
  }
});

function renderResult(d) {
  const lv = LEVELS[d.prediction] || { short: d.prediction, color: "#3d6bff" };
  const box = $("resDone");
  box.style.setProperty("--lvl", lv.color);
  $("resLevel").textContent = lv.short;
  $("resConf").textContent = d.confidence + "%";
  $("faceNote").hidden = d.face_detected !== false;
  $("probs").innerHTML = Object.entries(d.probabilities || {}).map(([k, v]) =>
    `<div class="prob"><span>${LEVELS[k] ? LEVELS[k].short : k}</span><span class="bar"><i style="width:${v}%;background:${LEVELS[k] ? LEVELS[k].color : "#3d6bff"}"></i></span><b>${v}%</b></div>`).join("");
  $("meterFill").style.width = "0";
  $("gauge").style.setProperty("--pct", 0); $("gaugeTxt").textContent = "0%";
  show("resDone");
  animateGauge(d.confidence);
  requestAnimationFrame(() => requestAnimationFrame(() => ($("meterFill").style.width = d.confidence + "%")));
}

function animateGauge(target) {
  const t0 = performance.now(), dur = 1000;
  (function tick(now) {
    const k = Math.min((now - t0) / dur, 1), v = target * (1 - Math.pow(1 - k, 3));
    $("gauge").style.setProperty("--pct", v.toFixed(1));
    $("gaugeTxt").textContent = Math.round(v) + "%";
    if (k < 1) requestAnimationFrame(tick); else $("gaugeTxt").textContent = target + "%";
  })(t0);
}

/* stats + charts */
$("statAcc").textContent = SITE.accuracy == null ? "--" : SITE.accuracy + "%";
let charts = [];
function drawCharts() {
  if (typeof Chart === "undefined") return;
  charts.forEach((c) => c.destroy()); charts = [];
  const dark = root.dataset.theme === "dark";
  const txt = dark ? "#a2a8d6" : "#5b6188", grid = dark ? "rgba(140,150,255,.15)" : "rgba(80,90,200,.12)";
  const epochs = SITE.history.accuracy.map((_, i) => i + 1);
  const base = { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: txt, boxWidth: 12 } } },
    scales: { x: { ticks: { color: txt }, grid: { color: grid } }, y: { ticks: { color: txt }, grid: { color: grid } } } };
  const line = (label, data, color) => ({ label, data, borderColor: color, backgroundColor: color + "22", tension: .4, fill: true, pointRadius: 2 });
  charts.push(new Chart($("chartAcc"), { type: "line", data: { labels: epochs, datasets: [line("Train", SITE.history.accuracy, "#3d6bff"), line("Validation", SITE.history.valAccuracy, "#8b4dff")] }, options: base }));
  charts.push(new Chart($("chartLoss"), { type: "line", data: { labels: epochs, datasets: [line("Train", SITE.history.loss, "#3d6bff"), line("Validation", SITE.history.valLoss, "#8b4dff")] }, options: base }));
  charts.push(new Chart($("chartDist"), { type: "doughnut",
    data: { labels: ["Very Low", "Low", "High", "Very High"], datasets: [{ data: SITE.classCounts, backgroundColor: ["#e5484d", "#f59e0b", "#7ccf4a", "#15803d"], borderWidth: 0 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: "62%", plugins: { legend: { position: "bottom", labels: { color: txt, boxWidth: 12 } } } } }));
}

/* team + contact */
const initials = (n) => n.split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
$("teamGrid").innerHTML = SITE.team.map((m) => `
  <article class="card glass member">
    <div class="avatar">${m.photo ? `<img src="${esc(m.photo)}" alt="${esc(m.name)}">` : initials(m.name)}</div>
    <h3>${esc(m.name)}</h3><p class="role">${esc(m.role)}</p><p class="sid">Student ID: ${esc(m.id)}</p>
  </article>`).join("");
const C = SITE.contact;
$("contactGrid").innerHTML = [
  ["fa-building-columns", "University", `<p>${esc(C.university)}</p>`],
  ["fa-envelope", "Email", `<a href="mailto:${esc(C.email)}">${esc(C.email)}</a>`],
  ["fa-brands fa-github", "GitHub Repository", `<a href="${esc(C.github)}" target="_blank" rel="noopener">View repository</a>`],
  ["fa-brands fa-linkedin", "LinkedIn", `<a href="${esc(C.linkedin)}" target="_blank" rel="noopener">View profile</a>`],
].map(([ic, t, body]) => `<article class="card glass contact-card"><div class="ico"><i class="${ic.includes("fa-brands") ? ic : "fa-solid " + ic}"></i></div><h3>${t}</h3>${body}</article>`).join("");

/* reveal on scroll (section heads and card grids only) */
document.querySelectorAll(".section-head, .grid, .steps, .tech-grid, .predict-grid").forEach((el) => el.classList.add("reveal"));
const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .12 });
document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

setTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
