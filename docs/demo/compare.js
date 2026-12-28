/* "Real or simulated?": a held-out sweep. Left of the line is the real image, right of it what a renderer makes of the same pose.
   All pictures of a moment are tiles of one video frame (scripts/export_comparison.py), so they stay in step. */
const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const HERE = "demo/data/compare/";
const TONE = { "nearest recorded picture": "rgb(255 255 255 / 0.62)", "CUT, old calibration": "var(--other)" };
const SVG = "http://www.w3.org/2000/svg";

const root = $("compare");
const view = $("cmpView");
const canvas = view.querySelector("canvas");
const ctx = canvas.getContext("2d");
const line = $("cmpLine");
const curve = $("cmpCurve");
const rows = [...$("cmpList").children];

const video = Object.assign(document.createElement("video"), { muted: true, loop: true, playsInline: true, preload: "auto" });
video.setAttribute("aria-hidden", "true");
view.append(video);

let data, sweep, name;
let at = 0.5; // where the line stands, 0 left, 1 right
let image = -1; // the image that is shown
let wanted = false; // should it play when it can be seen?
let seen = false;

/* ---- the picture */
function fan(k) {
  const { apex, radii, opening_deg } = data.fan;
  const [mid, half] = [Math.PI / 2, (opening_deg * Math.PI) / 360];
  ctx.beginPath();
  ctx.arc(apex[0] * k, apex[1] * k, radii[1] * k, mid - half, mid + half);
  ctx.arc(apex[0] * k, apex[1] * k, radii[0] * k, mid + half, mid - half, true);
  ctx.closePath();
}
function part(which, from, to) {
  const [w, h] = data.tile;
  const n = data.names.indexOf(which);
  const [x, y] = [(n % data.columns) * w, Math.floor(n / data.columns) * h];
  const k = canvas.width / w;
  if (to > from) ctx.drawImage(video, x + from * w, y, (to - from) * w, h, from * w * k, 0, (to - from) * w * k, h * k);
}
function draw() {
  if (!data || video.readyState < 2) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  fan(canvas.width / data.tile[0]);
  ctx.clip();
  part("real", 0, at);
  part(name, at, 1);
  ctx.restore();
  const now = Math.min(data.sweeps[sweep].frames.length - 1, Math.floor(video.currentTime * data.fps + 0.02));
  if (now !== image) {
    image = now;
    playhead();
  }
}
function tick() {
  if (video.paused) return;
  draw();
  requestAnimationFrame(tick);
}
video.addEventListener("play", () => {
  $("cmpPlay").classList.add("is-on");
  $("cmpPlay").setAttribute("aria-label", "Pause");
  tick();
});
video.addEventListener("pause", () => {
  $("cmpPlay").classList.remove("is-on");
  $("cmpPlay").setAttribute("aria-label", "Play the sweep");
});
video.addEventListener("seeked", draw);
video.addEventListener("loadeddata", () => {
  view.classList.add("is-ready");
  image = -1;
  draw();
  if (wanted && seen) video.play().catch(() => {});
});
const play = (on) => {
  wanted = on;
  if (on) video.play().catch(() => {});
  else video.pause();
};
$("cmpPlay").onclick = () => play(video.paused);

/* ---- the line between the two halves */
function put(x) {
  at = Math.max(0, Math.min(1, x));
  view.style.setProperty("--at", `${at * 100}%`);
  line.setAttribute("aria-valuenow", Math.round(at * 100));
  if (video.paused) draw();
}
const pull = (e) => {
  const box = view.getBoundingClientRect();
  put((e.clientX - box.left) / box.width);
};
view.addEventListener("pointerdown", (e) => {
  view.setPointerCapture(e.pointerId);
  view.classList.add("is-pulled");
  opening = false;
  pull(e);
});
view.addEventListener("pointermove", (e) => view.hasPointerCapture(e.pointerId) && pull(e));
line.addEventListener("keydown", (e) => {
  const by = { ArrowLeft: -0.02, ArrowRight: 0.02, Home: -1, End: 1 }[e.key];
  if (!by) return;
  e.preventDefault();
  opening = false;
  put(at + by);
});
let opening = !still; // once, the line comes in from the right, which shows that it moves
function comeIn(start) {
  const go = (now) => {
    if (!opening) return;
    const t = Math.min(1, (now - start) / 1500);
    put(1 - 0.5 * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(go);
    else opening = false;
  };
  requestAnimationFrame(go);
}

/* ---- the score of every image of the sweep, which is also the way through it */
const SIZE = [600, 84];
const [LOW, HIGH] = [-0.35, 1];
const Y = (v) => (1 - (Math.max(LOW, Math.min(HIGH, v)) - LOW) / (HIGH - LOW)) * SIZE[1];
const X = (i, n) => ((i + 0.5) / n) * SIZE[0];
const shape = (tag, attributes) => {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
};
function plot() {
  const score = data.sweeps[sweep].score[name];
  const svg = curve.querySelector("svg");
  svg.replaceChildren(shape("path", { class: "zero", d: `M0 ${Y(0)}H${SIZE[0]}` }));
  curve.classList.toggle("is-empty", !score);
  if (score) {
    const path = score.map((v, i) => `${i ? "L" : "M"}${X(i, score.length).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
    svg.append(shape("path", { class: "under", d: `${path}V${Y(0)}H${X(0, score.length)}Z` }), shape("path", { class: "score", d: path }));
  }
  playhead();
}
function playhead() {
  const { frames, score, of } = data.sweeps[sweep];
  const i = Math.max(0, image);
  const value = score[name]?.[i];
  curve.style.setProperty("--x", `${((i + 0.5) / frames.length) * 100}%`);
  curve.style.setProperty("--y", `${(Y(value ?? LOW) / SIZE[1]) * 100}%`);
  curve.setAttribute("aria-valuemax", frames.length);
  curve.setAttribute("aria-valuenow", i + 1);
  $("cmpNow").textContent = value === undefined ? "–" : value.toFixed(2).replace("-", "−");
  $("cmpWhere").textContent = `image ${Math.round((i / Math.max(1, frames.length - 1)) * (of - 1)) + 1} of ${of}`;
}
const go = (i) => {
  const n = data.sweeps[sweep].frames.length;
  play(false);
  video.currentTime = (Math.max(0, Math.min(n - 1, i)) + 0.5) / data.fps;
};
const through = (e) => {
  const box = curve.getBoundingClientRect();
  go(Math.floor(((e.clientX - box.left) / box.width) * data.sweeps[sweep].frames.length));
};
curve.addEventListener("pointerdown", (e) => {
  curve.setPointerCapture(e.pointerId);
  through(e);
});
curve.addEventListener("pointermove", (e) => curve.hasPointerCapture(e.pointerId) && through(e));
curve.addEventListener("keydown", (e) => {
  const by = { ArrowLeft: -1, ArrowRight: 1, PageUp: -8, PageDown: 8 }[e.key];
  if (!by) return;
  e.preventDefault();
  go(image + by);
});

/* ---- the choices */
function choose(which) {
  name = which;
  const row = rows.find((r) => r.dataset.name === name);
  rows.forEach((r) => r.setAttribute("aria-checked", r === row));
  root.style.setProperty("--c", TONE[name] ?? "var(--ours)");
  $("cmpMade").textContent = row.dataset.tag ?? row.querySelector("b").textContent;
  $("cmpNote").textContent = row.dataset.note ?? "same pose";
  plot();
  if (video.paused) draw();
}
rows.forEach((r) => (r.onclick = () => choose(r.dataset.name)));
function pick(which) {
  sweep = which;
  image = -1;
  [...$("cmpSweep").children].forEach((b) => {
    b.classList.toggle("is-on", b.dataset.sweep === sweep);
    b.setAttribute("aria-pressed", b.dataset.sweep === sweep);
  });
  plot();
  fetched(which).then((src) => sweep === which && (video.src = src));
}
/* a sweep is fetched as a whole (about 2 MB), so that any image of it is there at once */
const films = {};
const fetched = (which) => (films[which] ??= fetch(`${HERE}${which}.mp4`).then(async (r) => URL.createObjectURL(await r.blob())));

async function begin() {
  data = await (await fetch(`${HERE}compare.json`)).json();
  [canvas.width, canvas.height] = data.tile.map((v) => 2 * v);
  $("cmpSweep").replaceChildren(
    ...Object.keys(data.sweeps).map((s) => {
      const button = Object.assign(document.createElement("button"), { type: "button", textContent: s.replace("scan", "") });
      button.dataset.sweep = s;
      button.setAttribute("aria-label", `Sweep ${s.replace("scan", "")}`);
      button.onclick = () => pick(s);
      return button;
    }),
  );
  for (const r of rows) {
    const mean = data.all[r.dataset.name];
    r.style.setProperty("--tone", TONE[r.dataset.name] ?? "var(--ours)");
    r.style.setProperty("--v", mean === undefined ? 0 : Math.max(0, mean * 100));
    r.querySelector("em").textContent = mean === undefined ? "" : mean.toFixed(2);
  }
  sweep = "scan11";
  name = "physics-refined";
  pick(sweep);
  choose(name);
  wanted = !still;
}
new IntersectionObserver(
  async ([e], watch) => {
    if (!e.isIntersecting) return;
    watch.disconnect();
    await begin();
    new IntersectionObserver(
      ([now]) => {
        seen = now.isIntersecting;
        if (seen && opening && view.dataset.opened !== "yes") {
          view.dataset.opened = "yes";
          comeIn(performance.now());
        }
        if (!seen) video.pause();
        else if (wanted && video.readyState >= 2) video.play().catch(() => {});
      },
      { threshold: 0.35 },
    ).observe(view);
  },
  { rootMargin: "700px" },
).observe(root);
put(at);
