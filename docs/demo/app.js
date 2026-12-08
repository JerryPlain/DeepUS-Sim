// The demo page: a 3D phantom with a probe you can place and tilt, and the
// ultrasound simulated live from the CBCT plane it cuts (sim.js).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DEFAULT_PARAMS, Simulator, loadData } from "./sim.js";

const $ = (s) => document.querySelector(s);
const deg = Math.PI / 180;

const { meta, volume, surface } = await loadData("demo/data");
const sim = new Simulator(volume, meta.fan);
const liverId = Number(Object.keys(meta.volume.label_names).find((k) => meta.volume.label_names[k] === "liver") || 0);
const frames = meta.sweeps.flatMap((s, si) => s.frames.map((f) => ({ ...f, sweep: si })));
document.body.classList.toggle("has-frames", frames.length > 0);
document.body.classList.toggle("standin", !!meta.standin);

const state = {
  pos: null, // probe face centre (CBCT mm)
  base: null, // Matrix4 rotation the tilts are applied to
  spin: 0,
  across: 0,
  along: 0,
  params: { ...DEFAULT_PARAMS },
  stage: "bmode",
  outline: false,
  frame: null, // the recorded frame the probe sits on, if any
};

// ------------------------------------------------------------------ images
function canvas(id) {
  const c = $(id);
  c.width = sim.W;
  c.height = sim.H;
  const ctx = c.getContext("2d");
  return { c, ctx, img: ctx.createImageData(sim.W, sim.H) };
}
const usView = canvas("#us");
const ctView = canvas("#ct");
const labView = canvas("#labels");

const ACCENT = [102, 204, 238];
function drawImages() {
  const p = state.params;
  sim.physics(p);
  const lab = sim.label;
  const st = sim.stage;
  let src = st.bmode;
  let tone;
  if (state.stage === "bmode") {
    tone = (v, q) => {
      const g = v * 255;
      if (state.outline && liverId && lab[q] === liverId) return [g * 0.72 + ACCENT[0] * 0.28, g * 0.72 + ACCENT[1] * 0.28, g * 0.72 + ACCENT[2] * 0.28];
      return [g, g, g];
    };
  } else {
    src = st[state.stage];
    let mx = 1e-9;
    for (let q = 0; q < src.length; q++) if (src[q] > mx) mx = src[q];
    const f = {
      reflection: (v) => Math.sqrt(v / mx),
      backscatter: (v) => v / mx,
      attenuation: (v) => v / mx,
      shadow: (v) => v,
      envelope: (v) => Math.max(0, (20 * Math.log10(v / mx + 1e-6) + 50) / 50),
    }[state.stage];
    tone = (v) => {
      const g = Math.min(1, f(v)) * 255;
      return [g, g, g];
    };
  }
  sim.draw(usView.img, src, tone);
  usView.ctx.putImageData(usView.img, 0, 0);

  const [lo, hi] = sim.ctStretch();
  const ctTone = (v, q) => {
    if (!sim.inside[q]) return [6, 9, 14];
    const g = Math.min(1, Math.max(0, (v - lo) / (hi - lo))) * 255;
    return [g, g, g];
  };
  sim.draw(ctView.img, sim.ctPolar, ctTone);
  ctView.ctx.putImageData(ctView.img, 0, 0);

  if (!frames.length) {
    sim.draw(labView.img, sim.ctPolar, (v, q) => {
      const g = sim.inside[q] ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) * 150 : 6;
      return lab[q] === liverId && liverId ? [g * 0.35 + ACCENT[0] * 0.65, g * 0.35 + ACCENT[1] * 0.65, g * 0.35 + ACCENT[2] * 0.65] : [g, g, g];
    });
    labView.ctx.putImageData(labView.img, 0, 0);
  }
  fanTexture.needsUpdate = true;
}

// ------------------------------------------------------------------ 3D scene
const view = $("#view");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.outputColorSpace = THREE.SRGBColorSpace;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 1, 6000);

const down = new THREE.Vector3(...meta.down).normalize();
const up = down.clone().negate();
const lateral = new THREE.Vector3(...meta.lateral);
lateral.sub(down.clone().multiplyScalar(lateral.dot(down))).normalize();
const along = new THREE.Vector3().crossVectors(up, lateral).normalize();
camera.up.copy(up);

const bodyGeo = new THREE.BufferGeometry();
bodyGeo.setAttribute("position", new THREE.BufferAttribute(surface.verts, 3));
bodyGeo.setIndex(new THREE.BufferAttribute(surface.faces, 1));
bodyGeo.computeVertexNormals();
bodyGeo.computeBoundingSphere();
const center = bodyGeo.boundingSphere.center.clone();
const R = bodyGeo.boundingSphere.radius;
const body = new THREE.Mesh(
  bodyGeo,
  new THREE.MeshStandardMaterial({ color: 0xe0b49c, roughness: 0.78, metalness: 0, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false }),
);
body.renderOrder = 1;
scene.add(body);

// the floor: the trailer's blue checkerboard, under the phantom's back
let deepest = -Infinity;
for (let i = 0; i < surface.verts.length; i += 3) {
  const d = (surface.verts[i] - center.x) * down.x + (surface.verts[i + 1] - center.y) * down.y + (surface.verts[i + 2] - center.z) * down.z;
  if (d > deepest) deepest = d;
}
const checker = document.createElement("canvas");
checker.width = checker.height = 64;
const cx = checker.getContext("2d");
cx.fillStyle = "#1d3350";
cx.fillRect(0, 0, 64, 64);
cx.fillStyle = "#284566";
cx.fillRect(0, 0, 32, 32);
cx.fillRect(32, 32, 32, 32);
const floorTex = new THREE.CanvasTexture(checker);
floorTex.colorSpace = THREE.SRGBColorSpace;
floorTex.wrapS = floorTex.wrapT = THREE.RepeatWrapping;
floorTex.repeat.set(14, 14);
floorTex.magFilter = THREE.NearestFilter;
floorTex.anisotropy = 8;
const floor = new THREE.Mesh(new THREE.PlaneGeometry(R * 14, R * 14), new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.95 }));
floor.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), up);
floor.position.copy(center).addScaledVector(down, deepest + 2);
scene.add(floor);

scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x0b0f17, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.copy(center).addScaledVector(up, R * 3).addScaledVector(lateral, -R * 1.5).addScaledVector(along, -R);
scene.add(sun);

// the probe, drawn in its own frame: +x lateral, +y elevation, +z into the body
const probe = new THREE.Group();
probe.matrixAutoUpdate = false;
const white = new THREE.MeshStandardMaterial({ color: 0xf1f3f6, roughness: 0.38 });
const dark = new THREE.MeshStandardMaterial({ color: 0x2a2f38, roughness: 0.6 });
const head = new THREE.Mesh(new THREE.BoxGeometry(64, 20, 22), dark);
head.position.z = -11;
const neck = new THREE.Mesh(new THREE.BoxGeometry(46, 22, 44), white);
neck.position.z = -44;
const grip = new THREE.Mesh(new THREE.CylinderGeometry(13, 15, 70, 32), white);
grip.rotation.x = Math.PI / 2;
grip.position.z = -99;
probe.add(head, neck, grip);

const f = meta.fan;
const s = f.spacing_mm;
const r0 = f.r0_px * s;
const fanTexture = new THREE.CanvasTexture(usView.c);
fanTexture.colorSpace = THREE.SRGBColorSpace;
const fanPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(f.cols * s, f.rows * s),
  new THREE.MeshBasicMaterial({ map: fanTexture, transparent: true, side: THREE.DoubleSide, depthWrite: false, toneMapped: false }),
);
fanPlane.rotation.x = -Math.PI / 2; // plane +Y -> probe -z (row 0 at the probe), +X -> probe +x
fanPlane.position.set((f.cols / 2 - f.apex_x_px) * s, 0, (f.rows / 2 - f.apex_y_px) * s - r0);
fanPlane.renderOrder = 2;
probe.add(fanPlane);
scene.add(probe);

// recorded sweeps: their paths on the skin, and the frames with a real image
const pathMat = new THREE.LineBasicMaterial({ color: 0x66ccee, transparent: true, opacity: 0.55 });
for (const sw of meta.sweeps) {
  const pts = sw.path.map((T) => new THREE.Vector3(T[3], T[7], T[11]));
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), pathMat));
}
const markers = [];
const markerGeo = new THREE.SphereGeometry(2.6, 16, 12);
const markerMat = new THREE.MeshBasicMaterial({ color: 0xffc45c });
frames.forEach((fr, i) => {
  const m = new THREE.Mesh(markerGeo, markerMat);
  m.position.set(fr.pose[3], fr.pose[7], fr.pose[11]);
  m.userData.frame = i;
  markers.push(m);
  scene.add(m);
});

camera.position.copy(center).addScaledVector(up, R * 2.3).addScaledVector(along, -R * 3.1).addScaledVector(lateral, -R * 2.1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(center).addScaledVector(up, R * 0.3);
controls.enableDamping = true;
controls.minDistance = R * 0.8;
controls.maxDistance = R * 6;
controls.update();

function resize() {
  const w = view.clientWidth;
  const h = view.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
resize();

// ------------------------------------------------------------------ the pose
function rotationOf(T) {
  return new THREE.Matrix4().set(T[0], T[1], T[2], 0, T[4], T[5], T[6], 0, T[8], T[9], T[10], 0, 0, 0, 0, 1);
}
// the real probe pressed straight down and never followed the skin normal, so a new
// position takes the orientation of the nearest recorded pose (trajectory.py)
function baseAt(p) {
  let best = null;
  let bd = Infinity;
  for (const sw of meta.sweeps) {
    for (const T of sw.path) {
      const d = (T[3] - p.x) ** 2 + (T[7] - p.y) ** 2 + (T[11] - p.z) ** 2;
      if (d < bd) {
        bd = d;
        best = T;
      }
    }
  }
  if (best) return rotationOf(best);
  const y = new THREE.Vector3().crossVectors(down, lateral);
  return new THREE.Matrix4().makeBasis(lateral, y, down);
}

function poseMatrix() {
  const m = new THREE.Matrix4().makeTranslation(state.pos.x, state.pos.y, state.pos.z);
  m.multiply(state.base);
  m.multiply(new THREE.Matrix4().makeRotationZ(state.spin * deg));
  m.multiply(new THREE.Matrix4().makeRotationX(state.across * deg));
  m.multiply(new THREE.Matrix4().makeRotationY(state.along * deg));
  return m;
}

let dirty = true;
function update() {
  dirty = true;
}

function setProbe(p, { keepFrame = false } = {}) {
  state.pos = p.clone();
  state.base = baseAt(p);
  if (!keepFrame) state.frame = null;
  update();
}

function goToFrame(i) {
  const fr = frames[i];
  const T = fr.pose;
  state.pos = new THREE.Vector3(T[3], T[7], T[11]);
  state.base = rotationOf(T);
  state.spin = state.across = state.along = 0;
  state.frame = i;
  syncSliders();
  update();
}

// ------------------------------------------------------------------ picking
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function hit(e, objects) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return ray.intersectObjects(objects, false)[0];
}
let press = null;
let dragging = false;
renderer.domElement.addEventListener("pointerdown", (e) => {
  press = { x: e.clientX, y: e.clientY };
  if (hit(e, probe.children.slice(0, 3))) {
    dragging = true;
    controls.enabled = false;
    renderer.domElement.setPointerCapture(e.pointerId);
    view.classList.add("is-dragging");
  }
});
renderer.domElement.addEventListener("pointermove", (e) => {
  if (!dragging) {
    view.classList.toggle("over-probe", !!hit(e, probe.children.slice(0, 3)));
    return;
  }
  const h = hit(e, [body]);
  if (h) setProbe(h.point);
});
renderer.domElement.addEventListener("pointerup", (e) => {
  if (dragging) {
    dragging = false;
    controls.enabled = true;
    view.classList.remove("is-dragging");
    return;
  }
  if (!press || Math.hypot(e.clientX - press.x, e.clientY - press.y) > 5) return;
  const m = hit(e, markers);
  if (m) return goToFrame(m.object.userData.frame);
  const h = hit(e, [body]);
  if (h) {
    setProbe(h.point);
    $("#hint").classList.add("is-done");
  }
});

// ------------------------------------------------------------------ controls
const sliders = {
  spin: { el: $("#spin"), out: $("#spin-v") },
  across: { el: $("#across"), out: $("#across-v") },
  along: { el: $("#along"), out: $("#along-v") },
};
function paintBand(el, limit) {
  const lo = Number(el.min);
  const hi = Number(el.max);
  const a = ((-limit - lo) / (hi - lo)) * 100;
  const b = ((limit - lo) / (hi - lo)) * 100;
  el.style.setProperty("--band", `linear-gradient(90deg, transparent ${a}%, rgb(102 204 238 / 0.28) ${a}%, rgb(102 204 238 / 0.28) ${b}%, transparent ${b}%)`);
}
paintBand(sliders.across.el, meta.tilt_deg.across);
paintBand(sliders.along.el, meta.tilt_deg.along);
$("#across-lim").textContent = `±${meta.tilt_deg.across}°`;
$("#along-lim").textContent = `±${meta.tilt_deg.along}°`;
function syncSliders() {
  for (const k of Object.keys(sliders)) {
    sliders[k].el.value = state[k];
    sliders[k].out.textContent = `${Math.round(state[k])}°`;
  }
}
for (const k of Object.keys(sliders)) {
  sliders[k].el.addEventListener("input", () => {
    state[k] = Number(sliders[k].el.value);
    sliders[k].out.textContent = `${Math.round(state[k])}°`;
    update();
  });
}
$("#reset-tilt").addEventListener("click", () => {
  state.spin = state.across = state.along = 0;
  syncSliders();
  update();
});

const PHYS = [
  ["freq", "Frequency", 2, 10, 0.1, "MHz"],
  ["atten", "Attenuation", 0, 1.2, 0.01, "dB/cm·MHz"],
  ["tgc", "Depth gain (TGC)", 0, 4, 0.05, "dB/cm"],
  ["scatter", "Backscatter", 0, 1, 0.01, ""],
  ["shadow", "Shadowing", 0, 3, 0.05, ""],
  ["speckle", "Speckle", 0, 1.2, 0.01, ""],
  ["gain", "Gain", -20, 20, 0.5, "dB"],
  ["range", "Dynamic range", 20, 80, 1, "dB"],
];
const physBox = $("#physics");
const physInputs = {};
for (const [key, label, min, max, step, unit] of PHYS) {
  const row = document.createElement("label");
  row.className = "slider";
  row.innerHTML = `<span class="slider__label">${label}</span><input type="range" min="${min}" max="${max}" step="${step}"><output></output>`;
  const input = row.querySelector("input");
  const out = row.querySelector("output");
  const show = () => (out.textContent = `${Number(state.params[key]).toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0)} ${unit}`.trim());
  input.value = state.params[key];
  show();
  input.addEventListener("input", () => {
    state.params[key] = Number(input.value);
    show();
    update();
  });
  physInputs[key] = { input, show };
  physBox.appendChild(row);
}
$("#reset-physics").addEventListener("click", () => {
  state.params = { ...DEFAULT_PARAMS };
  for (const [key] of PHYS) {
    physInputs[key].input.value = state.params[key];
    physInputs[key].show();
  }
  update();
});

document.querySelectorAll("[data-stage]").forEach((b) =>
  b.addEventListener("click", () => {
    state.stage = b.dataset.stage;
    document.querySelectorAll("[data-stage]").forEach((x) => x.classList.toggle("is-on", x === b));
    update();
  }),
);
$("#outline").addEventListener("change", (e) => {
  state.outline = e.target.checked;
  update();
});

// recorded frames: one chip each, jumping the probe onto that pose
const chips = $("#frames");
frames.forEach((fr, i) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  b.textContent = `${meta.sweeps[fr.sweep].name} · ${i + 1}`;
  b.addEventListener("click", () => goToFrame(i));
  chips.appendChild(b);
});

// ------------------------------------------------------------------ status + loop
function status() {
  const cov = Math.round(sim.coverage * 100);
  const cv = $("#coverage");
  cv.textContent = `Fan inside the CBCT: ${cov}%`;
  cv.classList.toggle("is-warn", cov < 90);
  const inRange = Math.abs(state.across) <= meta.tilt_deg.across + 1e-6 && Math.abs(state.along) <= meta.tilt_deg.along + 1e-6;
  const tl = $("#tilt-status");
  tl.textContent = inRange ? "Tilt within the range of the generated views" : "Tilt beyond the generated views: not checked against real ultrasound";
  tl.classList.toggle("is-warn", !inRange);

  const real = $("#real");
  const onFrame = state.frame !== null && state.spin === 0 && state.across === 0 && state.along === 0;
  if (state.frame !== null) {
    real.src = `demo/data/${frames[state.frame].image}`;
    real.hidden = false;
  }
  $("#real-box").classList.toggle("is-stale", state.frame === null || !onFrame);
  $("#real-note").textContent =
    state.frame === null ? "Pick a recorded frame to compare" : onFrame ? "The real frame at this pose" : "Real frame at the recorded pose (the probe has moved)";
  chips.querySelectorAll(".chip").forEach((c, i) => c.classList.toggle("is-on", i === state.frame && onFrame));
}

function frame() {
  if (dirty && state.pos) {
    dirty = false;
    const m = poseMatrix();
    probe.matrix.copy(m);
    probe.matrixWorldNeedsUpdate = true;
    const e = m.elements; // column-major -> row-major
    sim.sample([e[0], e[4], e[8], e[12], e[1], e[5], e[9], e[13], e[2], e[6], e[10], e[14], 0, 0, 0, 1]);
    drawImages();
    status();
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

// start on a recorded frame, or in the middle of the first sweep
if (frames.length) goToFrame(0);
else {
  // the sweep that runs closest to the middle of the phantom
  const mid = (sw) => sw.path[Math.floor(sw.path.length / 2)];
  const dist = (T) => (T[3] - center.x) ** 2 + (T[11] - center.z) ** 2;
  const T = meta.sweeps.map(mid).reduce((a, b) => (dist(b) < dist(a) ? b : a));
  state.pos = new THREE.Vector3(T[3], T[7], T[11]);
  state.base = rotationOf(T);
}
syncSliders();
document.body.classList.add("is-ready");
requestAnimationFrame(frame);
