// DeepUS-Sim: a probe on a see-through body. Wherever it sits, the CBCT is cut
// along its fan and turned into ultrasound (sim.js), with the label of the same
// plane beside it. Until the visitor takes over, the probe sweeps by itself.
import * as THREE from "three";
import { DEFAULT_PARAMS, loadData } from "./sim.js";
import { bytes, createStage, fail, glass, reduced, unpackMesh } from "./stage.js";

const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const deg = Math.PI / 180;
const ORGANS = {
  liver: 0x9c5b52,
  gallbladder: 0x76875e,
  stomach: 0xc29a90,
  kidneys: 0x8a5450,
  aorta: 0xa9554f,
  "vena cava": 0x56688e,
  spine: 0xe4ddce,
  ribs: 0xe4ddce,
};
try {
  const { meta, volume, surface } = await loadData("demo/data");
  const organs = await bytes(`demo/data/${meta.organs.file}`);
  run(meta, volume, surface, organs);
} catch (err) {
  fail($("stage"), err);
}

function run(meta, volume, surface, organBytes) {
  const box = $("stage");
  const liver = Number(Object.keys(meta.volume.label_names).find((k) => meta.volume.label_names[k] === "liver") || 0);
  // the worker takes this page's version along (workers do not see the import map)
  const worker = new Worker(new URL(`./simworker.js${new URL(import.meta.url).search}`, import.meta.url), { type: "module" });
  const ct = volume.ct.slice().buffer;
  const labels = volume.labels.slice().buffer;
  worker.postMessage({ init: { volume: meta.volume, fan: meta.fan, ct, labels, liver } }, [ct, labels]);

  // ---------------------------------------------------------------- the CBCT's frame in the scene
  // CBCT millimetres -> metres, lying on its back on the floor
  const down = new THREE.Vector3(...meta.down).normalize();
  const up = down.clone().negate();
  const lateral = new THREE.Vector3(...meta.lateral);
  lateral.sub(down.clone().multiplyScalar(lateral.dot(down))).normalize();
  const along = new THREE.Vector3().crossVectors(up, lateral).normalize();
  const v = surface.verts;
  const lo = new THREE.Vector3(Infinity, Infinity, Infinity);
  const hi = lo.clone().negate();
  const p = new THREE.Vector3();
  for (let i = 0; i < v.length; i += 3) {
    p.set(v[i], v[i + 1], v[i + 2]);
    const q = new THREE.Vector3(p.dot(lateral), p.dot(along), p.dot(up));
    lo.min(q);
    hi.max(q);
  }
  const mid = lo.clone().add(hi).multiplyScalar(0.5);
  const size = hi.clone().sub(lo).multiplyScalar(0.001); // metres
  const cbct = new THREE.Group();
  cbct.matrixAutoUpdate = false;
  const R = new THREE.Matrix4().makeBasis(lateral, along, up).transpose();
  // rotate into the scene's axes, centre, and scale to metres
  cbct.matrix.copy(new THREE.Matrix4().makeScale(0.001, 0.001, 0.001).multiply(new THREE.Matrix4().makeTranslation(-mid.x, -mid.y, -lo.z)).multiply(R));

  const h = size.z;
  const stage = createStage(box, {
    position: [0.28, -0.48, 0.47],
    target: [0.0, 0.0, h * 0.95],
    fov: 30,
    shadow: 0.45,
    distance: [0.25, 1.6],
    light: [0.35, -0.5, 1.1],
    aspect: 1.45,
  });
  const { scene, camera, controls } = stage;
  stage.floor({ square: 0.1, radius: 1.3 });
  scene.add(cbct);

  // ---------------------------------------------------------------- the body, its organs, the sweeps
  const bodyGeo = new THREE.BufferGeometry();
  bodyGeo.setAttribute("position", new THREE.BufferAttribute(surface.verts, 3));
  bodyGeo.setIndex(new THREE.BufferAttribute(surface.faces, 1));
  bodyGeo.computeVertexNormals();
  // the volume is cropped head- and foot-wards: the body dissolves there
  const zs = [Infinity, -Infinity];
  for (let i = 2; i < v.length; i += 3) (zs[0] = Math.min(zs[0], v[i])), (zs[1] = Math.max(zs[1], v[i]));
  const axis = ["x", "y", "z"][[Math.abs(along.x), Math.abs(along.y), Math.abs(along.z)].indexOf(Math.max(Math.abs(along.x), Math.abs(along.y), Math.abs(along.z)))];
  const ends = axis === "z" ? { axis, lo: zs[0], hi: zs[1], over: 22 } : null;
  const body = new THREE.Mesh(bodyGeo, glass({ color: 0xe3edf8, clear: 0.035, edge: 0.5, power: 2.4, ends }));
  body.renderOrder = 3;
  cbct.add(body);
  // an invisible twin that the shadow and the pointer find
  const shell = new THREE.Mesh(bodyGeo, new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false }));
  cbct.add(shell);

  for (const m of meta.organs.meshes) {
    const mesh = new THREE.Mesh(unpackMesh(organBytes, m), new THREE.MeshStandardMaterial({ color: ORGANS[m.name] ?? 0xcfa497, roughness: 0.55, metalness: 0 }));
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    cbct.add(mesh);
  }

  const paths = meta.sweeps.map((s) => s.path.map((T) => new THREE.Vector3(T[3], T[7], T[11])));
  for (const pts of paths) {
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), pts.length * 3, 0.9, 8),
      new THREE.MeshBasicMaterial({ color: 0xa2ccf4, transparent: true, opacity: 0.45, depthWrite: false }),
    );
    tube.renderOrder = 4;
    cbct.add(tube);
  }

  // ---------------------------------------------------------------- the probe, in its own frame:
  // +x along the array, +y across it, +z into the body; the face centre at the origin
  const fan = meta.fan;
  const s = fan.spacing_mm;
  const r0 = fan.r0_px * s;
  const r1 = fan.r1_px * s;
  const half = (fan.fov_deg * deg) / 2;
  const probe = new THREE.Group();
  probe.matrixAutoUpdate = false;
  cbct.add(probe);
  const white = new THREE.MeshStandardMaterial({ color: 0xeef1f4, roughness: 0.46 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2c323b, roughness: 0.62 });
  const face = r0 * (1 - Math.cos(half)); // how far the face's ends rise above its centre
  const w = r0 * Math.sin(half);
  const headShape = new THREE.Shape();
  headShape.absarc(0, r0, r0, -Math.PI / 2 - half, -Math.PI / 2 + half, false);
  headShape.bezierCurveTo(w + 3, face + 10, w + 2, 22, w - 3, 30);
  headShape.bezierCurveTo(w - 9, 40, 20, 46, 17, 60);
  headShape.lineTo(-17, 60);
  headShape.bezierCurveTo(-20, 46, -w + 9, 40, -w + 3, 30);
  headShape.bezierCurveTo(-w - 2, 22, -w - 3, face + 10, -w, face);
  const extrude = (shape, depth, bevel) =>
    new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 5, curveSegments: 40 })
      .translate(0, 0, -depth / 2)
      .rotateX(-Math.PI / 2);
  const head = new THREE.Mesh(extrude(headShape, 16, 4), white);
  head.geometry.translate(0, 0, -4); // the bevel would put the face below the skin
  const lensShape = new THREE.Shape();
  lensShape.absarc(0, r0, r0 + 0.5, -Math.PI / 2 - half * 0.97, -Math.PI / 2 + half * 0.97, false);
  lensShape.absarc(0, r0, r0 - 4, -Math.PI / 2 + half * 0.97, -Math.PI / 2 - half * 0.97, true);
  const lens = new THREE.Mesh(extrude(lensShape, 19, 1.2), dark);
  lens.geometry.translate(0, 0, -1.7);
  const handle = new THREE.Mesh(new THREE.CapsuleGeometry(14.5, 60, 10, 40).rotateX(Math.PI / 2), white);
  handle.position.z = -101;
  const band = new THREE.Mesh(new THREE.CylinderGeometry(15.2, 15.2, 6, 40).rotateX(Math.PI / 2), dark);
  band.position.z = -78;
  for (const m of [head, lens, handle, band]) {
    m.castShadow = true;
    probe.add(m);
  }

  // the fan: the image, glowing inside the body, over a dark sector
  const sector = new THREE.Mesh(
    new THREE.RingGeometry(r0, r1, 64, 1, -Math.PI / 2 - half, 2 * half).rotateX(-Math.PI / 2).translate(0, 0, -r0),
    new THREE.MeshBasicMaterial({ color: 0x04070b, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthWrite: false, depthTest: false }),
  );
  sector.renderOrder = 5; // the fan cuts through the organs: drawn over them
  const usCanvas = $("us");
  const texture = new THREE.CanvasTexture(usCanvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const image = new THREE.Mesh(
    new THREE.PlaneGeometry(fan.cols * s, fan.rows * s),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, depthWrite: false, depthTest: false, toneMapped: false }),
  );
  image.rotation.x = -Math.PI / 2; // +Y of the image -> -z of the probe (row 0 at the probe)
  image.position.set((fan.cols / 2 - fan.apex_x_px) * s, 0, (fan.rows / 2 - fan.apex_y_px) * s - r0);
  image.renderOrder = 6;
  probe.add(sector, image);

  // ---------------------------------------------------------------- the pose
  const state = {
    pos: paths[0][0].clone(), // face centre, CBCT mm
    to: paths[0][0].clone(),
    base: new THREE.Matrix4(),
    spin: 0,
    spinTo: 0,
    across: 0,
    along: 0,
    aim: { across: 0, along: 0 }, // where the tilt is heading
    layer: "bmode",
    params: { ...DEFAULT_PARAMS, gain: 10 }, // the scanner's own gain is low: brighter, for the screen
  };
  const rotationOf = (T) => new THREE.Matrix4().set(T[0], T[1], T[2], 0, T[4], T[5], T[6], 0, T[8], T[9], T[10], 0, 0, 0, 0, 1);
  // a new position takes the orientation of the nearest recorded pose, not one
  // computed from the skin (trajectory.py)
  const poses = meta.sweeps.flatMap((sw) => sw.path);
  function baseAt(at) {
    let best = poses[0];
    let bd = Infinity;
    for (const T of poses) {
      const d = (T[3] - at.x) ** 2 + (T[7] - at.y) ** 2 + (T[11] - at.z) ** 2;
      if (d < bd) (bd = d), (best = T);
    }
    return rotationOf(best);
  }
  state.base = baseAt(state.pos);
  const pose = new THREE.Matrix4();
  const tmp = new THREE.Matrix4();
  function place() {
    pose.makeTranslation(state.pos.x, state.pos.y, state.pos.z).multiply(state.base);
    pose.multiply(tmp.makeRotationZ(state.spin * deg));
    pose.multiply(tmp.makeRotationX(state.across * deg));
    pose.multiply(tmp.makeRotationY(state.along * deg));
    probe.matrix.copy(pose);
    probe.matrixWorldNeedsUpdate = true;
  }

  // ---------------------------------------------------------------- the images, from the worker
  const W = Math.round(fan.cols * 0.5);
  const H = Math.round(fan.rows * 0.5);
  const views = Object.fromEntries(
    ["us", "ct", "lab"].map((id) => {
      const c = $(id);
      c.width = W;
      c.height = H;
      return [id, c.getContext("2d")];
    }),
  );
  let busy = false;
  function ask() {
    busy = true;
    dirty = false;
    const e = pose.elements; // column-major -> row-major
    worker.postMessage({ T: [e[0], e[4], e[8], e[12], e[1], e[5], e[9], e[13], e[2], e[6], e[10], e[14], 0, 0, 0, 1], params: state.params, layer: state.layer });
  }
  worker.onmessage = ({ data }) => {
    for (const id of ["us", "ct", "lab"]) views[id].putImageData(new ImageData(data[id], data.W, data.H), 0, 0);
    texture.needsUpdate = true;
    busy = false;
    box.classList.add("has-image");
  };
  worker.onerror = (err) => fail(box, err);

  // ---------------------------------------------------------------- whose hands it is in
  let dirty = true; // the images are out of date
  let mine = false;
  const take = (straighten = false) => {
    if (mine) return;
    mine = true;
    if (straighten) state.aim.across = state.aim.along = 0;
    $("hint").classList.add("is-done");
  };
  // until then: down each recorded sweep and back, rocking the probe across
  let auto = 0;
  const lengths = paths.map((pts) => pts.reduce((a, q, i) => a + (i ? q.distanceTo(pts[i - 1]) : 0), 0));
  function stroll(dt) {
    auto += dt;
    const per = 9; // s per sweep, there and back
    const k = Math.floor(auto / per) % paths.length;
    const u = (auto % per) / per;
    const pts = paths[k];
    let at = (0.5 - 0.5 * Math.cos(2 * Math.PI * u)) * lengths[k];
    let i = 1;
    while (i < pts.length - 1 && at > pts[i].distanceTo(pts[i - 1])) at -= pts[i].distanceTo(pts[i - 1]), i++;
    state.to.lerpVectors(pts[i - 1], pts[i], clamp(at / Math.max(1e-6, pts[i].distanceTo(pts[i - 1])), 0, 1));
    state.aim.across = 20 * Math.sin(auto * 0.9);
  }

  // ---------------------------------------------------------------- scanning with the pointer
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const canvas = stage.renderer.domElement;
  // the probe comes from above, so it goes to the skin above the point under the pointer, pressed in a little
  const fall = new THREE.Vector3(0, 0, -1);
  const PRESS = 3; // mm
  const onBody = (e) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObject(shell, false)[0];
    if (!hit) return null;
    ray.set(hit.point.setZ(1), fall);
    const top = ray.intersectObject(shell, false)[0];
    return top ? cbct.worldToLocal(top.point).addScaledVector(down, PRESS) : null;
  };
  cbct.updateMatrixWorld(true);
  let scanning = false;
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      const at = onBody(e);
      if (!at) return;
      take(true);
      scanning = true;
      controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      state.to.copy(at);
    },
    { capture: true },
  );
  canvas.addEventListener("pointermove", (e) => {
    const at = onBody(e);
    if (scanning && at) state.to.copy(at);
    else if (!scanning) canvas.style.cursor = at ? "pointer" : "";
  });
  for (const t of ["pointerup", "pointercancel"])
    canvas.addEventListener(t, () => {
      scanning = false;
      controls.enabled = true;
    });
  controls.addEventListener("start", take);

  // ---------------------------------------------------------------- the tilt pad
  const pad = $("pad");
  const knob = $("knob");
  const MAX = { across: 40, along: 30 }; // the pad's edge
  const lim = meta.tilt_deg; // the tilts the generated views used
  $("band").setAttribute("rx", (lim.across / MAX.across) * 0.78);
  $("band").setAttribute("ry", (lim.along / MAX.along) * 0.78);
  let tilting = false;
  const tilt = (e) => {
    const r = pad.getBoundingClientRect();
    let x = ((e.clientX - r.left) / r.width) * 2 - 1;
    let y = ((e.clientY - r.top) / r.height) * 2 - 1;
    const d = Math.hypot(x, y) / 0.78;
    if (d > 1) (x /= d), (y /= d);
    state.aim.across = (x / 0.78) * MAX.across;
    state.aim.along = (-y / 0.78) * MAX.along;
  };
  pad.addEventListener("pointerdown", (e) => {
    take();
    tilting = true;
    pad.setPointerCapture(e.pointerId);
    tilt(e);
  });
  pad.addEventListener("pointermove", (e) => tilting && tilt(e));
  for (const t of ["pointerup", "pointercancel"]) pad.addEventListener(t, () => (tilting = false));
  pad.addEventListener("dblclick", () => (state.aim.across = state.aim.along = 0));
  pad.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [-2, 0], ArrowRight: [2, 0], ArrowUp: [0, 2], ArrowDown: [0, -2] }[e.key];
    if (!k) return;
    take();
    state.aim.across = clamp(state.aim.across + k[0], -MAX.across, MAX.across);
    state.aim.along = clamp(state.aim.along + k[1], -MAX.along, MAX.along);
    e.preventDefault();
  });

  $("turn").addEventListener("click", () => {
    take();
    state.spinTo = state.spinTo ? 0 : 90;
    $("turn").classList.toggle("is-on", !!state.spinTo);
  });

  document.querySelectorAll("[data-layer]").forEach((b) =>
    b.addEventListener("click", () => {
      state.layer = b.dataset.layer;
      document.querySelectorAll("[data-layer]").forEach((x) => x.classList.toggle("is-on", x === b));
      dirty = true;
    }),
  );

  // the physics, for the curious
  const PHYS = [
    ["freq", "Frequency", 2, 10, 0.1, "MHz"],
    ["atten", "Attenuation", 0, 1.2, 0.01, "dB/cm/MHz"],
    ["tgc", "Depth gain", 0, 6, 0.05, "dB/cm"],
    ["reflect", "Reflection", 0, 6, 0.1, ""],
    ["shadow", "Shadowing", 0, 3, 0.05, ""],
    ["speckle", "Speckle", 0, 5, 0.1, "dB"],
    ["gain", "Gain", -20, 20, 0.5, "dB"],
    ["range", "Dynamic range", 20, 80, 1, "dB"],
  ];
  for (const [key, label, min, max, step, unit] of PHYS) {
    const row = document.createElement("label");
    row.innerHTML = `<span>${label}</span><output></output><input type="range" min="${min}" max="${max}" step="${step}" value="${state.params[key]}" />`;
    const out = row.querySelector("output");
    const input = row.querySelector("input");
    const show = () => {
      out.textContent = `${(+state.params[key]).toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0)} ${unit}`.trim();
      input.style.setProperty("--at", `${((state.params[key] - min) / (max - min)) * 100}%`);
    };
    show();
    input.addEventListener("input", () => {
      state.params[key] = +input.value;
      show();
      dirty = true;
    });
    $("physics").append(row);
  }

  // ---------------------------------------------------------------- the loop
  let shown = "";
  const last = { pos: new THREE.Vector3(), spin: NaN, across: NaN, along: NaN };
  stage.run((dt) => {
    if (!mine && !reduced) stroll(dt);
    state.pos.lerp(state.to, Math.min(1, dt * 10));
    state.spin += (state.spinTo - state.spin) * Math.min(1, dt * 6);
    for (const k of ["across", "along"]) {
      state[k] += (state.aim[k] - state[k]) * Math.min(1, dt * 12);
      if (Math.abs(state[k] - state.aim[k]) < 0.02) state[k] = state.aim[k];
    }
    if (Math.abs(state.spin - state.spinTo) < 0.05) state.spin = state.spinTo;
    state.base = baseAt(state.pos);
    knob.style.transform = `translate(${(state.across / MAX.across) * 78 * 0.5}%, ${(-state.along / MAX.along) * 78 * 0.5}%) translate(-50%, -50%)`;

    const moved = last.pos.distanceToSquared(state.pos) > 1e-4 || last.spin !== state.spin || last.across !== state.across || last.along !== state.along;
    if (moved) {
      last.pos.copy(state.pos);
      Object.assign(last, { spin: state.spin, across: state.across, along: state.along });
      place();
      dirty = true;
    }
    if (dirty && !busy) ask();

    const out = Math.abs(state.across) > lim.across + 0.5 || Math.abs(state.along) > lim.along + 0.5;
    const text = `Tilted ${Math.abs(Math.round(state.across))}&deg; across, ${Math.abs(Math.round(state.along))}&deg; along. ${out ? "<em>This is beyond the range of the simulated views and has not been checked against real ultrasound.</em>" : "This is within the range of the simulated views."}`;
    if (text !== shown) {
      shown = text;
      $("read").innerHTML = text;
      pad.classList.toggle("is-out", out);
    }
  });
}
