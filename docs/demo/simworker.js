// The simulation, off the main thread so the 3-D view stays smooth: a probe pose
// in, the ultrasound, the CBCT plane and its label out, as RGBA pixels.
// sim.js of the same version as this file
const ready = import(`./sim.js${new URL(import.meta.url).search}`);
let sim = null;
let liver = 0;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
// what each step of the physics looks like on its own
const LAYERS = {
  reflection: (v, mx) => Math.sqrt(v / mx),
  envelope: (v, mx) => Math.max(0, (20 * Math.log10(v / mx + 1e-6) + 50) / 50),
  attenuation: (v, mx) => v / mx,
};

function image(src, tone) {
  const out = { data: new Uint8ClampedArray(sim.W * sim.H * 4) };
  sim.draw(out, src, tone);
  return out.data;
}

onmessage = async ({ data }) => {
  const { Simulator, Volume } = await ready;
  if (data.init) {
    const { volume, fan, ct, labels, liver: id } = data.init;
    sim = new Simulator(new Volume(volume, new Uint8Array(ct), new Uint8Array(labels)), fan);
    liver = id;
    return;
  }
  const { T, params, layer } = data;
  sim.sample(T);
  sim.physics(params);
  let us;
  const f = LAYERS[layer];
  if (f) {
    const src = sim.stage[layer];
    let mx = 1e-9;
    for (let q = 0; q < src.length; q++) if (src[q] > mx) mx = src[q];
    us = image(src, (v) => {
      const g = Math.min(1, f(v, mx));
      return [g * 255, g * 255, g * 255];
    });
  } else {
    us = image(sim.stage.bmode, (v) => [v * 255, v * 255, v * 255]);
  }
  const [a, b] = sim.ctStretch();
  const gray = (v, q) => (sim.inside[q] ? clamp((v - a) / (b - a), 0, 1) * 255 : 6);
  const ct = image(sim.ctPolar, (v, q) => {
    const g = gray(v, q);
    return [g, g, g];
  });
  const lab = image(sim.ctPolar, (v, q) => {
    const g = gray(v, q) * 0.42;
    return liver && sim.label[q] === liver ? [g * 0.3 + 113, g * 0.3 + 163, g * 0.3 + 214] : [g, g, g];
  });
  postMessage({ us, ct, lab, W: sim.W, H: sim.H }, [us.buffer, ct.buffer, lab.buffer]);
};
