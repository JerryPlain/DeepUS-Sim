// The simulator, in the browser: the CBCT sampled along the probe's fan
// (src/deepussim/reslice.py) and the physics B-mode model applied down every
// scan line (src/deepussim/render/physics.py). Images come out on the real
// scanner's display grid (configs/us_fan.json), at half resolution, so they
// line up pixel for pixel with the recorded frames.

// measured on paired frames of our phantom, the same numbers as in physics.py (tests/test_web_demo.py)
// CBCT grey value -> echo in dB, 0 for the brightest tissue
export const ECHO_DB = [
  [0.15, 0.3, 0.36, 0.42, 0.48, 0.53, 0.58, 0.63, 0.68, 0.75, 0.9],
  [-8.4, -5.8, -2.4, 0.0, -0.1, -1.9, -3.2, -5.2, -6.6, -7.5, -8.7]
];
// air gap between probe face and skin (mm) -> loss in dB
export const COUPLING_DB = [
  [0.0, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 25.0],
  [0.0, -0.5, -1.6, -3.5, -5.1, -6.8, -8.2, -7.7]
];
// the brightest tissue at the probe face, relative to white
export const GAIN_DB = -32.6;
// the grain of the speckle (samples along the beam, scan lines), on the grid below
const GRAIN = [1.7, 2.0];

export const DEFAULT_PARAMS = {
  freq: 5.0, // MHz
  atten: 0.5, // dB / cm / MHz
  tgc: 2.85, // dB / cm, the scanner's own compensation
  reflect: 3.0, // echo of an interface relative to the tissue
  shadow: 1.0,
  speckle: 1.9, // dB
  gain: 0.0, // dB, on top of GAIN_DB
  range: 50.0, // dB
};

function interp(x, [xs, ys]) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - xs[i - 1])) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  let buf = new Uint8Array(await res.arrayBuffer());
  if (buf[0] === 0x1f && buf[1] === 0x8b) {
    const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
    buf = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return buf;
}

export async function loadData(base) {
  const meta = await (await fetch(`${base}/meta.json`)).json();
  const [ct, labels, surf] = await Promise.all([
    fetchBytes(`${base}/${meta.volume.ct}`),
    fetchBytes(`${base}/${meta.volume.labels}`),
    fetchBytes(`${base}/${meta.surface}`),
  ]);
  const head = new Uint32Array(surf.buffer, surf.byteOffset, 2);
  const nv = head[0];
  const nf = head[1];
  const verts = new Float32Array(surf.buffer.slice(surf.byteOffset + 8, surf.byteOffset + 8 + nv * 12));
  const faces = new Uint32Array(surf.buffer.slice(surf.byteOffset + 8 + nv * 12, surf.byteOffset + 8 + nv * 12 + nf * 12));
  return { meta, volume: new Volume(meta.volume, ct, labels), surface: { verts, faces } };
}

function invert4(m) {
  // general 4x4 inverse, row-major
  const a = m;
  const inv = new Float64Array(16);
  inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
  inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
  inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
  inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
  inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
  inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
  inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
  inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
  inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
  inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
  inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
  inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
  inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
  inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
  inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
  inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
  let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
  det = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

export class Volume {
  constructor(v, ct, labels) {
    [this.ni, this.nj, this.nk] = v.shape;
    this.ct = ct;
    this.labels = labels;
    this.affine = Float64Array.from(v.affine);
    this.inv = invert4(this.affine);
  }
}

// a 32-bit integer hash, for speckle that stays fixed to the tissue
function hash3(x, y, z) {
  let h = Math.imul(x, 0x8da6b343) ^ Math.imul(y, 0xd8163841) ^ Math.imul(z, 0xcb1ab31f);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return (h ^ (h >>> 15)) >>> 0;
}

// standard normal numbers to pick from by hash
const NORMAL = (() => {
  const out = new Float32Array(65536);
  let seed = 1;
  const next = () => {
    seed = (Math.imul(seed, 0x41c64e6d) + 12345) >>> 0;
    return ((seed >>> 8) + 0.5) / 16777216;
  };
  for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(-2 * Math.log(next())) * Math.cos(2 * Math.PI * next());
  return out;
})();

// a Gaussian blur over the rows and over the columns of a (rows, cols) array, wrapping around; `tmp` is overwritten
function blur(img, tmp, rows, cols, [down, across]) {
  const taps = (sigma) => {
    const w = Array.from({ length: Math.ceil(2.6 * sigma) + 1 }, (_, i) => Math.exp(-0.5 * (i / sigma) ** 2));
    const total = 2 * w.reduce((x, y) => x + y, 0) - w[0];
    return w.map((x) => x / total);
  };
  const n = rows * cols;
  const add = (src, dst, q0, q1, before, after, k) => {
    for (let q = q0; q < q1; q++) dst[q] += k * (src[q + before] + src[q + after]);
  };
  const w = taps(down);
  for (let q = 0; q < n; q++) tmp[q] = img[q] * w[0];
  for (let i = 1; i < w.length; i++) {
    const off = i * cols;
    add(img, tmp, 0, off, n - off, off, w[i]);
    add(img, tmp, off, n - off, -off, off, w[i]);
    add(img, tmp, n - off, n, -off, off - n, w[i]);
  }
  const v = taps(across);
  for (let q = 0; q < n; q++) img[q] = tmp[q] * v[0];
  for (let i = 1; i < v.length; i++) {
    for (let r = 0; r < n; r += cols) {
      add(tmp, img, r, r + i, cols - i, i, v[i]);
      add(tmp, img, r + i, r + cols - i, -i, i, v[i]);
      add(tmp, img, r + cols - i, r + cols, -i, i - cols, v[i]);
    }
  }
}

export class Simulator {
  // the samples along the beam are those of physics.py: the echo of an interface depends on their spacing
  constructor(volume, fan, { scale = 0.5, nLat = 256, nAx = 512 } = {}) {
    this.vol = volume;
    const s = fan.spacing_mm;
    this.s = s;
    this.r0 = fan.r0_px * s;
    this.r1 = fan.r1_px * s;
    this.depth = this.r1 - this.r0;
    this.half = (fan.fov_deg * Math.PI) / 360;
    this.fan = fan;
    this.nLat = nLat;
    this.nAx = nAx;
    this.W = Math.round(fan.cols * scale);
    this.H = Math.round(fan.rows * scale);
    this.scale = scale;
    const n = nLat * nAx;
    this.ctPolar = new Float32Array(n);
    this.img = new Float32Array(n);
    this.inside = new Uint8Array(n);
    this.label = new Uint8Array(n);
    this.noise = new Float32Array(n); // the speckle pattern in dB, mean 0, spread 1
    this.hash = new Uint32Array(n);
    this.work = [new Float32Array(n), new Float32Array(n)];
    this.tissue = new Uint8Array(n);
    this.inner = new Uint8Array(n);
    this.eroded = new Uint8Array(n);
    this.loss = new Float32Array(nLat);
    this.echo = Float32Array.from({ length: 2050 }, (_, i) => 10 ** (interp(i / 2048, ECHO_DB) / 20));
    this.stage = {};
    for (const k of ["reflection", "backscatter", "attenuation", "shadow", "envelope", "bmode"]) this.stage[k] = new Float32Array(n);
    this.sinT = new Float64Array(nLat);
    this.cosT = new Float64Array(nLat);
    for (let l = 0; l < nLat; l++) {
      const t = -this.half + (2 * this.half * l) / (nLat - 1);
      this.sinT[l] = Math.sin(t);
      this.cosT[l] = Math.cos(t);
    }
    this.buildDisplayMap();
  }

  // display pixel -> polar cell (bilinear): x = (col - apex_x) s, z + r0 = (row - apex_y) s
  buildDisplayMap() {
    const { W, H, fan, s, r0, r1, half, nLat, nAx, depth } = this;
    this.mapIdx = new Int32Array(W * H).fill(-1);
    this.mapA = new Float32Array(W * H);
    this.mapL = new Float32Array(W * H);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const col = (c + 0.5) / this.scale;
        const row = (r + 0.5) / this.scale;
        const x = (col - fan.apex_x_px) * s;
        const zr = (row - fan.apex_y_px) * s;
        const rho = Math.hypot(x, zr);
        const th = Math.atan2(x, zr);
        if (rho < r0 || rho > r1 || Math.abs(th) > half) continue;
        const a = ((rho - r0) / depth) * (nAx - 1);
        const l = ((th + half) / (2 * half)) * (nLat - 1);
        const a0 = Math.min(nAx - 2, Math.floor(a));
        const l0 = Math.min(nLat - 2, Math.floor(l));
        const p = r * W + c;
        this.mapIdx[p] = a0 * nLat + l0;
        this.mapA[p] = a - a0;
        this.mapL[p] = l - l0;
      }
    }
  }

  // sample the CBCT (trilinear) and the labels (nearest) along the fan
  sample(T) {
    const { vol, nLat, nAx, r0, depth, ctPolar, inside, label, hash } = this;
    const { ni, nj, nk, ct, labels, inv: M } = vol;
    const xa = [T[0], T[4], T[8]];
    const za = [T[2], T[6], T[10]];
    const apex = [T[3] - r0 * za[0], T[7] - r0 * za[1], T[11] - r0 * za[2]];
    const drho = depth / (nAx - 1);
    const nij = ni * nj;
    let covered = 0;
    for (let l = 0; l < nLat; l++) {
      const d = [this.sinT[l] * xa[0] + this.cosT[l] * za[0], this.sinT[l] * xa[1] + this.cosT[l] * za[1], this.sinT[l] * xa[2] + this.cosT[l] * za[2]];
      for (let a = 0; a < nAx; a++) {
        const rho = r0 + a * drho;
        const px = apex[0] + rho * d[0];
        const py = apex[1] + rho * d[1];
        const pz = apex[2] + rho * d[2];
        const vi = M[0] * px + M[1] * py + M[2] * pz + M[3];
        const vj = M[4] * px + M[5] * py + M[6] * pz + M[7];
        const vk = M[8] * px + M[9] * py + M[10] * pz + M[11];
        const q = a * nLat + l;
        if (vi < 0 || vj < 0 || vk < 0 || vi > ni - 1 || vj > nj - 1 || vk > nk - 1) {
          ctPolar[q] = 0;
          inside[q] = 0;
          label[q] = 0;
        } else {
          const i0 = Math.min(ni - 2, vi | 0);
          const j0 = Math.min(nj - 2, vj | 0);
          const k0 = Math.min(nk - 2, vk | 0);
          const fi = vi - i0;
          const fj = vj - j0;
          const fk = vk - k0;
          const b = i0 + ni * j0 + nij * k0;
          const c00 = ct[b] * (1 - fi) + ct[b + 1] * fi;
          const c10 = ct[b + ni] * (1 - fi) + ct[b + ni + 1] * fi;
          const c01 = ct[b + nij] * (1 - fi) + ct[b + nij + 1] * fi;
          const c11 = ct[b + nij + ni] * (1 - fi) + ct[b + nij + ni + 1] * fi;
          ctPolar[q] = ((c00 * (1 - fj) + c10 * fj) * (1 - fk) + (c01 * (1 - fj) + c11 * fj) * fk) / 255;
          inside[q] = 1;
          covered++;
          label[q] = labels[Math.round(vi) + ni * Math.round(vj) + nij * Math.round(vk)];
        }
        // which small piece of tissue this is: its scatterers stay the same when the probe moves
        hash[q] = hash3(Math.round(px / 0.35), Math.round(py / 0.35), Math.round(pz / 0.35));
      }
    }
    this.coverage = covered / (nLat * nAx);
    this.speckle();
  }

  // physics.speckle: the power of filtered complex noise, compounded, in dB with mean 0 and spread 1
  speckle() {
    const { nLat, nAx, hash, noise, work } = this;
    const n = nLat * nAx;
    noise.fill(0);
    for (let k = 0; k < 4; k++) {
      for (let q = 0; q < n; q++) work[0][q] = NORMAL[(hash[q] + 16411 * k) & 65535];
      blur(work[0], work[1], nAx, nLat, GRAIN);
      for (let q = 0; q < n; q++) noise[q] += work[0][q] * work[0][q];
    }
    let sum = 0;
    let sum2 = 0;
    for (let q = 0; q < n; q++) {
      const v = 10 * Math.log10(noise[q] + 1e-12);
      noise[q] = v;
      sum += v;
      sum2 += v * v;
    }
    const mean = sum / n;
    const spread = Math.sqrt(sum2 / n - mean * mean) + 1e-12;
    for (let q = 0; q < n; q++) noise[q] = (noise[q] - mean) / spread;
  }

  // physics.bmode_stages, down every scan line (rows = depth, columns = scan lines)
  physics(p) {
    const { nLat, nAx, ctPolar, img, stage, noise, depth, tissue, inner, eroded, loss, echo } = this;
    const n = nLat * nAx;
    const dz = depth / (nAx - 1); // mm
    img.set(ctPolar);

    // the air between the curved face and the skin (physics.gap_under_probe, couple_to_skin): the wider the gap, the
    // darker the line; then it is filled with the tissue 3 mm under the skin, because a real probe presses in
    for (let l = 0; l < nLat; l++) {
      let first = 0;
      while (first < nAx && !(img[first * nLat + l] > 0.25)) first++;
      loss[l] = 10 ** (interp(first < nAx ? first * dz : Infinity, COUPLING_DB) / 20);
      const start = Math.ceil((first * dz + 3) / dz);
      if (first < nAx && start < nAx) {
        const v = img[start * nLat + l];
        for (let a = 0; a < start; a++) img[a * nLat + l] = v;
      }
    }

    // what is not tissue is air or outside the CBCT; the border of the tissue is no interface (binary erosion, twice)
    for (let q = 0; q < n; q++) tissue[q] = img[q] > 0.02 ? 1 : 0;
    for (const [from, to] of [[tissue, eroded], [eroded, inner]]) {
      for (let a = 0; a < nAx; a++) {
        for (let l = 0; l < nLat; l++) {
          const q = a * nLat + l;
          to[q] = from[q] & (a ? from[q - nLat] : 1) & (a < nAx - 1 ? from[q + nLat] : 1) & (l ? from[q - 1] : 1) & (l < nLat - 1 ? from[q + 1] : 1);
        }
      }
    }

    const { reflection, backscatter, attenuation, shadow, envelope, bmode } = stage;
    const fall = Float64Array.from({ length: nAx }, (_, a) => 10 ** (-((2 * p.atten * p.freq - p.tgc) * ((a * dz) / 10)) / 20));
    const gain = GAIN_DB + p.gain;
    for (let l = 0; l < nLat; l++) {
      let trans = 1; // transmission above the pixel
      let prevZ = 0;
      for (let a = 0; a < nAx; a++) {
        const q = a * nLat + l;
        const Z = img[q] + 1e-3;
        const refl = a > 0 ? (Math.abs(Z - prevZ) / (Z + prevZ)) * inner[q] : 0;
        prevZ = Z;
        const at = img[q] * 2048;
        const k = at | 0;
        const scat = (echo[k] + (echo[k + 1] - echo[k]) * (at - k)) * inner[q];
        const sh = trans * trans; // down and back
        trans *= Math.min(1, Math.max(0, 1 - p.shadow * refl * refl));
        const env = (refl * p.reflect + scat) * fall[a] * sh * loss[l];
        reflection[q] = refl * p.reflect;
        backscatter[q] = scat;
        attenuation[q] = fall[a];
        shadow[q] = sh;
        envelope[q] = env;
        const db = 20 * Math.log10(env + 1e-6) + p.speckle * noise[q] + gain;
        bmode[q] = tissue[q] ? Math.min(1, Math.max(0, 1 + db / p.range)) : 0;
      }
    }
  }

  // polar array -> RGBA on the display grid; `tone(v, q)` returns [r, g, b] or null
  draw(imageData, src, tone) {
    const { mapIdx, mapA, mapL, nLat } = this;
    const d = imageData.data;
    for (let p = 0; p < mapIdx.length; p++) {
      const q = mapIdx[p];
      const o = p * 4;
      if (q < 0) {
        d[o + 3] = 0;
        continue;
      }
      const fa = mapA[p];
      const fl = mapL[p];
      const v = (src[q] * (1 - fl) + src[q + 1] * fl) * (1 - fa) + (src[q + nLat] * (1 - fl) + src[q + nLat + 1] * fl) * fa;
      const rgb = tone(v, fa < 0.5 ? (fl < 0.5 ? q : q + 1) : fl < 0.5 ? q + nLat : q + nLat + 1);
      d[o] = rgb[0];
      d[o + 1] = rgb[1];
      d[o + 2] = rgb[2];
      d[o + 3] = 255;
    }
  }
}
