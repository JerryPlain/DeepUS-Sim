// The simulator, in the browser: the CBCT sampled along the probe's fan
// (src/deepussim/reslice.py) and the physics B-mode model applied down every
// scan line (src/deepussim/render/physics.py). Images come out on the real
// scanner's display grid (configs/us_fan.json), at half resolution, so they
// line up pixel for pixel with the recorded frames.

export const DEFAULT_PARAMS = {
  freq: 5.0, // MHz
  atten: 0.5, // dB / cm / MHz
  tgc: 0.5, // dB / cm
  reflect: 1.0,
  scatter: 0.3,
  shadow: 1.0,
  speckle: 0.5,
  gain: 0.0, // dB
  range: 50.0, // dB
};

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

export class Simulator {
  constructor(volume, fan, { scale = 0.5, nLat = 256, nAx = 384 } = {}) {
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
    this.noise = new Float32Array(n);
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

  // sample the CBCT (trilinear), the labels (nearest) and the speckle field along the fan
  sample(T) {
    const { vol, nLat, nAx, r0, depth, ctPolar, inside, label, noise } = this;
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
        // log-normal speckle on a 0.35 mm grid fixed in the CBCT, so it moves with the tissue
        const h1 = hash3(Math.round(px / 0.35), Math.round(py / 0.35), Math.round(pz / 0.35));
        const h2 = hash3(h1 & 0xffff, h1 >>> 16, 0x9e37);
        const u1 = (h1 + 1) / 4294967297;
        const u2 = h2 / 4294967296;
        noise[q] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    }
    this.coverage = covered / (nLat * nAx);
  }

  // physics.bmode_stages, down every scan line (rows = depth, columns = scan lines)
  physics(p) {
    const { nLat, nAx, ctPolar, img, stage, noise, depth } = this;
    const n = nLat * nAx;
    img.set(ctPolar);

    // couple_to_skin: fill the air under the curved probe face with the first tissue value
    const hist = new Uint32Array(256);
    for (let q = 0; q < n; q++) hist[Math.min(255, (img[q] * 255) | 0)]++;
    let acc = 0;
    let med = 0;
    for (let b = 0; b < 256; b++) {
      acc += hist[b];
      if (acc >= n / 2) {
        med = b / 255;
        break;
      }
    }
    const thr = 0.5 * med;
    for (let l = 0; l < nLat; l++) {
      let first = -1;
      for (let a = 0; a < nAx; a++) {
        if (img[a * nLat + l] > thr) {
          first = a;
          break;
        }
      }
      if (first > 0) {
        const v = img[first * nLat + l];
        for (let a = 0; a < first; a++) img[a * nLat + l] = v;
      }
    }

    let mx = 0;
    let mn = Infinity;
    for (let q = 0; q < n; q++) {
      if (img[q] > mx) mx = img[q];
      if (img[q] < mn) mn = img[q];
    }
    const mask = new Uint8Array(n);
    for (let q = 0; q < n; q++) mask[q] = img[q] > mx * 0.02 ? 1 : 0;
    let inner = mask;
    for (let it = 0; it < 2; it++) {
      const out = new Uint8Array(n);
      for (let a = 1; a < nAx - 1; a++) {
        for (let l = 1; l < nLat - 1; l++) {
          const q = a * nLat + l;
          out[q] = inner[q] & inner[q - 1] & inner[q + 1] & inner[q - nLat] & inner[q + nLat];
        }
      }
      inner = out;
    }

    // physics.py normalises the display image, whose corners outside the fan are 0: scale from 0 too
    mn = Math.min(mn, 0);
    const span = mx > mn ? mx - mn : 1;
    const { reflection, backscatter, attenuation, shadow, envelope, bmode } = stage;
    const sp = new Float32Array(n);
    let dbMax = -Infinity;
    for (let l = 0; l < nLat; l++) {
      let trans = 1;
      let prevZ = 0;
      for (let a = 0; a < nAx; a++) {
        const q = a * nLat + l;
        const Z = (img[q] - mn) / span + 1e-3;
        let refl = a > 0 ? Math.abs(Z - prevZ) / (Z + prevZ) : 0;
        refl = Math.min(1, Math.max(0, refl * p.reflect)) * inner[q];
        prevZ = Z;
        const scat = p.scatter * Z * inner[q];
        const depthCm = ((a / (nAx - 1)) * depth) / 10;
        const attDb = 2 * p.atten * p.freq * depthCm - p.tgc * depthCm;
        const att = Math.pow(10, -attDb / 20);
        const sh = p.shadow > 0 ? trans * trans : 1; // transmission above the pixel, down and back
        if (p.shadow > 0) trans *= Math.min(1, Math.max(0, 1 - p.shadow * refl * refl));
        const env = (refl + scat) * att * sh;
        const spk = p.speckle > 0 ? env * Math.exp(p.speckle * noise[q]) : env;
        reflection[q] = refl;
        backscatter[q] = scat;
        attenuation[q] = att;
        shadow[q] = sh;
        envelope[q] = env;
        sp[q] = 20 * Math.log10(spk + 1e-6);
        if (inner[q] && sp[q] > dbMax) dbMax = sp[q];
      }
    }
    if (!isFinite(dbMax)) dbMax = 0;
    for (let q = 0; q < n; q++) {
      const v = (sp[q] - dbMax + p.gain + p.range) / p.range;
      bmode[q] = mask[q] ? Math.min(1, Math.max(0, v)) : 0;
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

  // robust 0.5 / 99.5 percentile stretch of the CBCT inside the volume (reslice.normalize_image)
  ctStretch() {
    const hist = new Uint32Array(256);
    let n = 0;
    for (let q = 0; q < this.ctPolar.length; q++) {
      if (!this.inside[q]) continue;
      hist[Math.min(255, (this.ctPolar[q] * 255) | 0)]++;
      n++;
    }
    let lo = 0;
    let hi = 1;
    let acc = 0;
    for (let b = 0; b < 256; b++) {
      acc += hist[b];
      if (acc >= n * 0.005 && lo === 0) lo = b / 255;
      if (acc >= n * 0.995) {
        hi = (b + 1) / 255;
        break;
      }
    }
    return [lo, hi > lo ? hi : lo + 1 / 255];
  }
}
