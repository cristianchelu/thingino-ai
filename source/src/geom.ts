/** What happens to a picture before and after the net, exactly as the training side does it when it scores a net. Every number here is
 *  copied from that code, not chosen; names in the comments are that code's. No DOM, no React. */

export type Size = [number, number];                    // W, H
export type Rect = [number, number, number, number];    // x, y, w, h
export type Box = [number, number, number, number];     // x1, y1, x2, y2
export type Det = { box: Box; score: number; cls: number };
export type Fit = "crop" | "pad";
/** pixels as the browser hands them out: RGBA, rows top to bottom */
export type Pixels = { data: Uint8ClampedArray; w: number; h: number };

export const BASE: Size = [384, 224];                   // d3_api.BASE: zoom is counted from this size, whatever the picture size
export const CLOSE: Size = [224, 128];                  // d3_views.ZOOM_CANVAS_V2
const PAD = 128;                                        // d3_api.PAD_RGB: what the net reads as nothing
const LB_TOL = 0.07;
const ZOOM_FRAC = 2 / 3, ZOOM_MAX = 6, ZOOM_MIN = 1.25; // window rule v2
const GRID: Size = [72, 81];                            // motion blocks over the sensor

/** Python's round(): a half goes to the even number */
export function pyround(v: number): number {
  const f = Math.floor(v), d = v - f;
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1;
}
const turned = ([w, h]: Size, up: boolean): Size => (up ? [Math.min(w, h), Math.max(w, h)] : [Math.max(w, h), Math.min(w, h)]);
const near = (a: number, b: number) => Math.abs(Math.log(a / b)) < LB_TOL;

export type View = {
  win: Rect;                                            // the part of the picture the net sees, picture px
  place: Rect;                                          // where it lands in the net's input
  size: Size;                                           // the net's input
  upright: boolean;
  s0: number;                                           // Row.s_full: net px per picture px at BASE
};

/** The whole picture for the net. "crop" is how every scored frame is fitted: the widest 16:9 (9:16) part, here from the middle
 *  (crop.default_crop with no labels). "pad" keeps all of it with grey bars (the 'pad' rows' letterbox_place). */
export function wholeView(w: number, h: number, size: Size, fit: Fit): View {
  const upright = h > w, target = upright ? 9 / 16 : 16 / 9, ar = w / h;
  const [CW, CH] = turned(size, upright), base = turned(BASE, upright);
  let win: Rect = [0, 0, w, h];
  if (fit === "crop" && Math.abs(ar - target) >= 0.02) {
    if (ar < target) { const ch = w / target; win = [0, Math.max(0, Math.min(h - ch, (h - ch) / 2)), w, ch]; }
    else { const cw = h * target; win = [Math.max(0, Math.min(w - cw, (w - cw) / 2)), 0, cw, h]; }
  }
  win = [win[0], win[1], Math.min(win[2], w - win[0]), Math.min(win[3], h - win[1])];
  let s0 = Math.sqrt((base[0] * base[1]) / Math.max(win[2] * win[3], 1));
  if (fit === "pad" && !near(win[2] / win[3], base[0] / base[1])) s0 = Math.min(base[0] / win[2], base[1] / win[3]);
  let place: Rect = [0, 0, CW, CH];
  if (fit === "pad" && !near(win[2] / win[3], CW / CH)) place = centred(win, Math.min(CW / win[2], CH / win[3]), CW, CH);
  // full_native_place: a picture smaller than the input is never enlarged, it sits in the middle of grey
  if (Math.max(place[2] / Math.max(win[2], 1e-6), place[3] / Math.max(win[3], 1e-6)) > 1 + 1e-9) {
    place = centred(win, Math.min(1, CW / Math.max(win[2], 1e-6), CH / Math.max(win[3], 1e-6)), CW, CH);
  }
  return { win, place, size: [CW, CH], upright, s0 };
}
function centred(win: Rect, s: number, CW: number, CH: number): Rect {
  const nw = Math.min(CW, Math.max(1, pyround(win[2] * s))), nh = Math.min(CH, Math.max(1, pyround(win[3] * s)));
  return [Math.floor((CW - nw) / 2), Math.floor((CH - nh) / 2), nw, nh];
}

/** quantise_blob: outward to the camera's motion blocks, scaled to this picture */
export function quantise(b: Box, fw: number, fh: number): Box {
  const [cols, rows] = fw >= fh ? GRID : [GRID[1], GRID[0]];
  const bx = fw / cols, by = fh / rows;
  const x1 = Math.floor(Math.max(0, b[0]) / bx + 1e-9) * bx, y1 = Math.floor(Math.max(0, b[1]) / by + 1e-9) * by;
  let x2 = Math.min(fw, Math.ceil(Math.min(fw, b[2]) / bx - 1e-9) * bx), y2 = Math.min(fh, Math.ceil(Math.min(fh, b[3]) / by - 1e-9) * by);
  if (x2 <= x1) x2 = Math.min(fw, x1 + bx);
  if (y2 <= y1) y2 = Math.min(fh, y1 + by);
  return [x1, y1, x2, y2];
}

/** big: what moved already fills enough of the whole picture; small: the picture has no more pixels to show */
export type Close = { size: Size; blob: Box; zoom: number } & ({ win: Rect; why: null } | { win: null; why: "big" | "small" });

/** Something moved in `blob` (picture px): the camera's close-up of it. blob_canvas (landscape or portrait by the blob), then
 *  window_from_blob, rule v2: the blob fills 2/3 of the input, at most 6x closer than the whole picture and never more than one net
 *  pixel per picture pixel; under 1.25x there is no close-up. */
export function closeView(blob: Box, fw: number, fh: number, whole: View, size: Size = CLOSE): Close {
  const q = quantise(blob, fw, fh);
  const bw = Math.max(q[2] - q[0], 1e-6), bh = Math.max(q[3] - q[1], 1e-6);
  const W = Math.max(...size), H = Math.min(...size);
  const fl = Math.min(W / bw, H / bh), fp = Math.min(H / bw, W / bh);
  const [CW, CH] = Math.abs(fl - fp) <= 1e-12 * Math.max(fl, fp) ? turned(size, whole.upright) : turned(size, fl <= fp);
  const s0 = whole.s0, f = Math.min(CW / bw, CH / bh), out = { size: [CW, CH] as Size, blob: q };
  const z = Math.min((ZOOM_FRAC * f) / s0, ZOOM_MAX, 1 / s0);
  if (z < ZOOM_MIN) return { ...out, zoom: z, win: null, why: 1 / s0 < ZOOM_MIN ? "small" : "big" };
  const s = Math.max(s0 * z, CW / fw, CH / fh);
  if (s > 1 + 1e-9) return { ...out, zoom: s / s0, win: null, why: "small" };
  const w = CW / s, h = CH / s, cx = (q[0] + q[2]) / 2, cy = (q[1] + q[3]) / 2;
  return { ...out, zoom: s / s0, why: null, win: [Math.min(Math.max(cx - w / 2, 0), Math.max(fw - w, 0)), Math.min(Math.max(cy - h / 2, 0), Math.max(fh - h, 0)), w, h] };
}

/** isp_label_window: where a close-up's boxes sit; the camera's scaler starts on a pixel, not half a pixel in */
export function closeLabelWin([x, y, w, h]: Rect, [CW, CH]: Size): Rect {
  return [x - 0.5 * (w / CW - 1), y - 0.5 * (h / CH - 1), w, h];
}

/* ------------------------------------------------------------------ pixels */

const BITS = 22;                                        // Pillow: 32 - 8 - 2
/** Pillow's bilinear weights (Resample.c, precompute_coeffs + normalize_coeffs_8bpc) */
function coeffs(from: number, to: number) {
  const scale = from / to, fs = Math.max(scale, 1), support = fs, n = Math.ceil(support) * 2 + 1;
  const at = new Int32Array(to), len = new Int32Array(to), k = new Int32Array(to * n), v = new Float64Array(n);
  for (let i = 0; i < to; i++) {
    const c = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(c - support + 0.5)), hi = Math.min(from, Math.trunc(c + support + 0.5));
    let sum = 0;
    for (let j = 0; j < hi - lo; j++) { const d = Math.abs((j + lo - c + 0.5) * (1 / fs)); v[j] = d < 1 ? 1 - d : 0; sum += v[j]; }
    for (let j = 0; j < hi - lo; j++) k[i * n + j] = Math.trunc(0.5 + (sum ? v[j] / sum : v[j]) * (1 << BITS));
    at[i] = lo; len[i] = hi - lo;
  }
  return { at, len, k, n };
}
const clip8 = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : v);

/** Pillow's im.crop(...).resize((nw, nh), BILINEAR), to the bit -> RGB */
export function resize(p: Pixels, l: number, t: number, r: number, b: number, nw: number, nh: number): Uint8Array {
  const cw = r - l, ch = b - t, half = 1 << (BITS - 1), src = p.data;
  let mid = new Uint8Array(nw * ch * 3);
  if (cw === nw) {
    for (let y = 0, o = 0; y < ch; y++) for (let x = 0, q = ((t + y) * p.w + l) * 4; x < cw; x++, q += 4) { mid[o++] = src[q]; mid[o++] = src[q + 1]; mid[o++] = src[q + 2]; }
  } else {
    const { at, len, k, n } = coeffs(cw, nw);
    for (let y = 0, o = 0; y < ch; y++) {
      const row = ((t + y) * p.w + l) * 4;
      for (let x = 0; x < nw; x++) {
        let R = half, G = half, B = half;
        for (let j = 0, q = row + at[x] * 4, kk = x * n; j < len[x]; j++, q += 4) { const c = k[kk + j]; R += src[q] * c; G += src[q + 1] * c; B += src[q + 2] * c; }
        mid[o++] = clip8(R >> BITS); mid[o++] = clip8(G >> BITS); mid[o++] = clip8(B >> BITS);
      }
    }
  }
  if (ch === nh) return mid;
  const { at, len, k, n } = coeffs(ch, nh), out = new Uint8Array(nw * nh * 3), W3 = nw * 3;
  for (let y = 0, o = 0; y < nh; y++) {
    for (let x = 0; x < W3; x++) {
      let S = half;
      for (let j = 0, q = at[y] * W3 + x, kk = y * n; j < len[y]; j++, q += W3) S += mid[q] * k[kk + j];
      out[o++] = clip8(S >> BITS);
    }
  }
  return out;
}

/** d3_views.render: the part the net sees, at its size, on grey -> RGB */
export function render(p: Pixels, v: View): Uint8Array {
  const [x, y, w, h] = v.win, [px, py, nw, nh] = v.place, [CW, CH] = v.size;
  const im = resize(p, pyround(x), pyround(y), pyround(x + w), pyround(y + h), nw, nh);
  if (nw === CW && nh === CH) return im;
  const out = new Uint8Array(CW * CH * 3).fill(PAD);
  for (let j = 0; j < nh; j++) out.set(im.subarray(j * nw * 3, (j + 1) * nw * 3), ((py + j) * CW + px) * 3);
  return out;
}

/** d3_views.isp_sample: the camera's own scaler, on the picture's own pixels -> RGB */
export function closeUp(p: Pixels, win: Rect, [CW, CH]: Size): Uint8Array {
  const sx = win[2] / CW, sy = win[3] / CH, out = new Uint8Array(CW * CH * 3), d = p.data;
  const lim = (v: number, n: number) => (v < 0 ? 0 : v > n - 1 ? n - 1 : v);
  for (let j = 0, o = 0; j < CH; j++) {
    const y = win[1] + j * sy, yf = Math.floor(y), fy = y - yf, y0 = lim(yf, p.h), y1 = Math.min(y0 + 1, p.h - 1);
    for (let i = 0; i < CW; i++) {
      const x = win[0] + i * sx, xf = Math.floor(x), fx = x - xf, x0 = lim(xf, p.w), x1 = Math.min(x0 + 1, p.w - 1);
      const a = (y0 * p.w + x0) * 4, b = (y0 * p.w + x1) * 4, c = (y1 * p.w + x0) * 4, e = (y1 * p.w + x1) * 4;
      for (let k = 0; k < 3; k++) {
        const v = (d[a + k] * (1 - fx) + d[b + k] * fx) * (1 - fy) + (d[c + k] * (1 - fx) + d[e + k] * fx) * fy;
        out[o++] = clip8(Math.floor(v + 0.5));
      }
    }
  }
  return out;
}

const f = Math.fround;
const KY = [0.299, 0.587, 0.114].map(f), KU = [-0.168736, -0.331264, 0.5].map(f), KV = [0.5, -0.418688, -0.081312].map(f);
/** fast_data.fmt_planes "yuv", in 32-bit steps like the original: RGB -> [Y, U, V] planes, colour at half size as the camera has it */
export function planes(rgb: Uint8Array, [W, H]: Size): Uint8Array {
  const n = W * H, out = new Uint8Array(3 * n);
  const dot = (q: number, k: number[]) => f(f(f(rgb[q] * k[0]) + f(rgb[q + 1] * k[1])) + f(rgb[q + 2] * k[2]));
  for (let i = 0; i < n; i++) out[i] = clip8(pyround(dot(i * 3, KY)));
  for (const [c, k] of [[1, KU], [2, KV]] as [number, number[]][]) {
    const at = (x: number, y: number) => f(dot((y * W + x) * 3, k) + 128);
    for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {
      const v = clip8(pyround(f(f(f(at(x, y) + at(x + 1, y)) + f(at(x, y + 1) + at(x + 1, y + 1))) / 4)));
      const o = c * n + y * W + x;
      out[o] = out[o + 1] = out[o + W] = out[o + W + 1] = v;
    }
  }
  return out;
}
/** d3_int8.norm: a plane's 0..255 -> what the net reads */
const NORM = Float32Array.from({ length: 256 }, (_, v) => f(f(f(v / 255) - 0.5) / 0.25));
export const norm = (p: Uint8Array): Float32Array => { const o = new Float32Array(p.length); for (let i = 0; i < p.length; i++) o[i] = NORM[p[i]]; return o; };

/* ------------------------------------------------------------------ boxes */

const sig = (v: number) => 1 / (1 + Math.exp(-v));
const soft = (v: number) => (v > 30 ? v : Math.log1p(Math.exp(v)));

/** d3_loss.predict: certainty = objectness x best class, over `conf`; per class the best box wins over those it overlaps by more
 *  than 0.45; at most 100 a class. `outs`: one [obj, left, top, right, bottom, classes...] map per stride. Boxes in net px. */
export function decode(outs: Float32Array[], strides: number[], nc: number, [W, H]: Size, conf = 0.05): Det[] {
  const cand: Det[] = [];
  outs.forEach((o, i) => {
    const s = strides[i], gw = W / s, n = gw * (H / s);
    for (let j = 0; j < n; j++) {
      const obj = sig(o[j]);
      if (obj <= conf) continue;
      let c = 0;
      for (let k = 1; k < nc; k++) if (o[(5 + k) * n + j] > o[(5 + c) * n + j]) c = k;
      const score = sig(o[(5 + c) * n + j]) * obj;
      if (score <= conf) continue;
      const cx = ((j % gw) + 0.5) * s, cy = (Math.floor(j / gw) + 0.5) * s;
      cand.push({ cls: c, score, box: [cx - soft(o[n + j]) * s, cy - soft(o[2 * n + j]) * s, cx + soft(o[3 * n + j]) * s, cy + soft(o[4 * n + j]) * s] });
    }
  });
  cand.sort((a, b) => b.score - a.score);
  const kept: Det[] = [];
  for (let c = 0; c < nc; c++) {
    const own: Det[] = [];
    for (const d of cand) if (d.cls === c && own.length < 100 && !own.some((k) => iou(k.box, d.box) > 0.45)) own.push(d);
    kept.push(...own);
  }
  return kept.sort((a, b) => b.score - a.score);
}
export function iou(a: Box, b: Box): number {
  const i = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
}
/** net_to_src: a box in the net's input -> picture px */
export function toPicture(b: Box, win: Rect, place: Rect): Box {
  const sx = win[2] / place[2], sy = win[3] / place[3];
  return [win[0] + (b[0] - place[0]) * sx, win[1] + (b[1] - place[1]) * sy, win[0] + (b[2] - place[0]) * sx, win[1] + (b[3] - place[1]) * sy];
}
