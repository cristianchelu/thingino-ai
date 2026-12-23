/** A net (nets/index.json: conv / up2 / cat steps; nets/*.bin: its weights), and the plain-JavaScript way to run it (the slow path, and the reference the
 *  graphics path is checked against). Maps are [channel][row][column] in one Float32Array. */

export type Step = { op: "conv"; in: number[]; out: number; k: number; s: number; p: number; cin: number; cout: number; relu: boolean; w: number; b: number }
  | { op: "up2"; in: number[]; out: number } | { op: "cat"; in: number[]; out: number };
export type Graph = { steps: Step[]; outputs: number[]; strides: number[]; classes: string[]; inputs: number; params: number; dtype: "f16" | "f32" };
export type Shape = { c: number; h: number; w: number };
export interface Runner { run(x: Float32Array, w: number, h: number): Promise<Float32Array[]> }

/** the weights file -> 32-bit numbers */
export function unpack(buf: ArrayBuffer, g: Graph): Float32Array {
  if (buf.byteLength !== g.params * (g.dtype === "f16" ? 2 : 4)) throw new Error("the net's file is not complete");
  if (g.dtype === "f32") return new Float32Array(buf);
  const h = new Uint16Array(buf), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const v = h[i], e = (v >> 10) & 31, m = v & 1023;
    out[i] = (v & 0x8000 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -24 * m);
  }
  return out;
}

/** every map's shape for an input of w x h */
export function shapes(g: Graph, w: number, h: number): Shape[] {
  const t: Shape[] = [{ c: g.inputs, h, w }];
  for (const s of g.steps) {
    const a = t[s.in[0]];
    t[s.out] = s.op === "conv" ? { c: s.cout, h: Math.floor((a.h + 2 * s.p - s.k) / s.s) + 1, w: Math.floor((a.w + 2 * s.p - s.k) / s.s) + 1 }
      : s.op === "up2" ? { c: a.c, h: 2 * a.h, w: 2 * a.w } : { ...a, c: s.in.reduce((n, i) => n + t[i].c, 0) };
  }
  return t;
}

export class CpuNet implements Runner {
  private g: Graph;
  private w: Float32Array;
  constructor(g: Graph, w: Float32Array) { this.g = g; this.w = w; }

  async run(x: Float32Array, w: number, h: number): Promise<Float32Array[]> {
    const sh = shapes(this.g, w, h), t: Float32Array[] = [x];
    for (const s of this.g.steps) {
      const y = new Float32Array(sh[s.out].c * sh[s.out].h * sh[s.out].w), a = sh[s.in[0]];
      if (s.op === "cat") { let at = 0; for (const i of s.in) { y.set(t[i], at); at += t[i].length; } }
      else if (s.op === "up2") up2(t[s.in[0]], a, y);
      else {
        const wt = this.w.subarray(s.w, s.w + s.cout * s.cin * s.k * s.k), b = this.w.subarray(s.b, s.b + s.cout);
        if (s.k === 3 && s.p === 1) conv3(t[s.in[0]], a, y, sh[s.out], wt, b, s.s);
        else if (s.p === 0) convNoPad(t[s.in[0]], a, y, sh[s.out], wt, b, s.k, s.s);
        else throw new Error(`no ${s.k}x${s.k} step with padding ${s.p}`);
        if (s.relu) for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
      }
      t[s.out] = y;
    }
    return this.g.outputs.map((i) => t[i]);
  }
}

/** 3x3 with a border of zeros. One input map at a time over a row, three new reads per step: the fastest order measured in V8 */
function conv3(x: Float32Array, a: Shape, y: Float32Array, o: Shape, w: Float32Array, b: Float32Array, s: number) {
  const pw = a.w + 2, ph = a.h + 2, p = new Float32Array(a.c * ph * pw), acc = new Float32Array(o.w);
  for (let i = 0; i < a.c; i++) for (let r = 0; r < a.h; r++) p.set(x.subarray((i * a.h + r) * a.w, (i * a.h + r + 1) * a.w), (i * ph + r + 1) * pw + 1);
  for (let c = 0; c < o.c; c++) for (let r = 0; r < o.h; r++) {
    acc.fill(b[c]);
    for (let i = 0; i < a.c; i++) {
      const q = (c * a.c + i) * 9, w0 = w[q], w1 = w[q + 1], w2 = w[q + 2], w3 = w[q + 3], w4 = w[q + 4], w5 = w[q + 5], w6 = w[q + 6], w7 = w[q + 7], w8 = w[q + 8];
      let p0 = (i * ph + r * s) * pw, p1 = p0 + pw, p2 = p1 + pw;
      if (s === 1) {
        let a0 = p[p0], a1 = p[p0 + 1], b0 = p[p1], b1 = p[p1 + 1], c0 = p[p2], c1 = p[p2 + 1];
        for (let k = 0; k < o.w; k++) {
          const a2 = p[p0 + k + 2], b2 = p[p1 + k + 2], c2 = p[p2 + k + 2];
          acc[k] += w0 * a0 + w1 * a1 + w2 * a2 + w3 * b0 + w4 * b1 + w5 * b2 + w6 * c0 + w7 * c1 + w8 * c2;
          a0 = a1; a1 = a2; b0 = b1; b1 = b2; c0 = c1; c1 = c2;
        }
      } else {
        for (let k = 0; k < o.w; k++, p0 += s, p1 += s, p2 += s) {
          acc[k] += w0 * p[p0] + w1 * p[p0 + 1] + w2 * p[p0 + 2] + w3 * p[p1] + w4 * p[p1 + 1] + w5 * p[p1 + 2] + w6 * p[p2] + w7 * p[p2 + 1] + w8 * p[p2 + 2];
        }
      }
    }
    y.set(acc, (c * o.h + r) * o.w);
  }
}

/** 1x1, and the first 4x4 that takes every fourth pixel */
function convNoPad(x: Float32Array, a: Shape, y: Float32Array, o: Shape, w: Float32Array, b: Float32Array, k: number, s: number) {
  const acc = new Float32Array(o.w);
  for (let c = 0; c < o.c; c++) for (let r = 0; r < o.h; r++) {
    acc.fill(b[c]);
    for (let i = 0; i < a.c; i++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
      const v = w[((c * a.c + i) * k + ky) * k + kx];
      if (v === 0) continue;                            // the heads' masked halves
      for (let n = 0, q = (i * a.h + r * s + ky) * a.w + kx; n < o.w; n++, q += s) acc[n] += v * x[q];
    }
    y.set(acc, (c * o.h + r) * o.w);
  }
}

/** twice as large, bilinear with half-pixel centres: every new pixel is 3/4 of the near one and 1/4 of the next */
function up2(x: Float32Array, a: Shape, y: Float32Array) {
  const W = 2 * a.w, H = 2 * a.h;
  const near = (i: number) => i >> 1, next = (i: number, n: number) => Math.min(n - 1, Math.max(0, (i >> 1) + (i & 1 ? 1 : -1)));
  for (let c = 0; c < a.c; c++) for (let r = 0; r < H; r++) {
    const p = (c * a.h + near(r)) * a.w, q = (c * a.h + next(r, a.h)) * a.w, o = (c * H + r) * W;
    for (let k = 0; k < W; k++) {
      const i = near(k), j = next(k, a.w);
      y[o + k] = 0.75 * (0.75 * x[p + i] + 0.25 * x[p + j]) + 0.25 * (0.75 * x[q + i] + 0.25 * x[q + j]);
    }
  }
}
