/** The same net on the graphics chip (WebGPU compute, no library). Maps are kept four channels to a vec4: [channel / 4][row][column].
 *  TypeScript has no WebGPU types without another package, so the handles are `any` here and nowhere else. */
/* eslint-disable @typescript-eslint/no-explicit-any */
import { shapes, type Graph, type Runner, type Step } from "./net.ts";

const CONV = /* wgsl */ `
struct P { iw: u32, ih: u32, ow: u32, oh: u32, isl: u32, w: u32, b: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
override K: u32; override S: u32; override PAD: i32; override RELU: bool;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.ow || g.y >= p.oh) { return; }
  var acc = w[p.b + g.z];
  let area = p.iw * p.ih;
  for (var ky = 0u; ky < K; ky++) {
    let sy = i32(g.y * S + ky) - PAD;
    if (sy < 0 || sy >= i32(p.ih)) { continue; }
    for (var kx = 0u; kx < K; kx++) {
      let sx = i32(g.x * S + kx) - PAD;
      if (sx < 0 || sx >= i32(p.iw)) { continue; }
      var q = p.w + (g.z * p.isl * K * K + ky * K + kx) * 4u;
      var i = u32(sy) * p.iw + u32(sx);
      for (var s = 0u; s < p.isl; s++) {
        let v = x[i];
        acc += w[q] * v.x + w[q + 1u] * v.y + w[q + 2u] * v.z + w[q + 3u] * v.w;
        q += K * K * 4u; i += area;
      }
    }
  }
  y[(g.z * p.oh + g.y) * p.ow + g.x] = select(acc, max(acc, vec4<f32>(0.0)), RELU);
}`;

const UP2 = /* wgsl */ `
struct P { iw: u32, ih: u32, ow: u32, oh: u32, isl: u32, w: u32, b: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
fn next(i: u32, n: u32) -> u32 { return u32(clamp(i32(i / 2u) + select(-1, 1, (i & 1u) == 1u), 0, i32(n) - 1)); }
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.ow || g.y >= p.oh) { return; }
  let r = (g.z * p.ih + g.y / 2u) * p.iw; let q = (g.z * p.ih + next(g.y, p.ih)) * p.iw;
  let i = g.x / 2u; let j = next(g.x, p.iw);
  y[(g.z * p.oh + g.y) * p.ow + g.x] = 0.75 * (0.75 * x[r + i] + 0.25 * x[r + j]) + 0.25 * (0.75 * x[q + i] + 0.25 * x[q + j]);
}`;

const STORAGE = 0x80, UNIFORM = 0x40, COPY_SRC = 4, COPY_DST = 8, MAP_READ = 1;
const slices = (c: number) => Math.ceil(c / 4);

export type Gpu = { device: any; name: string; lost: boolean; pipes: Map<string, any>; conv: any; up2: any };

/** the graphics chip, or why there is none */
export async function openGpu(): Promise<Gpu | string> {
  const webgpu = (navigator as any).gpu;
  if (!webgpu) return self.isSecureContext ? "this browser has no WebGPU" : "WebGPU needs https";
  try {
    const adapter = await webgpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return "WebGPU found no graphics chip";
    const info = adapter.info || {};
    if (info.isFallbackAdapter || adapter.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${info.description} ${info.device} ${info.architecture}`)) return "WebGPU only offers a slow software chip here";
    const device = await adapter.requestDevice();
    const g: Gpu = { device, name: info.description || [info.vendor, info.architecture].filter(Boolean).join(" ") || "graphics chip", lost: false, pipes: new Map(),
      conv: device.createShaderModule({ code: CONV }), up2: device.createShaderModule({ code: UP2 }) };
    device.lost.then(() => { g.lost = true; });
    return g;
  } catch (e) { return `WebGPU didn't start: ${(e as Error).message || e}`; }
}

type Plan = { input: any; run: (enc: any) => void; staging: any; outs: { at: number; c: number; n: number }[]; pack: Float32Array };

export class GpuNet implements Runner {
  private weights: any;
  private at: { w: number; b: number }[] = [];
  private plans = new Map<string, Plan>();
  private gpu: Gpu;
  private g: Graph;
  constructor(gpu: Gpu, g: Graph, w: Float32Array) {
    this.gpu = gpu; this.g = g;
    // weights in the order the shader walks: output slice, input slice, row, column, then one vec4 of outputs per input channel
    const convs = g.steps.map((s) => (s.op === "conv" ? { s, os: slices(s.cout), is: slices(s.cin) } : null));
    const buf = new Float32Array(convs.reduce((n, c) => n + (c ? (c.os * c.is * c.s.k ** 2 * 4 + c.os) * 4 : 0), 0));
    let o = 0;
    convs.forEach((c, i) => {
      if (!c) return;
      const { s, os, is } = c, kk = s.k * s.k;
      this.at[i] = { w: o / 4, b: o / 4 + os * is * kk * 4 };
      for (let co = 0; co < s.cout; co++) for (let ci = 0; ci < s.cin; ci++) for (let k = 0; k < kk; k++) {
        buf[o + ((((co >> 2) * is + (ci >> 2)) * kk + k) * 4 + (ci & 3)) * 4 + (co & 3)] = w[s.w + (co * s.cin + ci) * kk + k];
      }
      o += os * is * kk * 16;
      for (let co = 0; co < s.cout; co++) buf[o + co] = w[s.b + co];
      o += os * 4;
    });
    this.weights = this.buffer(buf.byteLength, STORAGE | COPY_DST);
    gpu.device.queue.writeBuffer(this.weights, 0, buf);
  }

  private buffer(size: number, usage: number) { return this.gpu.device.createBuffer({ size, usage }); }

  private async pipe(s: Step): Promise<any> {
    const key = s.op === "conv" ? `${s.k},${s.s},${s.p},${s.relu}` : s.op;
    let p = this.gpu.pipes.get(key);
    if (!p) {
      p = this.gpu.device.createComputePipelineAsync({ layout: "auto", compute: s.op === "conv"
        ? { module: this.gpu.conv, entryPoint: "main", constants: { K: s.k, S: s.s, PAD: s.p, RELU: s.relu ? 1 : 0 } } : { module: this.gpu.up2, entryPoint: "main" } });
      this.gpu.pipes.set(key, p);
    }
    return p;
  }

  private async plan(w: number, h: number): Promise<Plan> {
    const old = this.plans.get(`${w}x${h}`);
    if (old) return old;
    const { g, gpu: { device } } = this, sh = shapes(g, w, h);
    const bytes = (i: number) => slices(sh[i].c) * sh[i].h * sh[i].w * 16;
    const maps = sh.map((_, i) => this.buffer(bytes(i), STORAGE | COPY_SRC | COPY_DST));
    const work: ((enc: any, pass: { on: any }) => void)[] = [];
    for (const [i, s] of g.steps.entries()) {
      const a = sh[s.in[0]], o = sh[s.out];
      if (s.op === "cat") {
        if (s.in.some((k) => sh[k].c % 4)) throw new Error("joined maps must have a multiple of 4 channels");
        work.push((enc, pass) => {
          pass.on?.end(); pass.on = null;
          let at = 0;
          for (const k of s.in) { enc.copyBufferToBuffer(maps[k], 0, maps[s.out], at, bytes(k)); at += bytes(k); }
        });
        continue;
      }
      const u = this.buffer(32, UNIFORM | COPY_DST);
      device.queue.writeBuffer(u, 0, new Uint32Array([a.w, a.h, o.w, o.h, slices(a.c), this.at[i]?.w || 0, this.at[i]?.b || 0, 0]));
      const p = await this.pipe(s);
      const group = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: maps[s.in[0]] } },
        ...(s.op === "conv" ? [{ binding: 1, resource: { buffer: this.weights } }] : []), { binding: 2, resource: { buffer: maps[s.out] } }, { binding: 3, resource: { buffer: u } }] });
      work.push((enc, pass) => {
        pass.on ||= enc.beginComputePass();
        pass.on.setPipeline(p); pass.on.setBindGroup(0, group);
        pass.on.dispatchWorkgroups(Math.ceil(o.w / 8), Math.ceil(o.h / 8), slices(o.c));
      });
    }
    let total = 0;
    const outs = g.outputs.map((i) => { const r = { at: total, c: sh[i].c, n: sh[i].h * sh[i].w }; total += bytes(i); return r; });
    const staging = this.buffer(total, MAP_READ | COPY_DST);
    const plan: Plan = { input: maps[0], staging, outs, pack: new Float32Array(w * h * 4), run: (enc) => {
      const pass = { on: null as any };
      for (const f of work) f(enc, pass);
      pass.on?.end();
      g.outputs.forEach((i, k) => enc.copyBufferToBuffer(maps[i], 0, staging, outs[k].at, bytes(i)));
    } };
    this.plans.set(`${w}x${h}`, plan);
    return plan;
  }

  async run(x: Float32Array, w: number, h: number): Promise<Float32Array[]> {
    const { device } = this.gpu;
    if (this.gpu.lost) throw new Error("the graphics chip stopped answering");
    device.pushErrorScope("validation"); device.pushErrorScope("out-of-memory");
    const p = await this.plan(w, h), n = w * h;
    for (let c = 0; c < this.g.inputs; c++) for (let i = 0; i < n; i++) p.pack[i * 4 + c] = x[c * n + i];
    device.queue.writeBuffer(p.input, 0, p.pack);
    const enc = device.createCommandEncoder();
    p.run(enc);
    device.queue.submit([enc.finish()]);
    const bad = [await device.popErrorScope(), await device.popErrorScope()].find(Boolean);
    if (bad) throw new Error(bad.message);
    // Firefox looks for finished work only every 100 ms, or when more is handed in: hand in nothing until it is there
    let there = false;
    const map = p.staging.mapAsync(1).then(() => { there = true; });
    while (!there) { await Promise.race([map, new Promise((ok) => setTimeout(ok, 2))]); if (!there) device.queue.submit([]); }
    const all = new Float32Array(p.staging.getMappedRange());
    const out = p.outs.map(({ at, c, n: m }) => {
      const y = new Float32Array(c * m);
      for (let k = 0; k < c; k++) for (let i = 0, q = at / 4 + (k >> 2) * m * 4 + (k & 3); i < m; i++, q += 4) y[k * m + i] = all[q];
      return y;
    });
    p.staging.unmap();
    return out;
  }
}
