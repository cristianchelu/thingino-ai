/** Picks how a net runs here: on the graphics chip when WebGPU works and gives the same answer as plain JavaScript on a small test
 *  input, else in plain JavaScript. The only request it makes is the GET for a net's weights. */
import { CpuNet, unpack, type Graph } from "./net.ts";
import { GpuNet, openGpu, type Gpu } from "./gpu.ts";

/** one net of nets/index.json; big: mean AP50 on big and medium objects, score: on all sizes */
export type NetInfo = { net: string; score: number | null; big: number | null; ms: Record<string, number>; suggest: number | null; file: string;
  bytes: number; graph: Graph };
/** where it ran: `why` says what kept it off the graphics chip */
export type Ran = { path: "gpu" | "cpu"; chip: string | null; why: string | null; ms: number };
type Loaded = { cpu: CpuNet; weights: Float32Array | null; gpu: GpuNet | null; checked: number | null };

/** the largest difference allowed between the two ways, in the net's raw numbers (they differ by about 0.0001) */
const SAME = 0.05;

export class Engine {
  only: "auto" | "cpu" = "auto";
  /** largest difference seen in the start-up test, per net */
  differ: Record<string, number> = {};
  private gpu: Gpu | string | null = null;
  private fails = 0;
  private nets = new Map<string, Promise<Loaded>>();
  private get: (file: string) => Promise<ArrayBuffer>;

  constructor(get?: (file: string) => Promise<ArrayBuffer>) {
    this.get = get || (async (file) => {
      const r = await fetch(`${import.meta.env.BASE_URL}nets/${file}`);
      if (!r.ok) throw new Error(r.status === 404 ? "this net was just replaced: reload the page" : `the net didn't load (HTTP ${r.status})`);
      return r.arrayBuffer();
    });
  }

  load(i: NetInfo): Promise<Loaded> {
    let p = this.nets.get(i.file);
    if (!p) {
      p = this.get(i.file).then((b) => { const w = unpack(b, i.graph); return { cpu: new CpuNet(i.graph, w), weights: w, gpu: null, checked: null }; });
      p.catch(() => this.nets.delete(i.file));                       // offline for a moment: the next try asks again
      this.nets.set(i.file, p);
    }
    return p;
  }

  async run(i: NetInfo, x: Float32Array, w: number, h: number): Promise<{ outs: Float32Array[]; ran: Ran }> {
    const net = await this.load(i);
    let why = "you chose plain JavaScript";
    if (this.only === "auto") {
      try {
        const g = await this.chip(net, i);
        if (typeof g !== "string") {
          const t = performance.now(), outs = await g.net.run(x, w, h);
          return { outs, ran: { path: "gpu", chip: g.name, why: null, ms: performance.now() - t } };
        }
        why = g;
      } catch (e) {
        // sleep or a driver restart takes the chip away: start it again next time, give up after the third
        why = String((e as Error).message || e);
        this.gpu = ++this.fails > 2 ? why : null;
        for (const p of this.nets.values()) p.then((n) => { n.gpu = null; }, () => {});
      }
    }
    const t = performance.now(), outs = await net.cpu.run(x, w, h);
    return { outs, ran: { path: "cpu", chip: null, why, ms: performance.now() - t } };
  }

  private async chip(net: Loaded, i: NetInfo): Promise<{ net: GpuNet; name: string } | string> {
    if (this.gpu && typeof this.gpu !== "string" && this.gpu.lost) throw new Error("the graphics chip stopped answering");
    this.gpu ||= await openGpu();
    if (typeof this.gpu === "string") return this.gpu;
    net.gpu ||= new GpuNet(this.gpu, i.graph, net.weights!);
    if (net.checked == null) {
      const n = 64, x = Float32Array.from({ length: i.graph.inputs * n * n }, (_, k) => 2 * Math.sin(k * 0.37) * Math.cos(k * 0.011));
      const [a, b] = [await net.gpu.run(x, n, n), await net.cpu.run(x, n, n)];
      net.checked = Math.max(...a.map((o, k) => o.reduce((m, v, j) => { const d = Math.abs(v - b[k][j]); return d <= m ? m : Number.isNaN(d) ? Infinity : d; }, 0)));
      this.differ[i.net] = net.checked;
    }
    return net.checked <= SAME ? { net: net.gpu, name: this.gpu.name } : "this graphics chip gave wrong answers in a test";
  }
}
