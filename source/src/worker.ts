/** Everything heavy, off the page: reads the picture's pixels, prepares them, runs the net, reads the boxes. The picture arrives as
 *  a message from the page of this same tab and stays in this worker's memory; nothing here sends anything (engine.ts only fetches nets). */
import { closeLabelWin, closeUp, closeView, decode, norm, planes, render, toPicture, wholeView, type Box, type Close, type Det, type Fit, type Pixels, type Size, type View } from "./geom.ts";
import { Engine, type NetInfo, type Ran } from "./engine.ts";

export type Found = Det & { inNet: Box };
export type Whole = { view: View; found: Found[]; ran: Ran; prep: number };
export type Near = { close: Close; found: Found[]; ran: Ran | null; prep: number; rgba: Uint8ClampedArray | null };
export type Ask =
  | { do: "open"; from: Blob | ImageBitmap }
  | { do: "whole"; net: NetInfo; size: Size; fit: Fit; only: "auto" | "cpu" }
  | { do: "close"; net: NetInfo; blob: Box; size: Size; fit: Fit; only: "auto" | "cpu" };

const engine = new Engine();
let pic: Pixels | null = null;
const MAX_PX = 50e6;                                    // larger pictures are made smaller first: memory
const STRIP = 1024;                                     // read in strips: phones limit how large one canvas may be

async function open(from: Blob | ImageBitmap): Promise<{ w: number; h: number }> {
  let bmp: ImageBitmap;
  if (from instanceof Blob) {
    // turned the way the camera held it, colours as stored (the training pictures were read that way too)
    const how: ImageBitmapOptions = { imageOrientation: "from-image", colorSpaceConversion: "none" };
    try { bmp = await createImageBitmap(from, how); } catch { throw new Error("This browser can't open that file. A JPEG or PNG works."); }
    if (bmp.width * bmp.height > MAX_PX) {
      const w = Math.floor(bmp.width * Math.sqrt(MAX_PX / (bmp.width * bmp.height)));
      bmp.close();
      bmp = await createImageBitmap(from, { ...how, resizeWidth: w, resizeQuality: "high" });
    }
  } else bmp = from;
  const { width: w, height: h } = bmp, data = new Uint8ClampedArray(w * h * 4);
  const c = new OffscreenCanvas(w, Math.min(h, STRIP)).getContext("2d", { willReadFrequently: true })!;
  c.fillStyle = "#0ac85a";
  c.fillRect(0, 0, 1, 1);
  const [r, g, b] = c.getImageData(0, 0, 1, 1).data;
  if (Math.abs(r - 10) + Math.abs(g - 200) + Math.abs(b - 90) > 12) throw new Error("A privacy setting of this browser scrambles pictures before a page can read them, so the net can't see yours.");
  c.fillStyle = "#fff";                                 // see-through parts become white
  for (let y = 0; y < h; y += STRIP) {
    c.fillRect(0, 0, w, STRIP);
    c.drawImage(bmp, 0, -y);
    data.set(c.getImageData(0, 0, w, Math.min(STRIP, h - y)).data, y * w * 4);
  }
  bmp.close();
  pic = { data, w, h };
  return { w, h };
}

async function look(net: NetInfo, rgb: Uint8Array, size: Size, win: View["win"], place: View["place"]) {
  const { outs, ran } = await engine.run(net, norm(planes(rgb, size)), size[0], size[1]);
  const found = decode(outs, net.graph.strides, net.graph.classes.length, size).map((d) => ({ ...d, inNet: d.box, box: toPicture(d.box, win, place) }));
  return { found, ran };
}

async function answer(a: Ask): Promise<unknown> {
  if (a.do === "open") return open(a.from);
  const p = pic;
  if (!p) throw new Error("no picture");
  engine.only = a.only;
  const view = wholeView(p.w, p.h, a.do === "whole" ? a.size : [384, 224], a.fit), t = performance.now();
  if (a.do === "whole") {
    const rgb = render(p, view), prep = performance.now() - t;
    return { view, prep, ...await look(a.net, rgb, view.size, view.win, view.place) } satisfies Whole;
  }
  const close = closeView(a.blob, p.w, p.h, view, a.size);
  if (!close.win) return { close, found: [], ran: null, prep: 0, rgba: null } satisfies Near;
  const rgb = closeUp(p, close.win, close.size), prep = performance.now() - t, [W, H] = close.size;
  const rgba = new Uint8ClampedArray(W * H * 4).fill(255);
  for (let i = 0; i < W * H; i++) { rgba[i * 4] = rgb[i * 3]; rgba[i * 4 + 1] = rgb[i * 3 + 1]; rgba[i * 4 + 2] = rgb[i * 3 + 2]; }
  return { close, prep, rgba, ...await look(a.net, rgb, close.size, closeLabelWin(close.win, close.size), [0, 0, W, H]) } satisfies Near;
}

let line: Promise<unknown> = Promise.resolve();         // one at a time, in the order asked
self.onmessage = (e: MessageEvent<{ id: number; ask: Ask }>) => {
  const { id, ask } = e.data;
  line = line.then(() => answer(ask)).then((ok) => self.postMessage({ id, ok }), (x) => self.postMessage({ id, err: String(x?.message || x) }));
};
