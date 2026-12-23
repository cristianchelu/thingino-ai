import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Lab } from "./client";
import type { Near, Whole } from "./worker";
import type { NetInfo, Ran } from "./engine";
import type { Box, Fit, Rect, Size } from "./geom";
import "./tryit.css";

/* A visitor's own picture, one of the nets, their own browser. The picture goes from the file (or the webcam) to worker.ts in this tab and nowhere else; the only thing fetched here is the net. */

const SIZES: { key: string; name: string; size: Size }[] = [
  { key: "fast", name: "Fast", size: [320, 192] }, { key: "balanced", name: "Balanced", size: [384, 224] }, { key: "accurate", name: "Accurate", size: [448, 256] }];
const CLOSE: { size: Size; note: string }[] = [{ size: [224, 128], note: "as on the camera" }, { size: [160, 96], note: "smaller, not trained for" }];
const px = (s: Size) => `${s[0]}×${s[1]}`, id = (s: Size) => `${s[0]}x${s[1]}`;
const colour = (c: string) => (c === "pet" ? "var(--cat)" : `var(--${c})`);
const pct = (v: number) => `${Math.round(100 * v)}%`;
const MANY: Record<string, string> = { person: "people", pet: "pets", vehicle: "vehicles", package: "packages" };
const ms = (v: number) => (v < 10 ? v.toFixed(1) : String(Math.round(v)));

/** what a net is good for, in words: the list comes best score first */
function role(n: NetInfo, all: NetInfo[]): string {
  const at = (x: NetInfo) => x.ms["384x224"] || Infinity;
  if (all.length < 2 || !n.score) return "";
  return n === all[0] ? "finds the most" : at(n) === Math.min(...all.map(at)) ? "the fastest" : "in between";
}

type Spot = { id: number; box: Box };
type Pic = { w: number; h: number; url: string | null };          // url null: the webcam's picture, drawn on the canvas
type Cam = "off" | "asking" | "on";

export default function TryIt() {
  const [nets, setNets] = useState<NetInfo[] | null>(null);
  const [name, setName] = useState("");
  const [size, setSize] = useState(1);
  const [close, setClose] = useState(0);
  const [fit, setFit] = useState<Fit>("crop");
  const [only, setOnly] = useState<"auto" | "cpu">("auto");
  const [sure, setSure] = useState<number | null>(null);            // null: the net's own suggestion
  const [show, setShow] = useState({ whole: true, close: true });
  const [pic, setPic] = useState<Pic | null>(null);
  const [spots, setSpots] = useState<Spot[]>([]);
  const [whole, setWhole] = useState<Whole | null>(null);
  const [near, setNear] = useState<Record<number, Near>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [cam, setCam] = useState<Cam>("off");
  const [over, setOver] = useState(false);
  const lab = useRef<Lab | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const live = useRef<HTMLCanvasElement | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const alive = useRef(0);                                          // goes up when the page is left or the picture's source changes
  const enough = useRef(false);                                     // the webcam stops after the picture it is working on
  const file = useRef<HTMLInputElement>(null);
  const next = useRef(1);

  const net = nets?.find((n) => n.net === name) || nets?.[0] || null;
  const sureAt = sure ?? Math.floor(20 * (net?.suggest ?? 0.5)) / 20;

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}nets/index.json`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then((r) => setNets(r.nets)).catch((e) => setErr(`The nets didn't load: ${e.message}`));
  }, []);

  /** what the page wants to see now; the runner below always works on the latest */
  const want = useRef({ net, size, close, fit, only, spots });
  want.current = { net, size, close, fit, only, spots };

  const camOff = useCallback(() => {
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    setCam("off");
  }, []);

  useEffect(() => {
    lab.current = new Lab();
    // out of sight (another tab, a locked phone): the camera goes off, not just quiet
    const hide = () => { if (document.visibilityState === "hidden" && stream.current) { enough.current = true; camOff(); } };
    document.addEventListener("visibilitychange", hide);
    return () => { document.removeEventListener("visibilitychange", hide); alive.current++; stream.current?.getTracks().forEach((t) => t.stop()); stream.current = null; lab.current?.close(); lab.current = null; };
  }, [camOff]);

  /** both looks at the picture the worker holds */
  const look = useCallback(async (only?: { whole?: boolean; spot?: number }) => {
    const l = lab.current, w = want.current;
    if (!l || !w.net) return null;
    const a = { net: w.net, fit: w.fit, only: w.only };
    const wh = only?.spot == null ? await l.ask({ do: "whole", size: SIZES[w.size].size, ...a }) : null;
    const ns: Record<number, Near> = {};
    for (const s of w.spots) if (!only || only.spot === s.id) ns[s.id] = await l.ask({ do: "close", blob: s.box, size: CLOSE[w.close].size, ...a });
    return { wh, ns };
  }, []);

  const openFile = useCallback(async (f: Blob | null | undefined) => {
    if (!f || !lab.current) return;
    if (f.type && !f.type.startsWith("image/")) { setErr("That isn't a picture. A JPEG or PNG works."); return; }
    const me = ++alive.current;
    camOff(); setErr(""); setBusy(true);
    try {
      const { w, h } = await lab.current.ask({ do: "open", from: f });
      if (me !== alive.current) return;
      setWhole(null); setNear({}); setSpots([]);
      setPic({ w, h, url: URL.createObjectURL(f) });
    } catch (e) { if (me === alive.current) { setErr((e as Error).message); setBusy(false); } }
  }, [camOff]);
  useEffect(() => { const u = pic?.url; return () => { if (u) URL.revokeObjectURL(u); }; }, [pic?.url]);

  // a still picture: look again whenever the picture, the net or a choice changes; only the newest answer counts
  const turn = useRef(0);
  useEffect(() => {
    if (!pic || cam === "on" || !net) return;
    const me = ++turn.current;
    setBusy(true);
    look().then((r) => { if (r && me === turn.current) { setWhole(r.wh); setNear(r.ns); setErr(""); } })
      .catch((e) => { if (me === turn.current) setErr(e.message); }).finally(() => { if (me === turn.current) setBusy(false); });
    // spots have their own runner: moving one must not redo the rest
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pic, net?.file, size, close, fit, only, cam === "on"]);

  // one box being moved: its close-up follows, one at a time, always the latest place
  const running = useRef(new Set<number>());
  const spotNow = useCallback(async (sid: number) => {
    if (running.current.has(sid)) return;
    running.current.add(sid);
    try {
      for (let last = ""; ;) {
        const s = want.current.spots.find((x) => x.id === sid), key = JSON.stringify(s?.box);
        if (!s || key === last) break;
        last = key;
        const r = await look({ spot: sid });
        if (r?.ns[sid]) setNear((n) => ({ ...n, ...r.ns }));
      }
    } catch (e) { setErr((e as Error).message); } finally { running.current.delete(sid); }
  }, [look]);
  const setSpot = useCallback((sid: number, box: Box | null) => {
    const l = want.current.spots, has = l.some((s) => s.id === sid);
    const to = !box ? l.filter((s) => s.id !== sid) : has ? l.map((s) => (s.id === sid ? { id: sid, box } : s)) : [...l, { id: sid, box }];
    want.current.spots = to;
    setSpots(to);
    if (!box) setNear(({ [sid]: _, ...n }) => n);
    else if (!stream.current) void spotNow(sid);                    // with the webcam on, the next frame brings it
  }, [spotNow]);

  async function camOn() {
    const me = ++alive.current;
    setErr(""); setCam("asking");
    let s: MediaStream;
    try { s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } }, audio: false }); }
    catch (e) {
      if (me !== alive.current) return;
      setCam("off");
      const n = (e as Error).name;
      setErr(n === "NotAllowedError" ? "The browser didn't allow the webcam." : n === "NotFoundError" ? "No webcam found." : "The webcam didn't start. Is another program using it?");
      return;
    }
    if (me !== alive.current) { s.getTracks().forEach((t) => t.stop()); return; }      // left while the browser was asking
    stream.current = s;
    s.getVideoTracks()[0].onended = () => { if (stream.current === s) keep(); };
    const v = video.current ||= Object.assign(document.createElement("video"), { muted: true, playsInline: true });
    v.srcObject = s;
    try { await v.play(); } catch { /* leaving right away stops it */ }
    if (me !== alive.current || !v.videoWidth) { if (stream.current === s) camOff(); return; }
    setSpots([]); want.current.spots = []; setNear({}); setWhole(null);
    setPic({ w: v.videoWidth, h: v.videoHeight, url: null });
    setCam("on");
    enough.current = false;
    while (me === alive.current && !enough.current && lab.current) {
      try {
        const a = await createImageBitmap(v), b = await createImageBitmap(a), { width: w, height: h } = a;
        await lab.current.ask({ do: "open", from: b });
        const r = await look();
        if (me !== alive.current) break;
        // the picture and its own boxes appear together
        const c = live.current;
        if (c) { if (c.width !== w || c.height !== h) { c.width = w; c.height = h; setPic({ w, h, url: null }); } c.getContext("2d")!.drawImage(a, 0, 0); }
        a.close();
        if (r) { setWhole(r.wh); setNear(r.ns); }
      } catch (e) { if (me === alive.current) { setErr((e as Error).message); alive.current++; camOff(); } break; }
      await new Promise((ok) => window.setTimeout(ok, 15));
    }
  }
  const keep = () => { enough.current = true; camOff(); };          // the last picture stays: on the page and in the worker

  // paste and drop work anywhere on this page
  useEffect(() => {
    const paste = (e: ClipboardEvent) => { const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/")); if (f) { e.preventDefault(); void openFile(f); } };
    const drag = (e: DragEvent) => { if (!e.dataTransfer) return; e.preventDefault(); setOver(true); };
    const out = (e: DragEvent) => { if (!e.relatedTarget) setOver(false); };
    const drop = (e: DragEvent) => {
      e.preventDefault(); setOver(false);
      const f = e.dataTransfer?.files[0];
      if (f) void openFile(f); else setErr("That came as a link, not as a picture. Save the picture first, then drop the file here.");
    };
    window.addEventListener("paste", paste); window.addEventListener("dragover", drag); window.addEventListener("dragleave", out); window.addEventListener("drop", drop);
    return () => { window.removeEventListener("paste", paste); window.removeEventListener("dragover", drag); window.removeEventListener("dragleave", out); window.removeEventListener("drop", drop); };
  }, [openFile]);

  const wide = pic && whole && whole.view.win[2] * whole.view.win[3] < pic.w * pic.h * 0.985;      // part of the picture is cut off
  const oddShape = pic && Math.abs(Math.log(Math.max(pic.w, pic.h) / Math.min(pic.w, pic.h) / (16 / 9))) > 0.07;
  const count = (l: { score: number; cls: number }[]) => { const on = l.filter((d) => d.score >= sureAt), c = net?.graph.classes || [];
    return on.length ? c.map((k, i) => [k, on.filter((d) => d.cls === i).length] as const).filter(([, n]) => n) : []; };
  const pick = <button className="btn primary" onClick={() => file.current?.click()}>Choose a picture</button>;
  const camBtn = !!navigator.mediaDevices?.getUserMedia && (cam === "on" ? <button className="btn accent" onClick={keep}>Keep this picture</button>
    : <button className="btn" disabled={cam === "asking"} onClick={() => void camOn()}>{cam === "asking" ? "Waiting for the browser…" : "Use the webcam"}</button>);

  return (
    <div className={`st ti${over ? " over" : ""}`}>
      <div className="st-head"><h1>Person, pet and vehicle detector for the Ingenic T31</h1></div>
      <p className="ti-lead">Give the net a picture and see what it finds. The picture stays on your computer: the net comes to you, nothing is uploaded.</p>
      <input ref={file} type="file" accept="image/*" hidden onChange={(e) => { void openFile(e.target.files?.[0]); e.target.value = ""; }} />
      {err && <div className="dr-note w" role="alert">{err}</div>}
      {nets && !nets.length && <div className="dr-note w">No nets here yet.</div>}
      <div className="ti-main">
        <div className="ti-left">
          {!pic ? (
            <div className="ti-drop"><b>Drop a picture here</b><span>or paste one</span><div className="row">{pick}{camBtn}</div></div>
          ) : (
            <>
              <Stage pic={pic} live={live} whole={whole} near={near} spots={spots} show={show} sure={sureAt} classes={net?.graph.classes || []}
                setSpot={setSpot} fresh={() => next.current++} busy={busy && !whole} />
              <div className="ti-bar">{pick}{camBtn}
                {cam === "on" && <span className="ti-rec"><i />webcam on</span>}
                {oddShape && <span className="ti-fit"><Seg on={fit} set={setFit} of={[["crop", "Cut to fit"], ["pad", "Keep all of it"]]} /></span>}
              </div>
              {wide && <p className="ti-note">The dimmed part isn't looked at: the camera's picture is {whole.view.upright ? "9:16" : "16:9"}, yours has another shape.</p>}
              <div className="ti-found">
                <section className="st-card" aria-live="polite">
                  <header><h3>What it found</h3></header>
                  <Look name="Whole picture" line="solid" on={show.whole} set={(v) => setShow({ ...show, whole: v })} n={whole ? count(whole.found) : null} />
                  {whole && <Time ran={whole.ran} cam={net?.ms[id(SIZES[size].size)]} />}
                  {spots.length > 0 && <Look name={spots.length > 1 ? `${spots.length} close-ups` : "Close-up"} line="dashed" on={show.close} set={(v) => setShow({ ...show, close: v })} n={count(Object.values(near).flatMap((x) => x.found))} boxes={spots.length > 1} />}
                  <p className="ti-note">{spots.length ? "White box: what moved. Blue: what the camera would zoom in on." : "The camera also zooms in on whatever moves. Tap or draw on the picture to say “something moved here”."}</p>
                </section>
                {spots.map((s, i) => <Closeup key={s.id} n={i + 1} near={near[s.id]} sure={sureAt} classes={net?.graph.classes || []} remove={() => setSpot(s.id, null)}
                  cam={near[s.id] ? net?.ms[id(CLOSE[close].size)] : undefined} />)}
              </div>
            </>
          )}
        </div>
        <div className="ti-side">
          {net && nets && (
            <section className="st-card">
              <header><h3>Net</h3><span className="mono muted">time on a T31</span></header>
              <div className="ti-nets" role="radiogroup" aria-label="Net">{nets.map((n) => (
                <button key={n.net} role="radio" aria-checked={n === net} className={n === net ? "on" : ""} onClick={() => setName(n.net)}>
                  <b>{n.net}</b><span className="mono">{n.ms[id(SIZES[size].size)] ? `${ms(n.ms[id(SIZES[size].size)])} ms` : ""}</span>
                  <small>{[role(n, nets), n.big && `score ${n.big.toFixed(1)}`, n.score && `with small objects ${n.score.toFixed(1)}`].filter(Boolean).join(" · ")}</small>
                </button>))}</div>
              <h4>Picture size</h4>
              <Seg on={size} set={setSize} of={SIZES.map((s, i) => [i, <>{s.name}<small>{px(s.size)}</small></>])} />
              <p className="ti-note">On big and medium objects the three score about the same. Accurate mainly finds more small ones.</p>
              <label className="ti-sure"><span>Show boxes from <b>{pct(sureAt)}</b> certainty</span>
                <input type="range" min={0.05} max={0.95} step={0.05} value={sureAt} onChange={(e) => setSure(Number(e.target.value))} aria-label="Certainty" />
                <small>lower finds more, and makes more mistakes</small></label>
            </section>
          )}
          {net && (
            <details className="st-card ti-more"><summary>More choices</summary>
              <h4>Close-up size</h4>
              <Seg on={close} set={setClose} of={CLOSE.map((c, i) => [i, <>{px(c.size)}<small>{c.note}</small></>])} />
              <h4>Run it on</h4>
              <Seg on={only} set={setOnly} of={[["auto", "Graphics chip"], ["cpu", "Processor"]]} />
              {whole?.ran.why && only === "auto" && <p className="ti-note">Running on the processor: {whole.ran.why}.</p>}
              <p className="ti-note">The camera runs a rounded-off copy of this net, so its boxes can differ a little.</p>
            </details>
          )}
        </div>
      </div>
      <About />
    </div>
  );
}

/** the two looks, with one dog's true width in each: 1920x1080 -> 384x224 is 5 times smaller, the close-up is cut at full size */
function Dog({ x, y, k }: { x: number; y: number; k: number }) {
  return <g transform={`translate(${x} ${y}) scale(${k})`} className="dog"><rect x={2} y={4} width={12} height={5} rx={2} /><rect x={12} y={1} width={5} height={5} rx={1.5} /><rect x={3} y={8} width={2} height={5} /><rect x={11} y={8} width={2} height={5} /><path d="M2 5 L-1 2" /></g>;
}
function TwoLooks() {
  return (
    <svg viewBox="0 0 304 146" role="img" aria-label="The camera's picture reaches the net twice: all of it made small, where the dog is 22 pixels wide, and the part that moved cut out at full size, where the dog is 110 pixels wide">
      <defs><marker id="ti-head" viewBox="0 0 8 8" refX={7} refY={4} markerWidth={6} markerHeight={6} orient="auto"><path d="M0 0 L8 4 L0 8 z" className="tip" /></marker></defs>
      <rect x={1} y={32} width={112} height={63} rx={3} className="pic" /><path d="M8 82 H106 M20 82 V56 L38 44 L56 56 V82" className="line" />
      <Dog x={82} y={73} k={0.6} /><rect x={75} y={66} width={26} height={17} className="cut" />
      <text x={57} y={109} textAnchor="middle">the camera's picture</text><text x={57} y={121} textAnchor="middle" className="px">1920 × 1080</text>
      <path d="M116 50 C130 42 134 36 146 33" className="arrow" markerEnd="url(#ti-head)" /><path d="M103 76 C124 86 130 96 146 99" className="arrow" markerEnd="url(#ti-head)" />
      <rect x={150} y={8} width={74} height={42} rx={2} className="pic" /><path d="M155 42 H219 M163 42 V25 L175 17 L187 25 V42" className="line" /><Dog x={204} y={36} k={0.4} />
      <text x={187} y={63} textAnchor="middle">all of it, small: <tspan className="px">22 px</tspan></text>
      <rect x={150} y={78} width={74} height={42} rx={2} className="pic cutline" /><Dog x={170} y={86} k={2} />
      <text x={187} y={133} textAnchor="middle">what moved: <tspan className="px">110 px</tspan></text>
      <path d="M228 31 C240 37 244 44 249 52" className="arrow" markerEnd="url(#ti-head)" /><path d="M228 98 C240 92 244 87 249 79" className="arrow" markerEnd="url(#ti-head)" />
      <rect x={252} y={50} width={46} height={30} rx={5} className="net" /><text x={275} y={69} textAnchor="middle" className="ink">net</text>
    </svg>
  );
}

const REPO = "https://github.com/cristianchelu/thingino-ai";
function About() {
  return (
    <section className="ti-about">
      <h2>What is this?</h2>
      <p>Three small neural nets that find people, cats and dogs, and vehicles. They were made to run on cheap security cameras with an Ingenic T31 chip and the
        open <a href="https://thingino.com">Thingino</a> firmware. This page runs the same nets in your browser.</p>
      <h2>Detect on motion: why there is a close-up</h2>
      <figure className="ti-fig"><TwoLooks /></figure>
      <p>To be fast, the net only gets a small copy of the camera's picture. A dog far down the garden is then 22 pixels wide, too little to recognise. So when
        something moves, the camera also cuts that spot out of its full-size picture, and the dog is 110 pixels wide again. Reading the whole picture at full size would
        be about 24 times the work.</p>
      <p>Here you are the motion sensor: draw a box on your picture where something moved.</p>
      <h2>The numbers</h2>
      <ul>
        <li><b>Score</b> is the average precision (AP50, average of the three classes) on 2,181 pictures from fixed cameras that the nets were not trained on. The first number
          counts objects that cover about 64×64 pixels or more in what the net sees; the second counts small ones too. We also used these pictures to choose between nets, and they
          are our own, so the scores don't compare with scores from elsewhere.</li>
        <li><b>Time on a T31</b> is the net alone, with the video running, in our own runtime, which isn't published. In thingino-ai's open OGX runtime, with the changes linked below, rv_e90 takes 56 ms instead of 53.</li>
      </ul>
      <p className="ti-links"><a href={`${REPO}/releases/tag/model-rv_e90-v1`}>Download rv_e90 for the camera (OGX)</a> · <a href={`${REPO}/tree/models/rv-e90-384x224`}>The code to run it</a> · <a href={`${REPO}/tree/gh-pages`}>Source of this page</a></p>
      <p className="ti-note">The nets' weights are licensed <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>: free to use and change for anything
        non-commercial, with credit and under the same terms.</p>
    </section>
  );
}

function Seg<K extends string | number>({ on, set, of }: { on: K; set: (k: K) => void; of: [K, ReactNode][] }) {
  return <div className="seg ti-seg">{of.map(([k, t]) => <button key={k} className={k === on ? "on" : ""} aria-pressed={k === on} onClick={() => set(k)}>{t}</button>)}</div>;
}

/** `boxes`: several close-ups may show the same object, so its boxes are counted, not the objects */
function Look({ name, line, on, set, n, boxes }: { boxes?: boolean; name: string; line: "solid" | "dashed"; on: boolean; set: (v: boolean) => void; n: (readonly [string, number])[] | null }) {
  return (
    <label className={`ti-look${on ? "" : " off"}`}>
      <input type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} />
      <i className="ti-line" style={{ borderTopStyle: line }} /><span>{name}</span>
      <span className="ti-count">{!n ? "…" : n.length ? n.map(([k, c]) => <span key={k}><i className="swatch" style={{ background: colour(k) }} />{c} {boxes ? `${k} box${c > 1 ? "es" : ""}` : c === 1 ? k : MANY[k] || k}</span>) : <span className="muted">nothing</span>}</span>
    </label>
  );
}

function Time({ ran, cam }: { ran: Ran; cam?: number }) {
  return <div className="ti-time mono"><span title={ran.chip || undefined}>here <b>{ms(ran.ms)} ms</b> {ran.path === "gpu" ? "graphics chip" : "processor"}</span>{cam ? <span>on the camera <b>{ms(cam)} ms</b></span> : null}</div>;
}

/* ------------------------------------------------------------------ the picture */

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
type Drag = { id: number; from: [number, number]; box: Box; how: string; moved: boolean };

function Stage({ pic, live, whole, near, spots, show, sure, classes, setSpot, fresh, busy }: { pic: Pic; live: React.RefObject<HTMLCanvasElement | null>; whole: Whole | null;
  near: Record<number, Near>; spots: Spot[]; show: { whole: boolean; close: boolean }; sure: number; classes: string[]; setSpot: (id: number, b: Box | null) => void; fresh: () => number; busy: boolean }) {
  const box = useRef<HTMLDivElement>(null), svg = useRef<SVGSVGElement>(null), drag = useRef<Drag | null>(null);
  const [wide, setWide] = useState(0);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const o = new ResizeObserver(() => setWide(el.clientWidth));
    o.observe(el); setWide(el.clientWidth);
    return () => o.disconnect();
  }, []);
  const k = pic.w / (wide || pic.w);                               // picture px per screen px: lines and letters keep their size
  const at = (e: { clientX: number; clientY: number }): [number, number] => { const r = svg.current!.getBoundingClientRect();
    return [clamp(((e.clientX - r.left) / r.width) * pic.w, 0, pic.w), clamp(((e.clientY - r.top) / r.height) * pic.h, 0, pic.h)]; };

  const down = (e: React.PointerEvent, s?: Spot, how = "move") => {
    if (e.button) return;
    e.stopPropagation();
    svg.current!.setPointerCapture(e.pointerId);
    const p = at(e);
    drag.current = s ? { id: s.id, from: p, box: s.box, how, moved: false } : { id: fresh(), from: p, box: [...p, ...p], how: "new", moved: false };
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = at(e), dx = x - d.from[0], dy = y - d.from[1];
    if (!d.moved && Math.hypot(dx, dy) < 5 * k) return;
    d.moved = true;
    setSpot(d.id, shift(d.box, d.how, dx, dy, pic, 6 * k));
  };
  const up = () => {
    const d = drag.current;
    drag.current = null;
    if (d && d.how === "new" && !d.moved && whole) {               // a tap: a box that brings it about twice as close
      const s = 3 * whole.view.s0, up = pic.h > pic.w, w = (up ? 128 : 224) / s, h = (up ? 224 : 128) / s, [x, y] = d.from;
      const l = clamp(x - w / 2, 0, Math.max(0, pic.w - w)), t = clamp(y - h / 2, 0, Math.max(0, pic.h - h));
      setSpot(d.id, [l, t, Math.min(pic.w, l + w), Math.min(pic.h, t + h)]);
    }
  };
  const cancel = () => { const d = drag.current; drag.current = null; if (d?.how === "new" && d.moved) setSpot(d.id, null); };
  const key = (e: React.KeyboardEvent, s: Spot) => {
    const step = (e.shiftKey ? 1 : 12) * k, go: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); setSpot(s.id, null); }
    else if (go[e.key]) { e.preventDefault(); e.stopPropagation(); setSpot(s.id, shift(s.box, "move", ...go[e.key], pic, 6 * k)); }
  };

  const win = whole?.view.win;
  const wholeBoxes = show.whole ? whole?.found.filter((d) => d.score >= sure) || [] : [];
  return (
    <div className="ti-stage" ref={box} style={{ aspectRatio: `${pic.w} / ${pic.h}`, maxWidth: `calc(max(300px, 58vh) * ${pic.w / pic.h})` }}>
      {pic.url ? <img src={pic.url} alt="Your picture" draggable={false} /> : <canvas ref={live} width={pic.w} height={pic.h} />}
      <svg ref={svg} viewBox={`0 0 ${pic.w} ${pic.h}`} onPointerDown={(e) => down(e)} onPointerMove={move} onPointerUp={up} onPointerCancel={cancel}>
        {win && <path className="dim" fillRule="evenodd" d={`M0 0H${pic.w}V${pic.h}H0z${rect(win)}`} />}
        {spots.map((s) => near[s.id]?.close.win && <Win key={s.id} r={near[s.id].close.win!} k={k} />)}
        {spots.map((s, i) => { const [x1, y1, x2, y2] = s.box, r = 6 * k;
          return (
            <g key={s.id} className="spot" tabIndex={0} role="group" aria-label={`Something moved here, box ${i + 1}. Arrow keys move it, Delete removes it.`} onKeyDown={(e) => key(e, s)}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} strokeWidth={1.5 * k} onPointerDown={(e) => down(e, s)} />
              {([["nw", x1, y1], ["ne", x2, y1], ["sw", x1, y2], ["se", x2, y2]] as const).map(([h, x, y]) => (
                <g key={h} className={h} onPointerDown={(e) => down(e, s, h)}><circle className="reach" cx={x} cy={y} r={16 * k} /><circle cx={x} cy={y} r={r} strokeWidth={1.5 * k} /></g>))}
              <text x={(x1 + x2) / 2} y={(y1 + y2) / 2} fontSize={13 * k} dominantBaseline="central" textAnchor="middle">{i + 1}</text>
            </g>); })}
        {wholeBoxes.map((d, i) => <Mark key={i} box={d.box} k={k} pic={pic} name={classes[d.cls]} score={d.score} />)}
        {show.close && spots.flatMap((s) => near[s.id]?.found.filter((d) => d.score >= sure).map((d, i) => <Mark key={`${s.id}-${i}`} box={d.box} k={k} pic={pic} name={classes[d.cls]} score={d.score} dash />) || [])}
      </svg>
      {busy && <div className="ti-busy">Looking…</div>}
    </div>
  );
}

const rect = ([x, y, w, h]: Rect) => `M${x} ${y}h${w}v${h}h${-w}z`;
/** a box moved or pulled by one corner, kept inside the picture and never smaller than `min` */
function shift([x1, y1, x2, y2]: Box, how: string, dx: number, dy: number, pic: Pic, min: number): Box {
  if (how === "move") { const x = clamp(dx, -x1, pic.w - x2), y = clamp(dy, -y1, pic.h - y2); return [x1 + x, y1 + y, x2 + x, y2 + y]; }
  if (how === "new") return grow([Math.min(x1, x1 + dx), Math.min(y1, y1 + dy), Math.max(x1, x1 + dx), Math.max(y1, y1 + dy)], pic, min);
  const w = how.includes("w"), n = how.includes("n");
  return [w ? clamp(x1 + dx, 0, x2 - min) : x1, n ? clamp(y1 + dy, 0, y2 - min) : y1, w ? x2 : clamp(x2 + dx, x1 + min, pic.w), n ? y2 : clamp(y2 + dy, y1 + min, pic.h)];
}
function grow([x1, y1, x2, y2]: Box, pic: Pic, min: number): Box {
  const a = Math.min(x1, pic.w - min), b = Math.min(y1, pic.h - min);
  return [a, b, Math.max(x2, a + min), Math.max(y2, b + min)];
}

const Win = ({ r, k }: { r: Rect; k: number }) => <rect className="win" x={r[0]} y={r[1]} width={r[2]} height={r[3]} strokeWidth={1.5 * k} />;

function Mark({ box, k, pic, name, score, dash }: { box: Box; k: number; pic: { w: number; h: number }; name: string; score: number; dash?: boolean }) {
  const x1 = clamp(box[0], 0, pic.w), y1 = clamp(box[1], 0, pic.h), x2 = clamp(box[2], 0, pic.w), y2 = clamp(box[3], 0, pic.h);
  const f = 12 * k, text = `${name} ${pct(score)}`, w = (text.length * 6.5 + 8) * k, h = 17 * k, y = y1 - h >= 0 ? y1 - h : y1, x = clamp(x1 - k, 0, Math.max(0, pic.w - w)), c = colour(name);
  return (
    <g className="mark">
      <rect x={x1} y={y1} width={Math.max(0, x2 - x1)} height={Math.max(0, y2 - y1)} style={{ stroke: c }} strokeWidth={2 * k} strokeDasharray={dash ? `${7 * k} ${5 * k}` : undefined} />
      <rect className="tag" x={x} y={y} width={w} height={h} rx={2 * k} style={{ fill: c }} />
      <text x={x + 4 * k} y={y + h / 2} fontSize={f} dominantBaseline="central">{text}</text>
    </g>
  );
}

/* ------------------------------------------------------------------ one close-up */

function Closeup({ n, near, sure, classes, remove, cam }: { n: number; near?: Near; sure: number; classes: string[]; remove: () => void; cam?: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [W, H] = near?.close.size || [224, 128];
  useEffect(() => {
    if (canvas.current && near?.rgba) canvas.current.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(near.rgba), W, H), 0, 0);
  }, [near, W, H]);
  const on = useMemo(() => near?.found.filter((d) => d.score >= sure) || [], [near, sure]), k = W > H ? 0.75 : 0.62;
  return (
    <section className="st-card ti-close">
      <header><h3>Close-up {n}</h3>{near?.close.win && <span className="mono muted">{near.close.zoom.toFixed(1)}× closer</span>}
        <button className="btn tiny ghost" aria-label={`Remove box ${n}`} onClick={remove}>✕</button></header>
      {near?.close.win ? (
        <>
          <div className={`ti-zoom${W < H ? " tall" : ""}`} style={{ aspectRatio: `${W} / ${H}` }}>
            <canvas ref={canvas} width={W} height={H} />
            <svg viewBox={`0 0 ${W} ${H}`}>{on.map((d, i) => <Mark key={i} box={d.inNet} k={k} pic={{ w: W, h: H }} name={classes[d.cls]} score={d.score} dash />)}</svg>
          </div>
          <p className="ti-note">Exactly what the net gets: {W}×{H} pixels.{on.length ? "" : " It found nothing here."}</p>
          {near.ran && <Time ran={near.ran} cam={cam} />}
        </>
      ) : near ? <p className="ti-note">{near.close.why === "small" ? "No close-up: your picture has no more pixels to show here." : "No close-up: this box is already big enough in the whole picture. Make it smaller."}</p> : <p className="ti-note">Looking…</p>}
    </section>
  );
}
