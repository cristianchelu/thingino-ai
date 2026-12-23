/** The page's side of worker.ts: ask, get a promise. */
import type { Ask, Near, Whole } from "./worker.ts";

type Answer<A extends Ask> = A["do"] extends "open" ? { w: number; h: number } : A["do"] extends "whole" ? Whole : Near;

export class Lab {
  private w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  private open = new Map<number, [(v: never) => void, (e: Error) => void]>();
  private n = 0;
  constructor() {
    this.w.onmessage = (e) => {
      const { id, ok, err } = e.data, p = this.open.get(id);
      this.open.delete(id);
      if (err != null) p?.[1](new Error(err)); else p?.[0](ok as never);
    };
    this.w.onerror = () => { for (const [, no] of this.open.values()) no(new Error("This browser is too old for this page.")); this.open.clear(); };
  }
  ask<A extends Ask>(ask: A): Promise<Answer<A>> {
    const id = ++this.n;
    return new Promise((yes, no) => {
      this.open.set(id, [yes as (v: never) => void, no]);
      this.w.postMessage({ id, ask }, ask.do === "open" && ask.from instanceof ImageBitmap ? [ask.from] : []);
    });
  }
  close() { this.w.terminate(); this.open.clear(); }
}
