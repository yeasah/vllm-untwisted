import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FakeSource, serve } from "../test-setup";
import { Guide } from "./Guide";

const point = (dtype: string, context: number, slowdown: number, feasible: boolean,
               why: string | null = feasible ? null : "too slow") => ({
  kv_cache_dtype: dtype, context, feasible, why, token_ms: 15, slowdown, vram_share: 0.5,
  kv_tokens: null, measured: false,
});

interface Asked { at_least: { context: number }; at_most: { slowdown: number };
                  exclude: { kv_cache_dtype?: string[] } }

function setup({ toolParser = false } = {}) {
  serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", ...(toolParser ? { tool_parser: "x" } : {}),
                             entries: { quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }] } }]);
  serve("/api/box", {
    gpus: [{ index: 0, total_gib: 15.9, name: "RTX" }],
    slots: [{ id: "slot_a", name: "card0", gpus: [0], vram_gib: 15.5 }],
    memory: { total_gib: 40.9, available_gib: 36.3, limit_gib: null },
    observations: { "link:gpu0": { uva_gbps: 23.7, observed_at: "now" } },
  });
  serve("/api/revisions?model=Org%2FM&quant=EXL3", { quant: "EXL3", repo: "org/m",
    revisions: [{ revision: "4.0bpw", cached: true }] });
  serve("/api/facts?repo=org%2Fm&revision=4.0bpw", { summary: {
    architecture: "M", experts: 256, experts_per_token: 8, max_position_embeddings: 262144,
    weights_gib: 20.1, vram_gib: 18.7, vision_gib: 0 } });
  serve("/api/surveys", { id: "int_s", slot: "card0", model: "Org/M" });
  serve("/api/surveys/int_s", { id: "int_s", state: "done", model: "Org/M", slot: "card0",
                                error: null, attempts: [] });
  serve("/api/intents", { id: "int_new", handle: "coder", name: "coder" });
  const asked: Asked[] = [];
  const created: Record<string, unknown>[] = [];
  const original = globalThis.fetch;
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/surveys/int_s/evaluate") {
      const b = JSON.parse(String(init?.body)) as Asked;
      asked.push(b);
      const only = b.exclude.kv_cache_dtype?.length === 3;
      const ok = b.at_most.slowdown >= 0.05;
      const pts = [point("auto", 32768, 0.05, ok && !only), point("auto", 65536, 0.08, ok && !only),
                   point("nvfp4", 65536, 0.04, ok)];
      return new Response(JSON.stringify({
        points: pts,
        choice: ok ? (only ? pts[2] : pts[0]) : null,
        compromises: ok ? [] : [{ bound: "slowdown", from: 0.03, to: 0.05, with: "auto",
                                 detail: "at most 5% slower, with auto KV" }],
      }));
    }
    if (path === "/api/intents" && init?.method === "POST") created.push(JSON.parse(String(init.body)));
    return original(path, init);
  });
  return { asked, created };
}

async function surveyed() {
  render(<Guide />);
  const select = async (label: RegExp, value: string) => {
    const el = (await screen.findByText(label)).closest("label")!.querySelector("select")!;
    await waitFor(() => expect([...el.options].some((o) => o.value === value)).toBe(true));
    fireEvent.change(el, { target: { value } });
  };
  await select(/^Model/, "Org/M");
  await select(/^Quant/, "EXL3");
  expect(await screen.findByText(/18.7 GiB of weights/)).toBeTruthy();
  fireEvent.click(await screen.findByText("Survey this slot"));
  await waitFor(() => expect(screen.getByText("cancel")).toBeTruthy());
  act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
  expect(await screen.findByText(/^Chosen:/)).toBeTruthy();
}

beforeEach(() => sessionStorage.clear());

describe("guide", () => {
  it("re-evaluates as bounds change, and applies a compromise", async () => {
    const { asked } = setup();
    await surveyed();
    const slider = screen.getByText(/^At most .* slower than resident$/).closest("label")!.querySelector("input")!;
    fireEvent.change(slider, { target: { value: "3" } });
    fireEvent.click(await screen.findByText("at most 5% slower, with auto KV"));
    expect(await screen.findByText(/^Chosen:/)).toBeTruthy();
    expect(asked.at(-1)!.at_most.slowdown).toBe(0.05);
  });

  it("chooses a cell directly, as bounds that choose it, and unpins back", async () => {
    const { asked } = setup();
    await surveyed();
    fireEvent.click(screen.getAllByText("4%")[0]);            // nvfp4 at 64K
    expect(await screen.findByText(/Chosen by hand: 4-bit nvfp4 at 64K/)).toBeTruthy();
    await waitFor(() => expect(asked.at(-1)!.at_least.context).toBe(65536));
    expect(asked.at(-1)!.exclude.kv_cache_dtype).toEqual(["auto", "fp8", "turboquant_4bit_nc"]);
    fireEvent.click(screen.getByText("unpin"));
    await waitFor(() => expect(asked.at(-1)!.at_least.context).toBe(32768));
    expect(asked.at(-1)!.exclude.kv_cache_dtype ?? []).toEqual([]);
  });

  it("offers only what the model can do, and keeps an intent by its handle alone", async () => {
    const { created } = setup();
    await surveyed();
    expect(screen.queryByText("tools")).toBeNull();          // no tool parser catalogued
    expect(screen.queryByText("vision")).toBeNull();         // no vision tower
    const handle = screen.getByPlaceholderText("e.g. coder");
    fireEvent.change(handle, { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create intent"));
    await waitFor(() => expect(created.length).toBe(1));
    expect(created[0]).toMatchObject({ handle: "coder", name: "coder" });
  });

  it("lets a number be cleared and retyped", async () => {
    setup();
    await surveyed();
    const seqs = screen.getByText(/^Most requests at once/).closest("label")!.querySelector("input")!;
    fireEvent.change(seqs, { target: { value: "" } });
    expect(seqs.value).toBe("");                              // not snapped back mid-edit
    fireEvent.change(seqs, { target: { value: "1" } });
    const reserve = screen.getByText(/^Of those, at full context/).closest("label")!.querySelector("input")!;
    expect(reserve.disabled).toBe(true);                      // one request: one session
  });
});

describe("guide, before and around a survey", () => {
  it("says what is wrong with a handle where it is typed, and will not submit it", async () => {
    setup();
    await surveyed();
    const handle = screen.getByPlaceholderText("e.g. coder");
    fireEvent.change(handle, { target: { value: "my coder" } });
    expect(screen.getByText(/letters, digits/)).toBeTruthy();
    expect((screen.getByText("Create intent") as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(handle, { target: { value: "my-coder" } });
    expect(screen.queryByText(/letters, digits/)).toBeNull();
  });

  it("asks what a model can do only once a revision says", async () => {
    setup({ toolParser: true });
    render(<Guide />);
    const el = (await screen.findByText(/^Model/)).closest("label")!.querySelector("select")!;
    await waitFor(() => expect([...el.options].some((o) => o.value === "Org/M")).toBe(true));
    fireEvent.change(el, { target: { value: "Org/M" } });
    expect(screen.queryByText("tools")).toBeNull();          // no quant yet: nothing known
    const q = (await screen.findByText(/^Quant/)).closest("label")!.querySelector("select")!;
    await waitFor(() => expect([...q.options].some((o) => o.value === "EXL3")).toBe(true));
    fireEvent.change(q, { target: { value: "EXL3" } });
    expect(await screen.findByText("tools")).toBeTruthy();   // a tool parser catalogued
  });
});

describe("guide defaults", () => {
  it("starts with tools, reasoning and four requests at once", async () => {
    const { created } = setup({ toolParser: true });
    await surveyed();
    expect((screen.getByText("tools").querySelector("input") as HTMLInputElement).checked).toBe(true);
    const seqs = screen.getByText(/^Most requests at once/).closest("label")!.querySelector("input")!;
    expect(seqs.value).toBe("4");
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create intent"));
    await waitFor(() => expect(created.length).toBe(1));
    const req = created[0].requirements as { features: { tools: boolean; reasoning: boolean };
                                             at_least: { sequences: number } };
    expect(req.features.tools).toBe(true);
    expect(req.features.reasoning).toBe(false);               // no reasoning parser catalogued
    expect(req.at_least.sequences).toBe(4);
  });
});
