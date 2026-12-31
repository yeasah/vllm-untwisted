import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FakeSource, serve } from "../test-setup";
import { Guide } from "./Guide";

const point = (dtype: string, context: number, slowdown: number, feasible: boolean,
               why: string | null = feasible ? null : "too slow") => ({
  kv_cache_dtype: dtype, context, feasible, why, token_ms: 15, slowdown, vram_share: 0.5,
  kv_tokens: null, measured: false,
});

interface Asked { at_least: { context: number }; at_most: { slowdown: number };
                  exclude: { kv_cache_dtype?: string[] };
                  priorities?: { attribute: string; target?: unknown }[]; floor_context?: number | null }

function setup({ toolParser = false, specModels = undefined as unknown[] | undefined } = {}) {
  serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", ...(toolParser ? { tool_parser: "x" } : {}),
                             ...(specModels ? { spec_models: specModels } : {}),
                             entries: { quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }] } }]);
  serve("/api/box", {
    gpus: [{ index: 0, total_gib: 15.9, name: "RTX" }],
    slots: [{ id: "slot_a", name: "card0", gpus: [0], vram_gib: 15.5 }],
    memory: { total_gib: 40.9, available_gib: 36.3, limit_gib: null },
    observations: { "link:gpu0": { uva_gbps: 23.7, observed_at: "now" } },
  });
  serve("/api/quants?model=Org%2FM", [{ id: "cat_q", name: "EXL3", repo: "org/m", family: "exl3",
    revisions: [{ revision: "4.0bpw", bits: 4, cached: true }, { revision: "3.0bpw", bits: 3, cached: false }] }]);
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
        items: ok && b.priorities ? [
          { n: 1, item: b.priorities[0], said: "context 32K", achieved: 32768,
            achieved_said: "32,768 tokens", met: true, estimated: false },
          { n: 2, item: b.priorities[1], said: "quality default bpw", achieved: 3,
            achieved_said: "3 bpw", met: false, estimated: false }] : undefined,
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
    const el = (await screen.findByText(label, { selector: "label" })).querySelector("select")!;
    await waitFor(() => expect([...el.options].some((o) => o.value === value)).toBe(true));
    fireEvent.change(el, { target: { value } });
  };
  await chooseModel();
  fireEvent.click(await screen.findByText("choose one quant exactly instead"));
  await select(/^Quant/, "EXL3");
  expect(await screen.findByText(/18.7 GiB of weights/)).toBeTruthy();
  fireEvent.click(await screen.findByText("Survey this slot"));
  await waitFor(() => expect(screen.getByText("cancel")).toBeTruthy());
  act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
  expect(await screen.findByText(/^Chosen:/)).toBeTruthy();
}

beforeEach(() => sessionStorage.clear());

/** The model, chosen from the list on the Model pane. */
async function chooseModel(name = "M") {
  fireEvent.click((await screen.findByText(name, { selector: ".modellist b" })).closest("button")!);
}

describe("guide", () => {
  it("chooses a cell directly, as bounds that choose it, and unpins back", async () => {
    const { asked } = setup();
    await surveyed();
    fireEvent.click(screen.getAllByText("96%")[0]);           // nvfp4 at 64K, 96% of base
    expect(await screen.findByText(/Chosen by hand: 4-bit nvfp4 at 64K/)).toBeTruthy();
    await waitFor(() => expect(asked.at(-1)!.at_least.context).toBe(65536));
    expect(asked.at(-1)!.exclude.kv_cache_dtype).toEqual(["auto", "manifold_5b5b_fp16", "fp8", "int8_per_token_head", "manifold_4b4b",
      "turboquant_4bit_nc", "manifold_2b2b"]);
    // The list's floor raised to the cell's context, as the bounds' was.
    expect(asked.at(-1)!.floor_context).toBe(65536);
    fireEvent.click(screen.getByText("unpin"));
    await waitFor(() => expect(asked.at(-1)!.at_least.context).toBe(32768));
    expect(asked.at(-1)!.floor_context).toBeNull();
    expect(asked.at(-1)!.exclude.kv_cache_dtype ?? []).toEqual([]);
  });

  it("previews by the list: each item met or short at the choice", async () => {
    const { asked } = setup();
    await surveyed();
    expect(asked.at(-1)!.priorities?.[0]).toEqual({ attribute: "context", target: 32768 });
    expect(await screen.findByText("32,768 tokens")).toBeTruthy();
    expect(screen.getByText("3 bpw").closest("li")!.className).toBe("short");
  });

  it("offers only what the model can do, and keeps an intent by its handle alone", async () => {
    const { created } = setup();
    await surveyed();
    expect(screen.queryByText("use tools", { selector: "label" })).toBeNull();          // no tool parser catalogued
    expect(screen.queryByText("take images", { selector: "label" })).toBeNull();         // no vision tower
    const handle = screen.getByPlaceholderText("e.g. coder");
    fireEvent.change(handle, { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect(created[0]).toMatchObject({ handle: "coder", name: "coder" });
  });

  it("starts the handle as the model's part of its name, and keeps one typed", async () => {
    setup();
    await surveyed();
    const handle = screen.getByPlaceholderText("e.g. coder") as HTMLInputElement;
    expect(handle.value).toBe("M");                           // Org/M: the model's part
    fireEvent.change(handle, { target: { value: "M-chat" } });
    expect(handle.value).toBe("M-chat");
  });

  it("lets a number be cleared and retyped", async () => {
    setup();
    await surveyed();
    const host = screen.getByText(/^Host RAM for offloaded weights/).closest("label")!.querySelector("input")!;
    fireEvent.change(host, { target: { value: "" } });
    expect(host.value).toBe("");                              // not snapped back mid-edit
    fireEvent.change(host, { target: { value: "8" } });
    expect(host.value).toBe("8");
  });
});

describe("guide, before and around a survey", () => {
  it("says what is wrong with a handle where it is typed, and will not submit it", async () => {
    setup();
    await surveyed();
    const handle = screen.getByPlaceholderText("e.g. coder");
    fireEvent.change(handle, { target: { value: "my coder" } });
    expect(screen.getByText(/letters, digits/)).toBeTruthy();
    expect((screen.getByText("Create it") as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(handle, { target: { value: "my-coder" } });
    expect(screen.queryByText(/letters, digits/)).toBeNull();
  });

  it("offers what a model can do as soon as it is chosen", async () => {
    setup({ toolParser: true });
    render(<Guide />);
    expect(screen.queryByText("use tools", { selector: "label" })).toBeNull();          // no model yet: nothing known
    await chooseModel();
    expect(await screen.findByText("use tools", { selector: "label" })).toBeTruthy();   // a tool parser catalogued
  });
});

describe("guide defaults", () => {
  it("starts with tools, reasoning and four requests at once", async () => {
    const { created } = setup({ toolParser: true });
    await surveyed();
    expect((screen.getByText("use tools", { selector: "label" }).querySelector("input") as HTMLInputElement).checked).toBe(true);
    expect(screen.getByText(/4 at once, sharing 1× the KV/)).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    const req = created[0].requirements as { features: { tools: boolean; reasoning: boolean };
                                             at_least: { sequences: number } };
    expect(req.features.tools).toBe(true);
    expect(req.features.reasoning).toBe(false);               // no reasoning parser catalogued
    expect(req.at_least.sequences).toBe(4);
    // And the list a new intent starts with (docs/design/priorities.md).
    expect((req as unknown as { priorities: { attribute: string }[] }).priorities.map((p) => p.attribute))
      .toEqual(["context", "quality", "performance", "concurrency", "kv_precision", "context"]);
  });
});

// -- choosing the quant by evals ---------------------------------------------------------

const evalMember = (label: string, quant: { id: string; name: string } | null, family: string | null,
                    vram: number, kld: number, retention: number) => ({
  label, repo: label.slice(4).split("@")[0], revision: label.split("@")[1], engine: "exllamav3",
  vram_gib: vram, kld: { agentic: kld, chat: kld }, retention, retention_interval: null,
  confident_errors: 0.01, confident_errors_interval: null, quant, family, stale: false,
});

const choice = (revision: string, kld: number) => ({
  quant_id: "cat_q", quant: "EXL3", revision, quality: kld, higher_is_better: false, band: kld / 10,
  scores: { label: `ref:org/m@${revision}`, kld }, stale: false,
});

function setupEvals() {
  setup();
  const q = { id: "cat_q", name: "EXL3" };
  serve("/api/evals?model=Org%2FM", { available: true, model: "Org/M", checkpoints: [
    evalMember("ref:org/m@4.0bpw", q, "exl3", 12, 0.004, 0.95),
    evalMember("ref:org/m@3.0bpw", q, "exl3", 9, 0.014, 0.89),
    evalMember("ref:other/M-GGUF@Q4_K_M", null, null, 15, 0.006, 0.94),
  ] });
  serve("/api/surveys/int_s", { id: "int_s", state: "done", model: "Org/M", slot: "card0",
                                error: null, attempts: [], quants: [choice("4.0bpw", 0.004)] });
  const selects: { select: { limits: unknown[] } }[] = [];
  const evaluated: { select?: unknown; quants?: string[] | null }[] = [];
  const surveyed_: { requirements: { select: { limits: unknown[] } } }[] = [];
  const created: { requirements: { quant: string; revision: string; select: unknown } }[] = [];
  const previous = globalThis.fetch;
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    if (path === "/api/quants/select") {
      selects.push(body);
      const strict = body.select.limits.length > 0;
      return new Response(JSON.stringify({
        choices: strict ? [choice("4.0bpw", 0.004)] : [choice("4.0bpw", 0.004), choice("3.0bpw", 0.014)],
        left: strict ? [{ label: "ref:org/m@3.0bpw", why: "kld" }] : [], why: null }));
    }
    if (path === "/api/surveys" && init?.method === "POST") surveyed_.push(body);
    if (path === "/api/intents" && init?.method === "POST") created.push(body);
    if (path === "/api/surveys/int_s/evaluate") {
      evaluated.push(body);
      const pts = [
        { ...point("nvfp4", 32768, 0, true), quant: "EXL3@4.0bpw", quality: 0.004, kv_tokens: 34000, slowdown: null },
        { ...point("fp8", 32768, 0, true), quant: "EXL3@3.0bpw", quality: 0.014, kv_tokens: 59000, slowdown: null },
      ].filter((p) => !body.quants || body.quants.includes(p.quant));
      return new Response(JSON.stringify({ points: pts, choice: pts[0], compromises: [] }));
    }
    return previous(path, init);
  });
  return { selects, evaluated, surveyed_, created };
}

describe("guide, choosing the quant by evals", () => {
  it("rules by the eval set where there is one, every quant of the family, and names a cell chosen by hand", async () => {
    const { selects, evaluated, surveyed_, created } = setupEvals();
    render(<Guide />);
    await chooseModel();
    // No floor and no limit: how good a quant to reach for is the priorities'.
    await waitFor(() => expect(selects.at(-1)!.select).toMatchObject({ by: "evals", family: "exl3", limits: [] }));
    expect(screen.queryByText("by quality evals")).toBeNull();
    expect(document.querySelector("svg.qchart")).toBeNull();
    fireEvent.click(screen.getByText("Survey this slot"));
    await waitFor(() => expect(surveyed_.length).toBe(1));
    expect(surveyed_[0].requirements.select.limits).toEqual([]);
    act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
    expect(await screen.findByText(/^Chosen:/)).toBeTruthy();
    // The quant table shows each quant; a cell of one chosen by hand names it exactly.
    fireEvent.click(screen.getByText("EXL3@3.0bpw"));
    fireEvent.click(await screen.findByText("58K tok"));
    await waitFor(() => expect(evaluated.at(-1)!.quants).toEqual(["EXL3@3.0bpw"]));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect(created[0].requirements).toMatchObject({ quant: "EXL3", revision: "3.0bpw", select: null });
  });
});

describe("guide, a rule across the family", () => {
  async function opened() {
    render(<Guide />);
    await chooseModel();
  }

  it("takes every quant of the family, unless narrowed to some of its lines", async () => {
    const { selects } = setupEvals();
    serve("/api/quants?model=Org%2FM", [
      { id: "cat_q", name: "EXL3", repo: "org/m", family: "exl3",
        revisions: [{ revision: "4.0bpw", bits: 4, cached: true }] },
      { id: "cat_sc", name: "EXL3-SC", repo: "org/m", family: "exl3",
        revisions: [{ revision: "SC_3.0bpw_H4", bits: 3, cached: false }] },
    ]);
    await opened();
    await waitFor(() => expect(selects.at(-1)!.select).not.toHaveProperty("quants"));
    expect(screen.queryByText(/^At least$/)).toBeNull();
    fireEvent.click((await screen.findByText(/^EXL3-SC/)).closest("label")!.querySelector("input")!);
    await waitFor(() => expect(selects.at(-1)!.select).toMatchObject({ quants: ["cat_q"] }));
  });

  it("starts one survey however fast the button is pressed", async () => {
    const { surveyed_ } = setupEvals();
    await opened();
    const button = await screen.findByText("Survey this slot");
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(button);
    fireEvent.click(button);
    await waitFor(() => expect(surveyed_.length).toBe(1));
    await new Promise((r) => setTimeout(r, 50));
    expect(surveyed_.length).toBe(1);
  });
});

describe("guide, what the catalogue says of a model", () => {
  it("starts the use where its publisher positions it, and says where it is practical", async () => {
    const { selects } = setupEvals();
    serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", use: "agentic", min_vram: 24,
                               entries: { quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }] } }]);
    render(<Guide />);
    await chooseModel();
    expect(await screen.findByText(/Practical on a 24 GB card or larger\. Positioned for agent work/)).toBeTruthy();
    expect(await screen.findByText(/card0 has 15.5 GiB; Org\/M is practical on 24 GB or more/)).toBeTruthy();
    await waitFor(() => expect(selects.at(-1)!.select).toMatchObject({ use: "agentic" }));
  });

  it("starts a model positioned for nothing in particular at conversation", async () => {
    const { selects } = setupEvals();
    render(<Guide />);
    await chooseModel();
    expect(await screen.findByText(/Small enough for any card that runs the appliance/)).toBeTruthy();
    await waitFor(() => expect(selects.at(-1)!.select).toMatchObject({ use: "chat" }));
  });
});

describe("guide, modes", () => {
  const MiB = 2 ** 20;
  function withModes(facts: Record<string, unknown> = {}) {
    const asked = setupEvals();
    serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", use: "agentic", entries: {
      quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }],
      mode: [{ id: "mode_fast", name: "Fast", lora: "lora_fast", description: "quick answers" },
             { id: "mode_deep", name: "Deep", lora: "lora_deep" },
             { id: "mode_plain", name: "Instruct", sampling: "s1" }],
      lora: [{ id: "lora_fast", name: "Fast" }, { id: "lora_deep", name: "Deep" }] } }]);
    serve("/api/loras?model=Org%2FM", {
      loras: [{ id: "lora_fast", name: "Fast", repo: "org/fast", rank: 24, downloaded: false, error: null },
              { id: "lora_deep", name: "Deep", repo: "org/deep", rank: 8, downloaded: true, error: null }],
      ranks: [1, 8, 16, 32, 64], bytes_per_rank: { attention: 10 * MiB, mlp: 6 * MiB },
      refused: { exl3: "LoRA is refused on EXL3 MoE models" } });
    serve("/api/facts?repo=org%2Fm&revision=4.0bpw", { summary: {
      architecture: "M", experts: null, experts_per_token: null, max_position_embeddings: 262144,
      weights_gib: 8, vram_gib: 8, vision_gib: 0, ...facts } });
    return asked;
  }
  async function opened() {
    render(<Guide />);
    await chooseModel();
  }

  it("says a LoRA mode's rank and cost, surveys with it, and keeps it on the intent", async () => {
    const { surveyed_, created } = withModes();
    await opened();
    expect(await screen.findByText(/A LoRA adapter \(Fast\) of rank 24, not downloaded yet/)).toBeTruthy();
    expect(screen.getByText("LoRA r24")).toBeTruthy();
    fireEvent.click(screen.getByText("Fast", { selector: ".modeitem b" }).closest("label")!.querySelector("input")!);
    // Rank 24 is reserved as 32: 32 x 16 MiB.
    expect(await screen.findByText(/Largest rank 24, so vLLM reserves rank 32. LoRA buffers take about 0.50 GiB/)).toBeTruthy();
    const button = await screen.findByText("Survey this slot");
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(button);
    await waitFor(() => expect(surveyed_.length).toBe(1));
    expect((surveyed_[0] as unknown as { modes: string[] }).modes).toEqual(["mode_fast"]);
    act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
    // LoRAs in one batch are concurrency's, in the priorities: one adapter, nothing to mix.
    const editConcurrency = () => {
      fireEvent.click(screen.getByText(/· Priorities$/));
      fireEvent.click(screen.getByLabelText("edit concurrency"));
      return screen.getByRole("dialog", { name: "Concurrency" });
    };
    expect(within(editConcurrency()).queryByLabelText("LoRAs in one batch")).toBeNull();
    fireEvent.click(within(screen.getByRole("dialog")).getByText("Done"));
    fireEvent.click(screen.getByText(/· Modes$/));
    fireEvent.click(screen.getByText("Deep", { selector: ".modeitem b" }).closest("label")!.querySelector("input")!);
    const batch = within(editConcurrency()).getByLabelText("LoRAs in one batch") as HTMLInputElement;
    expect(batch.max).toBe("2");                            // two adapters, four sequences
    fireEvent.change(batch, { target: { value: "2" } });
    fireEvent.click(within(screen.getByRole("dialog")).getByText("Done"));
    fireEvent.click(screen.getByText(/· Modes$/));
    expect(await screen.findByText(/about 1.0 GiB of VRAM for 2 adapters in one batch/)).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    const made = created[0] as unknown as { modes: unknown; requirements: {
      at_least: { loras: number }; priorities: { attribute: string; target?: { loras?: number } }[] } };
    expect(made.modes).toEqual([{ mode: "mode_fast" }, { mode: "mode_deep" }]);
    expect(made.requirements.priorities.find((p) => p.attribute === "concurrency")!.target!.loras).toBe(2);
    expect(made.requirements.at_least.loras).toBe(2);
  });

  it("browses the hub index's LoRAs beside the catalogue's, and names a chosen one to make it", async () => {
    const { surveyed_, created } = withModes();
    const lora = { downloads: 10, likes: 1, trending: 0, created: 20700, modified: 20710, path: "adapter_config.json",
                   rank: 16, template: null, routed_experts: false, embed: false, mode: null, refused: {} };
    serve("/api/hub-loras?model=Org%2FM", { available: true, stale: null, loras: [
      { ...lora, repo: "org/M-Terse-LoRA", name: "Terse", category: "work", trending: 9, template: "own" },
      { ...lora, repo: "else/M-Head", name: "Head", category: "other", embed: true,
        refused: { all: "it adapts the embeddings or the head" } },
      { ...lora, repo: "org/M-Chosen", name: "Chosen", category: "work", mode: "mode_chosen" },
    ] });
    await opened();
    // One list at a time: the hub's behind a tab of its own -- and the detail beside goes
    // with the tab, not left showing the other's.
    fireEvent.click(await screen.findByText("From the hub (3)"));
    expect(document.querySelector(".modes .modeldetail h3")).toBeNull();
    // What cannot be served here is left out unless asked for, and then cannot be chosen.
    expect(screen.queryByText("Head", { selector: ".modeitem b" })).toBeNull();
    fireEvent.click(screen.getByText("only what can be served here"));
    const head = (await screen.findByText("Head", { selector: ".modeitem b" })).closest(".modeitem")!.querySelector("input")!;
    expect(head.disabled).toBe(true);
    fireEvent.click(screen.getByText("work 2"));
    expect(screen.queryByText("Head", { selector: ".modeitem b" })).toBeNull();
    const terse = screen.getByText("Terse", { selector: ".modeitem b" });
    // Looking at one does not choose it.
    fireEvent.click(terse);
    expect(await screen.findByText(/brings a chat template of its own/)).toBeTruthy();
    expect((terse.closest(".modeitem")!.querySelector("input") as HTMLInputElement).checked).toBe(false);
    fireEvent.click(terse.closest(".modeitem")!.querySelector("input")!);
    fireEvent.click(screen.getByText("Chosen", { selector: ".modeitem b" }).closest(".modeitem")!.querySelector("input")!);
    expect(await screen.findByText(/Largest rank 16/)).toBeTruthy();
    const button = await screen.findByText("Survey this slot");
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(button);
    await waitFor(() => expect(surveyed_.length).toBe(1));
    expect((surveyed_[0] as unknown as { modes: string[] }).modes).toEqual(["hub:org/M-Terse-LoRA", "mode_chosen"]);
    act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    expect(await screen.findByText(/modes Terse, Chosen/)).toBeTruthy();
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect((created[0] as unknown as { modes: unknown }).modes)
      .toEqual([{ mode: "hub:org/M-Terse-LoRA" }, { mode: "mode_chosen" }]);
  });

  it("runs a hub LoRA's own template only when asked, beside what it changes", async () => {
    withModes();
    const terse = { repo: "org/M-Terse-LoRA", name: "Terse", category: "work", downloads: 10, likes: 1,
                    trending: 9, created: 20700, modified: 20710, path: "adapter_config.json", rank: 16,
                    template: "own", template_applied: false, routed_experts: false, embed: false,
                    mode: null, refused: {} };
    serve("/api/hub-loras?model=Org%2FM", { available: true, stale: null, loras: [terse] });
    serve("/api/chat-templates/compare?model=Org%2FM&repo=org%2FM-Terse-LoRA", {
      base: { text: "<s>\n{{ m }}\nend", repo: "Org/M", revision: "ba5e", path: "chat_template.jinja", pinned: true },
      other: { text: "<s>\nYou obey org.\n{{ m }}\nend", repo: "org/M-Terse-LoRA", revision: "feed",
               path: "chat_template.jinja", pinned: false } });
    const put: unknown[] = [];
    const original = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/hub-loras/template" && init?.method === "PUT") {
        put.push(JSON.parse(String(init.body)));
        serve("/api/hub-loras?model=Org%2FM", { available: true, stale: null,
                                                 loras: [{ ...terse, mode: "mode_terse", template_applied: true }] });
        return new Response(JSON.stringify({ mode: "mode_terse", template_applied: true }));
      }
      return original(path, init);
    });
    await opened();
    fireEvent.click(await screen.findByText("From the hub (1)"));
    expect(screen.getByText(/choosing\s+one trusts whoever published it/)).toBeTruthy();
    fireEvent.click(screen.getByText("Terse", { selector: ".modeitem b" }));
    expect(await screen.findByText(/can change what the model does in any way at all/)).toBeTruthy();
    expect(screen.getByText(/A chat template is a program/)).toBeTruthy();
    const run = screen.getByText("Run this adapter's chat template").querySelector("input")!;
    expect(run.checked).toBe(false);
    fireEvent.click(screen.getByText("Compare with the base model's template"));
    expect(await screen.findByText("1 lines added, 0 removed.")).toBeTruthy();
    expect(screen.getByText(/You obey org\./).closest("div")!.className).toBe("diffadd");
    fireEvent.click(run);
    await waitFor(() => expect(put).toEqual([{ model: "Org/M", repo: "org/M-Terse-LoRA", on: true }]));
    await waitFor(() => expect((screen.getByText("Run this adapter's chat template")
      .querySelector("input") as HTMLInputElement).checked).toBe(true));
  });

  it("offers no LoRA mode where the quants cannot take one", async () => {
    withModes({ experts: 128, experts_per_token: 8 });
    await opened();
    const fast = (await screen.findByText("Fast", { selector: ".modeitem b" })).closest("label")!.querySelector("input")!;
    await waitFor(() => expect(fast.disabled).toBe(true));
    expect(screen.getByText(/Not with these quants: LoRA is refused on EXL3 MoE models/)).toBeTruthy();
    expect(screen.getByText("Instruct", { selector: ".modeitem b" }).closest("label")!.querySelector("input")!.disabled).toBe(false);
  });
});

describe("guide, as panes", () => {
  const shown = () => document.querySelector("section.pane:not([hidden])")!.getAttribute("aria-label");

  it("goes pane by pane once there is a model, and offers modes only where there are any", async () => {
    setup();
    render(<Guide />);
    expect(shown()).toBe("model");
    expect((screen.getByText("2 · Use") as HTMLButtonElement).disabled).toBe(true);
    await chooseModel();
    expect(screen.queryByText(/· Modes$/)).toBeNull();            // this model has none
    fireEvent.click(screen.getAllByText("Use →")[0]);
    expect(shown()).toBe("use");
    fireEvent.click(screen.getByText(/· Priorities$/));
    expect(shown()).toBe("priorities");
    fireEvent.click(screen.getByText(/· Fit$/));
    expect(shown()).toBe("fit");
    fireEvent.click(screen.getAllByText("← Advanced").find((b) => !b.closest("[hidden]"))!);
    expect(shown()).toBe("advanced");
  });
});

describe("model card", () => {
  it("is sanitized, and its relative links point at the hub", async () => {
    const { render: card } = await import("../components/ModelCard");
    const html = card("# M\n\n<script>alert(1)</script><img src=\"fig.png\" onerror=\"x()\">\n\n"
                      + "See [cfg](config.json) and [web](https://example.com).", "Org/M");
    expect(html).not.toMatch(/script|onerror/);
    expect(html).toContain('src="https://huggingface.co/Org/M/resolve/main/fig.png"');
    expect(html).toContain('href="https://huggingface.co/Org/M/blob/main/config.json"');
    expect(html).toMatch(/href="https:\/\/example.com"[^>]*target="_blank"/);
  });
});

describe("model card tags", () => {
  it("are the hub's: what it does and loads with, its own, then data, language, license", async () => {
    const { cardTags } = await import("../components/ModelCard");
    expect(cardTags({ license: ["mit"], tags: ["lora", "roleplay", "lora"], library_name: ["peft"],
                      datasets: ["org/chats"], language: ["en"], pipeline_tag: ["text-generation"] }))
      .toEqual(["text-generation", "peft", "lora", "roleplay", "dataset: org/chats", "language: en", "license: mit"]);
  });
});

describe("model card alerts", () => {
  it("renders a [!Note] quote as a note", async () => {
    const { render: card } = await import("../components/ModelCard");
    const html = card("> [!Note]\n> Weights in the Transformers format.", "Org/M");
    expect(html).toContain('class="alert alert-note"');
    expect(html).toContain('<p class="alert-title">Note</p>');
    expect(html).not.toContain("[!Note]");
  });
});

describe("guide, a draft from before", () => {
  it("forgets a slot that no longer exists", async () => {
    sessionStorage.setItem("untwisted.guide", JSON.stringify({ slot: "Half_GPU" }));
    const { surveyed_ } = setupEvals();
    render(<Guide />);
    await chooseModel();
    const slot = (await screen.findByText(/^Slot/)).closest("label")!.querySelector("select")!;
    await waitFor(() => expect(slot.value).toBe("card0"));
    const button = await screen.findByText("Survey this slot");
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(button);
    await waitFor(() => expect(surveyed_.length).toBe(1));
    expect((surveyed_[0] as unknown as { slot: string }).slot).toBe("card0");
  });

  it("drops what another model's data chose, and starts a new model afresh", async () => {
    sessionStorage.setItem("untwisted.guide", JSON.stringify({
      model: "Org/M", quantMode: "evals", minBits: 5.5, lines: ["cat_elsewhere"],
      rule: { family: "exl3", use: "agentic", rank_by: "kld",
              limits: [{ metric: "kld", no_worse_than: "ref:gone/X@Q4" },
                       { metric: "retention", at_least: 0.9 }] } }));
    const { selects } = setupEvals();
    render(<Guide />);
    await waitFor(() => expect(selects.length).toBeGreaterThan(0));
    // Limits and floors are the priorities' now: none sent, whatever a draft carried.
    await waitFor(() => expect(selects.at(-1)!.select).toEqual(
      { by: "evals", family: "exl3", use: "agentic", rank_by: "kld", limits: [] }));
    const saved = JSON.parse(sessionStorage.getItem("untwisted.guide")!);
    expect([saved.minBits, saved.lines]).toEqual([0, null]);
  });
});

describe("guide, a mode in focus", () => {
  it("shows a sampling mode's values, and refuses an adapter of the routed experts", async () => {
    setupEvals();
    serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", entries: {
      quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }],
      mode: [{ id: "mode_grains", name: "grains", lora: "lora_g" },
             { id: "mode_inst", name: "Instruct", sampling: "s1", implicit: "sampling" }],
      lora: [{ id: "lora_g", name: "grains", repo: "org/grains" }],
      sampling: [{ id: "s1", name: "Instruct", temperature: 0.7, top_p: 0.8, top_k: 20 }] } }]);
    serve("/api/loras?model=Org%2FM", {
      loras: [{ id: "lora_g", name: "grains", repo: "org/grains", rank: 64, downloaded: true, error: null,
                refused: { exl3: "it adapts the routed experts" } }],
      ranks: [1, 8, 16, 32, 64], bytes_per_rank: { attention: 2 ** 20, experts: 100 * 2 ** 20 },
      refused: {}, declined: { exl3: ["experts"] } });
    serve("/api/facts?repo=Org%2FM&revision=main", { summary: {
      architecture: "M", experts: 128, experts_per_token: 8, max_position_embeddings: 262144,
      weights_gib: 20, vision_gib: 0, params: { total: 3e10, active: 3e9 } } });
    render(<Guide />);
    await chooseModel();
    const grains = (await screen.findByText("grains", { selector: ".modeitem b" })).closest("label")!.querySelector("input")!;
    await waitFor(() => expect(grains.disabled).toBe(true));
    expect(screen.getByText(/Not with these quants: it adapts the routed experts/)).toBeTruthy();
    fireEvent.click(screen.getByText("Instruct", { selector: ".modeitem b" }).closest(".modeitem")!);
    expect(await screen.findByText("temperature")).toBeTruthy();
    expect(screen.getByText("0.7")).toBeTruthy();
  });

  it("leaves out of a LoRA's cost what the family never allocates", async () => {
    const { loraBytes } = await import("./Modes");
    const loras = { loras: [], ranks: [1, 8, 16, 32], refused: {},
                    bytes_per_rank: { attention: 10, experts: 1000 }, declined: { exl3: ["experts"] } };
    expect(loraBytes(loras, 16, 1, "exl3")).toBe(16 * 10);
    expect(loraBytes(loras, 16, 1, "fp8")).toBe(16 * 1010);
  });
});

describe("guide, another model", () => {
  it("offers vision only for a model that has a vision tower, the moment it is chosen", async () => {
    setupEvals();
    const summary = (vision: number) => ({ summary: {
      architecture: "M", experts: null, experts_per_token: null, max_position_embeddings: 131072,
      weights_gib: 8, vision_gib: vision, params: { total: 8e9, active: 8e9 } } });
    serve("/api/catalogue", [
      { id: "cat_m", name: "Org/M", entries: { quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }] } },
      { id: "cat_t", name: "Org/T", entries: { quant: [{ id: "cat_tq", name: "EXL3", repo: "org/t" }] } }]);
    serve("/api/facts?repo=Org%2FM&revision=main", summary(0.9));
    serve("/api/facts?repo=Org%2FT&revision=main", summary(0));
    // M's quant, with its vision tower: what is still about when T is chosen.
    serve("/api/facts?repo=org%2Fm&revision=4.0bpw", summary(0.9));
    render(<Guide />);
    await chooseModel("M");
    const images = await screen.findByText("take images", { selector: "label" });
    // On by default where the model takes them: with the tower in host RAM, they cost at
    // most 0.1 GiB of VRAM on every image processor measured (2026-12-20).
    expect((images.querySelector("input") as HTMLInputElement).checked).toBe(true);
    expect(await screen.findByText(/The best it allows/)).toBeTruthy();   // M's quant, read
    await chooseModel("T");
    await waitFor(() => expect(screen.queryByText("take images", { selector: "label" })).toBeNull());
  });
});

describe("guide, keeping and editing", () => {
  it("starts afresh once an intent is created", async () => {
    const { created } = setup();
    await surveyed();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    // Taken to the Models page, where it is listed: no word of it left on the guide.
    await waitFor(() => expect(window.location.hash).toBe("#/models"));
    expect(screen.queryByText(/Created coder/)).toBeNull();
    expect((screen.getByPlaceholderText("e.g. coder") as HTMLInputElement).value).toBe("");
    expect(JSON.parse(sessionStorage.getItem("untwisted.guide")!).model).toBe("");
  });

  it("opens an intent as it stands, and saves over it", async () => {
    const { draftOf } = await import("./Guide");
    const intent = { id: "int_c", name: "Coder", handle: "coder", model: "Org/M", modes: [{ id: "mode_x" }],
      requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 65536, sequences: 2, kv_reserve: 1, loras: 1 },
        at_most: { slowdown: 0.2 }, exclude: {}, prefer: ["quality"], features: { tools: true, reasoning: false, vision: false },
        offload: { gib: 0, families: [] }, select: { by: "bits", family: "exl3", min_bits: 4 } } };
    const d = draftOf(intent);
    expect([d.editing, d.model, d.quantMode, d.minBits, d.rule.family, d.bounds.at_least.context, d.modes])
      .toEqual(["int_c", "Org/M", "bits", 4, "exl3", 65536, ["mode_x"]]);
    setup();
    const patched: Record<string, unknown>[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/intents/int_c" && init?.method === "PATCH") {
        patched.push(JSON.parse(String(init.body)));
        return new Response(JSON.stringify({ id: "int_c", handle: "coder", name: "Coder" }));
      }
      return previous(path, init);
    });
    // The guide itself is not an edit: an intent opened to edit has its own page.
    render(<Guide />);
    act(() => { window.dispatchEvent(new CustomEvent("untwisted:edit-intent", { detail: intent })); });
    expect(screen.queryByText(/Editing Coder/)).toBeNull();
    cleanup();
    const { EditIntent } = await import("./Guide");
    render(<EditIntent />);
    expect(await screen.findByText(/Nothing is being edited/)).toBeTruthy();
    act(() => { window.dispatchEvent(new CustomEvent("untwisted:edit-intent", { detail: intent })); });
    expect(await screen.findByText(/Editing Coder/)).toBeTruthy();
    expect(document.querySelector("section.pane:not([hidden])")!.getAttribute("aria-label")).toBe("fit");
    fireEvent.click(screen.getByText("Save changes"));            // no survey needed to save an edit
    await waitFor(() => expect(patched.length).toBe(1));
    expect(patched[0]).toMatchObject({ handle: "coder", modes: [{ mode: "mode_x" }],
      requirements: { select: { by: "bits", min_bits: 0 }, at_least: { context: 65536 } } });
    expect(await screen.findByText(/Saved coder/)).toBeTruthy();
    expect(screen.queryByText(/Editing Coder/)).toBeNull();
  });
});

describe("an edit, left with changes unsaved", () => {
  const intent = { id: "int_c", name: "Coder", handle: "coder", model: "Org/M", modes: [],
    requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 65536, sequences: 2, kv_reserve: 1, loras: 1 },
      at_most: { slowdown: 0.2 }, exclude: {}, prefer: ["quality"], features: { tools: true, reasoning: false, vision: false },
      offload: { gib: 0, families: [] }, select: { by: "bits", family: "exl3", min_bits: 0 } } };

  async function opened() {
    setup();
    // As the Models page lists it, for the Fit pane's own reading of it.
    serve("/api/intents", [{ ...intent, runs: [], former_handles: [] }]);
    const patched: Record<string, unknown>[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/intents/int_c" && init?.method === "PATCH") {
        patched.push(JSON.parse(String(init.body)));
        return new Response(JSON.stringify({ id: "int_c", handle: "coder2", name: "Coder" }));
      }
      return previous(path, init);
    });
    const { EditIntent } = await import("./Guide");
    render(<EditIntent />);
    act(() => { window.dispatchEvent(new CustomEvent("untwisted:edit-intent", { detail: intent })); });
    expect(await screen.findByText(/Editing Coder/)).toBeTruthy();
    // Settled: what the guide reads of the model, in -- none of which is a change of anyone's.
    await waitFor(() => expect(document.querySelector("section.pane[aria-label=quality] .spinner")).toBeNull());
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    return patched;
  }

  it("fits from its Fit pane: as saved, or saving the changes first", async () => {
    const patched = await opened();
    expect(document.querySelector("section.pane:not([hidden])")!.getAttribute("aria-label")).toBe("fit");
    expect(await screen.findByText("What fitting has found")).toBeTruthy();
    expect(screen.getByText("Fit", { selector: "button" })).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder2" } });
    fireEvent.click(await screen.findByText("Save and fit", { selector: "button" }));
    await waitFor(() => expect(patched).toHaveLength(1));
    expect(patched[0]).toMatchObject({ handle: "coder2" });
    window.location.hash = "";
  });

  it("undoes its changes back to the model as saved, still editing it", async () => {
    await opened();
    expect((screen.getByText("undo changes").closest("button") as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder2" } });
    fireEvent.click(screen.getByText("undo changes"));
    await waitFor(() => expect((screen.getByPlaceholderText("e.g. coder") as HTMLInputElement).value).toBe("coder"));
    expect(screen.getByText(/Editing Coder/)).toBeTruthy();
    expect(screen.queryByText(/Nothing is being edited/)).toBeNull();
    expect(screen.queryByText("start again")).toBeNull();
  });

  it("goes without asking when nothing was changed", async () => {
    const { held } = await import("../leave");
    await opened();
    expect(held("#/models", "#/edit")).toBe(false);
  });

  it("asks, and discards when told", async () => {
    const { held } = await import("../leave");
    const patched = await opened();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder2" } });
    expect(held("#/storage", "#/models")).toBe(false);             // not leaving the edit
    let asked = false;
    act(() => { asked = held("#/storage", "#/edit"); });
    expect(asked).toBe(true);
    expect(await screen.findByText(/Unsaved changes to Coder/)).toBeTruthy();
    fireEvent.click(screen.getByText("keep editing"));
    expect(screen.queryByText(/Unsaved changes/)).toBeNull();
    expect(screen.getByText(/Editing Coder/)).toBeTruthy();
    act(() => { held("#/storage", "#/edit"); });
    fireEvent.click(await screen.findByText("Discard"));
    expect(window.location.hash).toBe("#/storage");
    expect(held("#/storage", "#/edit")).toBe(false);               // the leaving itself passes
    expect(await screen.findByText(/Nothing is being edited/)).toBeTruthy();
    expect(patched).toEqual([]);
    window.location.hash = "";
  });

  it("asks, and saves before going on when told", async () => {
    const { held } = await import("../leave");
    const patched = await opened();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder2" } });
    act(() => { held("#/dashboard", "#/edit"); });
    fireEvent.click(await screen.findByText("Save"));
    await waitFor(() => expect(window.location.hash).toBe("#/dashboard"));
    expect(patched).toHaveLength(1);
    expect(patched[0]).toMatchObject({ handle: "coder2" });
    window.location.hash = "";
  });
});

describe("an edit of a model whose modes are adapters from the hub", () => {
  it("keeps the LoRAs a batch mixes while the hub's adapters are still being read", async () => {
    setup();
    const hubLora = (mode: string) => ({ repo: `org/${mode}`, name: mode, mode, category: null, downloads: null,
      likes: null, trending: null, created: null, modified: null, path: null, rank: 16, template: null,
      template_applied: false, routed_experts: false, embed: false, refused: {} });
    let answer: (() => void) | null = null;
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/hub-loras?model=Org%2FM") {
        await new Promise<void>((r) => { answer = r; });
        return new Response(JSON.stringify({ available: true, loras: [hubLora("mode_a"), hubLora("mode_b")] }));
      }
      return previous(path, init);
    });
    const intent = { id: "int_c", name: "Coder", handle: "coder", model: "Org/M",
      modes: [{ id: "mode_a" }, { id: "mode_b" }],
      requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 4, kv_reserve: 1 },
        at_most: { slowdown: 0.3 }, exclude: {}, prefer: [], features: {}, offload: { gib: 0, families: [] },
        priorities: [{ attribute: "concurrency", target: { sequences: 4, kv_reserve: 1, loras: 2 } },
                     { attribute: "context", best: true }] } };
    const { EditIntent, draftOf } = await import("./Guide");
    const { held } = await import("../leave");
    // The page reloaded part way through the edit: the draft resumed before anything is read.
    sessionStorage.setItem("untwisted.edit", JSON.stringify(draftOf(intent)));
    render(<EditIntent />);
    expect(await screen.findByText(/Editing Coder/)).toBeTruthy();
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    const asked = () => JSON.parse(sessionStorage.getItem("untwisted.edit")!).priorities[0].target;
    expect(asked()).toEqual({ sequences: 4, kv_reserve: 1, loras: 2 });   // not cut to 1 meanwhile
    expect(held("#/models", "#/edit")).toBe(false);                       // nor a change of anyone's
    await act(async () => { answer!(); await new Promise((r) => setTimeout(r, 0)); });
    expect(asked()).toEqual({ sequences: 4, kv_reserve: 1, loras: 2 });   // two adapters: two it is
    vi.stubGlobal("fetch", previous);
    sessionStorage.removeItem("untwisted.edit");
  });
});

describe("a new model's priorities", () => {
  it("start from the manager's defaults as they are now, not this page's copy", async () => {
    const { created } = setup();
    const now = [{ attribute: "context", target: 65536 }, { attribute: "performance", target: 0.8 },
                 { attribute: "quality", best: true, measure: "bpw" }];
    serve("/api/priorities/default", now);
    try {
      render(<Guide />);
      await chooseModel();
      fireEvent.click(screen.getByText(/· Priorities$/));
      await waitFor(() => expect((screen.getAllByLabelText("context")[0] as HTMLSelectElement).value).toBe("65536"));
      fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
      fireEvent.click(screen.getByText("Create it"));
      await waitFor(() => expect(created.length).toBe(1));
      expect((created[0].requirements as { priorities: unknown }).priorities).toEqual(now);
    } finally {
      delete (await import("../test-setup")).responses["/api/priorities/default"];
    }
  });
});

describe("the quant pane, reading", () => {
  it("says it is reading the model's quants until they come", async () => {
    setup();
    let answer: (() => void) | null = null;
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/quants?model=Org%2FM") await new Promise<void>((r) => { answer = r; });
      return previous(path, init);
    });
    render(<Guide />);
    await chooseModel();
    expect(await screen.findByText(/reading Org\/M's quants/)).toBeTruthy();
    await act(async () => { answer!(); await new Promise((r) => setTimeout(r, 0)); });
    await waitFor(() => expect(screen.queryByText(/reading Org\/M's quants/)).toBeNull());
    vi.stubGlobal("fetch", previous);
  });
});

describe("speculative decoding", () => {
  it("is chosen under Advanced, the fit choosing it until then", async () => {
    setup({ specModels: [{ method: "mtp", num_speculative_tokens: 3 }] });
    render(<Guide />);
    await chooseModel();
    const pick = await screen.findByLabelText("speculative decoding");
    expect(pick.closest("section.pane")!.getAttribute("aria-label")).toBe("advanced");
  });
});

describe("create and fit", () => {
  it("goes to the fit page, which starts the fit on every slot", async () => {
    const { created } = setup();
    await surveyed();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create and fit"));
    await waitFor(() => expect(window.location.hash).toBe("#/fit/int_new"));
    expect(created.length).toBe(1);
    expect(sessionStorage.getItem("untwisted.fit-now")).toBe("int_new");
    window.location.hash = "";
  });
});

describe("explore, skipped", () => {
  it("creates the intent and goes to fitting it without a survey", async () => {
    const { created } = setup();
    render(<Guide />);
    await chooseModel();
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create and fit"));
    await waitFor(() => expect(created.length).toBe(1));
    await waitFor(() => expect(window.location.hash).toBe("#/fit/int_new"));
    window.location.hash = "";
  });
});

describe("guide, waiting rather than guessing", () => {
  it("offers contexts only once the model's own facts say how long it goes", async () => {
    setup();
    let answer: (r: Response) => void = () => {};
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", (path: string, init?: RequestInit) => (path === "/api/facts?repo=Org%2FM&revision=main"
      ? new Promise<Response>((r) => { answer = r; }) : previous(path, init)));
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText("2 · Use"));
    expect(await screen.findByText(/^reading Org\/M…$/)).toBeTruthy();
    await act(async () => answer(new Response(JSON.stringify({ summary: {
      architecture: "M", experts: null, experts_per_token: null, max_position_embeddings: 1048576,
      weights_gib: 4, vision_gib: 0 } }))));
    fireEvent.click(screen.getByText(/· Priorities$/));
    const select = screen.getAllByLabelText("context")[0] as HTMLSelectElement;
    await waitFor(() => expect([...select.options].map((o) => Number(o.value))).toContain(1048576));
    // Not held for the tests after: they would each wait on an answer that never comes.
    vi.stubGlobal("fetch", previous);
  });

  it("takes a handle, and goes straight to fitting, without a survey", async () => {
    const { created } = setup();
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Priorities$/));
    const handle = screen.getByPlaceholderText("e.g. coder");
    expect(handle.closest(".inert")).toBeNull();
    expect(screen.getByText("Org/M", { selector: ".keeping b" })).toBeTruthy();   // what is being named
    fireEvent.change(handle, { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create and fit"));
    await waitFor(() => expect(created.length).toBe(1));
    expect(window.location.hash).toBe("#/fit/int_new");
  });

  it("says what a survey is doing before its start", async () => {
    setup();
    serve("/api/surveys/int_s", { id: "int_s", state: "running", model: "Org/M", slot: "card0",
                                  error: null, attempts: [], planning: null });
    render(<Guide />);
    await chooseModel();
    fireEvent.click(await screen.findByText("choose one quant exactly instead"));
    const quant = (await screen.findByText(/^Quant/, { selector: "label" })).querySelector("select")!;
    await waitFor(() => expect([...quant.options].some((o) => o.value === "EXL3")).toBe(true));
    fireEvent.change(quant, { target: { value: "EXL3" } });
    expect(await screen.findByText(/18.7 GiB of weights/)).toBeTruthy();
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.click(await screen.findByText("Survey this slot"));
    expect(await screen.findByText("cancel")).toBeTruthy();
    expect(screen.getByText("starting…")).toBeTruthy();
    act(() => FakeSource.last!.emit("survey.planning", { id: "int_s", detail: "read the facts of 2 of 9 quants" }));
    expect(await screen.findByText("read the facts of 2 of 9 quants…")).toBeTruthy();
  });
});

describe("guide, without a survey", () => {
  it("finds models by any part of their name, case ignored", async () => {
    setup();
    serve("/api/catalogue", [
      { id: "cat_a", name: "Qwen/Qwen3.5-9B", entries: { quant: [] } },
      { id: "cat_b", name: "google/gemma-4-12B-it", entries: { quant: [] } },
      { id: "cat_c", name: "Qwen/Qwen4-35B-A3B", entries: { quant: [] } }]);
    render(<Guide />);
    expect(await screen.findByText("gemma-4-12B-it", { selector: ".modellist b" })).toBeTruthy();
    fireEvent.change(screen.getByLabelText("search models"), { target: { value: "qW" } });
    expect(screen.queryByText("gemma-4-12B-it", { selector: ".modellist b" })).toBeNull();
    expect(screen.getAllByText(/^Qwen/, { selector: ".modellist b" }).length).toBe(2);
  });

  it("settles the priorities before any survey, and keeps them with the intent", async () => {
    const { created } = setup();
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.click(screen.getAllByLabelText("down")[0]);       // context below quality
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    const kept = (created[0].requirements as { priorities: { attribute: string }[] }).priorities;
    expect(kept.slice(0, 2).map((p) => p.attribute)).toEqual(["quality", "context"]);
  });
});

describe("guide, a degraded band", () => {
  it("is kept with the intent as a share of the budget, with the least a slot must offer", async () => {
    const { created } = setup();
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Advanced$/));
    const band = (await screen.findByText(/Run degraded if a slot shrinks/)).closest("label")!.querySelector("input")!;
    fireEvent.change(band, { target: { value: "15" } });
    const least = screen.getByText(/Only slots offering at least/).closest("label")!.querySelector("input")!;
    fireEvent.change(least, { target: { value: "12" } });
    expect(screen.getByText(/Of the slots here:/).textContent).toMatch(/fitted|left out/);
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect((created[0].requirements as { degraded: number }).degraded).toBeCloseTo(0.15);
    expect((created[0].requirements as { min_slot_gib: number }).min_slot_gib).toBe(12);
  });
});

describe("guide, models by their practical card", () => {
  it("shows the range up to what the box has, grouped largest first, the unrated always", async () => {
    setup();                                   // the box: one 15.9 GiB card, ~17 GB
    serve("/api/catalogue", [
      { id: "c1", name: "Org/Tiny", min_vram: 4, entries: { quant: [] } },
      { id: "c2", name: "Org/Mid", min_vram: 12, entries: { quant: [] } },
      { id: "c3", name: "Org/Big", min_vram: 16, entries: { quant: [] } },
      { id: "c4", name: "Org/Huge", min_vram: 48, entries: { quant: [] } },
      { id: "c5", name: "Org/Unrated", entries: { quant: [] } }]);
    render(<Guide />);
    expect(await screen.findByText("Big", { selector: ".modellist b" })).toBeTruthy();
    const listed = () => [...document.querySelectorAll(".modellist li")].map((li) =>
      li.classList.contains("rung") ? `[${li.textContent}]` : li.querySelector("b")!.textContent);
    // 4 to 16 GB: the nearest rung to ~17 GB. 48 GB is out; the unrated is in, last.
    await waitFor(() => expect(listed()).toEqual([
      "[16 GB and up]", "Big", "[12 GB and up]", "Mid", "[4 GB and up]", "Tiny", "[other]", "Unrated"]));
    // Up to the top: the largest at the top.
    fireEvent.change(screen.getByLabelText("largest card"), { target: { value: "3" } });
    expect(listed().slice(0, 2)).toEqual(["[48 GB and up]", "Huge"]);
    // And from 12: the smallest goes, the unrated stays.
    fireEvent.change(screen.getByLabelText("smallest card"), { target: { value: "1" } });
    expect(listed()).not.toContain("Tiny");
    expect(listed()).toContain("Unrated");
  });
});

describe("guide, a sliding-window model's concurrency", () => {
  it("keeps asking for four at once: the fit takes as many as the slot holds", async () => {
    setup();
    serve("/api/facts?repo=org%2Fm&revision=4.0bpw", { summary: {
      architecture: "M", max_position_embeddings: 262144, weights_gib: 7.0, vram_gib: 6.2, vision_gib: 0,
      request_window_gib: { auto: 0.8, fp8: 0.4 } } });
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Priorities$/));
    expect(screen.getByText(/4 at once, sharing 1× the KV/)).toBeTruthy();
  });
});

describe("guide, a speculator", () => {
  it("is the fit's to choose until chosen, then one the catalogue lists, with a draft length if asked", async () => {
    const { created } = setup({ specModels: [{ method: "mtp", num_speculative_tokens: 3 },
      { method: "dflash", model: "org/m-dflash", num_speculative_tokens: 7 }] });
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Use$/));
    const pick = (await screen.findByText(/^Speculative decoding/)).closest("label")!.querySelector("select")!;
    expect(pick.value).toBe("-2");
    expect([...pick.options].map((o) => o.textContent)).toEqual(
      ["chosen by the fit", "none, ever", "mtp (its own head)", "dflash org/m-dflash"]);
    fireEvent.change(pick, { target: { value: "1" } });
    const tokens = screen.getByText(/^Draft tokens/).closest("label")!.querySelector("input")!;
    expect(tokens.placeholder).toBe("7");
    fireEvent.change(tokens, { target: { value: "5" } });
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect((created[0].requirements as { speculator: unknown }).speculator).toEqual(
      { method: "dflash", model: "org/m-dflash", tokens: 5 });
    expect((created[0].requirements as { choose_speculator: boolean }).choose_speculator).toBe(false);
  });

  it("is the fit's to choose by default, and never where none, ever is chosen", async () => {
    const { created } = setup({ specModels: [{ method: "mtp", num_speculative_tokens: 3 }] });
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect(created[0].requirements).toMatchObject({ speculator: null, choose_speculator: true });
    cleanup();
    const again = setup({ specModels: [{ method: "mtp", num_speculative_tokens: 3 }] });
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Use$/));
    fireEvent.change(await screen.findByLabelText("speculative decoding"), { target: { value: "-1" } });
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(again.created.length).toBe(1));
    expect(again.created[0].requirements).toMatchObject({ speculator: null, choose_speculator: false });
  });

  it("is not asked for where the model lists none", async () => {
    const { created } = setup();
    render(<Guide />);
    await chooseModel();
    fireEvent.click(screen.getByText(/· Use$/));
    await screen.findByText(/^Used for/);
    expect(screen.queryByText(/^Speculative decoding/)).toBeNull();
    fireEvent.click(screen.getByText(/· Priorities$/));
    fireEvent.change(screen.getByPlaceholderText("e.g. coder"), { target: { value: "coder" } });
    fireEvent.click(screen.getByText("Create it"));
    await waitFor(() => expect(created.length).toBe(1));
    expect((created[0].requirements as { speculator: unknown }).speculator).toBeNull();
  });
});
