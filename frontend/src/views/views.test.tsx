import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FakeSource, responses, serve } from "../test-setup";
import { Engines } from "./Engines";
import { Intents } from "./Intents";

const engine = {
  id: "run_1", state: "starting", config: "cfg", config_id: "cfg_1", slot: "card0",
  intent: "coder", port: null, pid: null, startup_seconds: null, compile_state: null,
  failure_kind: null, failure_summary: null, facts: {}, reclaimed_shm: [], in_flight: 0,
  idle_seconds: 0, trial: false,
};

describe("engines", () => {
  it("fetches once, then keeps up from the event stream", async () => {
    serve("/api/engines", [engine]);
    render(<Engines />);
    expect(await screen.findByText("starting")).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "ready", port: 5000, standby: true }));
    expect(await screen.findByText("ready")).toBeTruthy();
    expect(screen.queryByText("5000")).toBeNull();           // the port is the router's business
    expect(screen.getByText("standby")).toBeTruthy();        // the default model, kept ready
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "stopped" }));
    expect(await screen.findByText("Nothing is running.")).toBeTruthy();
  });
});

describe("an engine that dies", () => {
  it("is said failed, apart from what runs, and dismissed rather than stopped", async () => {
    serve("/api/engines", [{ ...engine, state: "ready" }]);
    render(<Engines />);
    expect(await screen.findByText("ready")).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "failed",
      failure_kind: "died_while_ready", failure_summary: "engine exited while serving" }));
    expect(await screen.findByText("An engine failed")).toBeTruthy();
    expect(screen.getByText(/engine exited while serving/)).toBeTruthy();
    expect(screen.getByText("Nothing is running.")).toBeTruthy();    // not beside what runs
    expect(screen.queryByRole("button", { name: "stop" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "dismiss" }));
    await vi.waitFor(() => expect(screen.queryByText("An engine failed")).toBeNull());
  });
});

describe("intents", () => {
  it("states what its fits share and each slot's, and a fit's grid and compromises when opened", async () => {
    serve("/api/intents", [{
      id: "int_1", name: "Coder", handle: "coder", configuration_id: null,
      configuration: null, description: null, idle_release_minutes: null, origin: "authored",
      former_handles: [], model: "Org/M", modes: [], runs: [],
      requirements: {
        quant: "EXL3", revision: "4.0bpw",
        at_least: { context: 262144, sequences: 1, kv_reserve: 1 },
        at_most: { slowdown: 0.03 }, exclude: { kv_cache_dtype: ["nvfp4"] },
        prefer: ["kv_precision"], features: {}, offload: { gib: 16, families: ["experts"] },
        priorities: [{ attribute: "context", target: 262144 }, { attribute: "performance", target: 0.97 },
                     { attribute: "kv_precision", best: true }],
      },
    }]);
    serve("/api/intents/int_1/fits", [{
      slot: "card0", slot_id: "slot_1", tier: 2, config: null, config_id: null,
      fitted_at: "now", stale: [], improvable: [], need_tokens: 262144, measured: null,
      attempts: [],
      points: [
        { kv_cache_dtype: "auto", context: 262144, feasible: false, why: "too slow",
          token_ms: 15.9, slowdown: 0.11, vram_share: 0.45, kv_tokens: null, measured: true },
        { kv_cache_dtype: "turboquant_4bit_nc", context: 262144, feasible: false, why: null,
          token_ms: 14.6, slowdown: 0.04, vram_share: 0.6, kv_tokens: null, measured: false },
      ],
      compromises: [{ bound: "slowdown", from: 0.03, to: 0.05, with: "turboquant_4bit_nc",
                      detail: "at most 5% slower, with turboquant_4bit_nc KV" }],
    }]);
    render(<Intents />);
    // What every fit shares, then a line a slot: what it keeps, not the list.
    expect(await screen.findByText("text only")).toBeTruthy();
    expect(await screen.findByText(/· nothing fits$/)).toBeTruthy();
    act(() => screen.getByText("coder").click());
    // Opened, a line a slot -- the detail is the fit page's.
    expect(await screen.findByText(/card0: nothing fits/)).toBeTruthy();
    expect(screen.queryByText("256K")).toBeNull();
    // On the fit page: the grid and the compromises.
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/slots", []);
    serve("/api/fit", null);
    render(<FitPanel id="int_1" />);
    expect(await screen.findByText(/would fit with at most 5% slower/)).toBeTruthy();
    // Short of the bound: "–", as any cell that does not hold, its figure in its title.
    const slow = screen.getAllByText("–").find((c) => c.className.includes("measured"))!;
    expect(slow.title).toContain("would be 89%");
    expect(screen.getByText("256K")).toBeTruthy();
    window.location.hash = "";
  });
});

describe("intents, deleted", () => {
  it("asks first, then deletes, and says why when it cannot", async () => {
    const intent = { id: "int_9", name: "Gone", handle: "gone", configuration_id: null,
      configuration: null, description: null, idle_release_minutes: null, origin: "authored",
      former_handles: [], model: null, modes: [], runs: [], requirements: null };
    serve("/api/intents", [intent]);
    let deleted = 0;
    const original = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "DELETE") {
        deleted += 1;
        if (deleted === 1) return new Response(JSON.stringify({ detail: "'gone' is running; stop it first" }), { status: 409 });
        serve("/api/intents", []);
        return new Response(null, { status: 204 });
      }
      return original(path, init);
    });
    render(<Intents />);
    fireEvent.click(await screen.findByText("delete"));
    expect(screen.getByText(/delete gone and its fits\?/)).toBeTruthy();
    fireEvent.click(screen.getAllByText("delete").at(-1)!);
    expect(await screen.findByText(/stop it first/)).toBeTruthy();
    fireEvent.click(screen.getByText("ok"));
    fireEvent.click(await screen.findByText("delete"));
    fireEvent.click(screen.getAllByText("delete").at(-1)!);
    expect(await screen.findByText("No models yet.")).toBeTruthy();
  });
});

describe("intents, made elsewhere", () => {
  it("says a fit that runs short is degraded, and why", async () => {
    const { FitSummary } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{ slot: "dual", slot_id: "slot_d", tier: 2, config: "Coder @ dual",
      config_id: "cfg_1", fitted_at: "", stale: [], improvable: [], need_tokens: null, measured: null,
      attempts: [], points: [], compromises: [],
      degraded: ["accepted short of its bounds: 119,808 tokens of context of the 200,000 asked"] }]);
    render(<FitSummary intent="int_1" />);
    const shown = await screen.findByText(/dual: degraded/);
    expect(shown.getAttribute("title")).toContain("119,808 tokens");
  });

  it("says which models want fitting, fits them all, and shows the queue", async () => {
    const one = (id: string, handle: string) => ({
      id, name: handle, handle, configuration_id: null, configuration: null, description: null,
      idle_release_minutes: null, origin: "authored", former_handles: [], model: null,
      modes: [], runs: [], requirements: null });
    serve("/api/intents", [one("int_1", "coder"), one("int_2", "chat"), one("int_3", "small")]);
    serve("/api/fits/needed", [
      { intent: "int_1", name: "coder", handle: "coder", why: "stale", slots: ["dual", "half"] },
      { intent: "int_2", name: "chat", handle: "chat", why: "never fitted", slots: ["dual"] }]);
    serve("/api/fit/queue", [{ id: "fitq_1", intent: "int_3", name: "small", slots: null, queued_at: 0 }]);
    const sent: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST" || init?.method === "DELETE") {
        sent.push(`${init.method} ${path}`);
        return new Response(JSON.stringify({ fits: [] }), { status: 202 });
      }
      return previous(path, init);
    });
    render(<Intents />);
    expect(await screen.findByText("stale on dual, half")).toBeTruthy();
    expect(screen.getByText("never fitted")).toBeTruthy();
    expect(screen.getByText("queued")).toBeTruthy();                     // small, waiting its turn
    fireEvent.click(screen.getByText("Fit all (2)"));
    await vi.waitFor(() => expect(sent).toContain("POST /api/fits/all"));
    fireEvent.click(screen.getByTitle("take it out of the queue"));
    await vi.waitFor(() => expect(sent).toContain("DELETE /api/fit/queue/fitq_1"));
  });

  it("refits a stale model from its card, without going to it -- and only a stale one", async () => {
    const req = { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1, kv_reserve: 1 },
      at_most: { slowdown: 0.1 }, exclude: {}, prefer: [], features: {}, offload: { gib: 0, families: [] } };
    const one = (id: string, handle: string) => ({
      id, name: handle, handle, configuration_id: null, configuration: null, description: null,
      idle_release_minutes: null, origin: "authored", former_handles: [], model: "Org/M",
      modes: [], runs: [], requirements: req });
    serve("/api/intents", [one("int_1", "coder"), one("int_2", "chat")]);
    serve("/api/fits/needed", [{ intent: "int_1", name: "coder", handle: "coder", why: "stale", slots: ["dual"] }]);
    serve("/api/fit/queue", []);
    const sent: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { sent.push(path); return new Response("{}", { status: 202 }); }
      return previous(path, init);
    });
    window.location.hash = "#/models";
    render(<Intents />);
    expect(await screen.findByText("stale on dual")).toBeTruthy();
    const refits = screen.getAllByText("refit");
    expect(refits.length).toBe(1);                                   // chat is fitted as it stands
    fireEvent.click(refits[0]);
    await vi.waitFor(() => expect(sent).toEqual(["/api/intents/int_1/fit"]));
    expect(window.location.hash).toBe("#/models");                   // nowhere else
  });

  it("follows a fit's old address into the editor, on its Fit pane", async () => {
    const { FitView } = await import("./FitView");
    serve("/api/intents", [{ id: "int_1", name: "coder", handle: "coder", model: "Org/M", modes: [],
                             runs: [], requirements: null }]);
    const opened: unknown[] = [];
    const listen = (e: Event) => opened.push((e as CustomEvent).detail);
    window.addEventListener("untwisted:edit-intent", listen);
    window.location.hash = "#/fit/int_1";
    render(<FitView />);
    await vi.waitFor(() => expect(window.location.hash).toBe("#/edit"));
    expect((opened[0] as { id: string }).id).toBe("int_1");
    window.removeEventListener("untwisted:edit-intent", listen);
  });

  it("makes new models from the Models page, with none yet or many", async () => {
    serve("/api/intents", []);
    render(<Intents />);
    const add = await screen.findByText("Add new model");
    expect(screen.getByText("No models yet.")).toBeTruthy();
    window.location.hash = "#/models";
    fireEvent.click(add);
    expect(window.location.hash).toBe("#/new");
  });

  it("asks whether to resume a new model part made, or start another", async () => {
    serve("/api/intents", []);
    sessionStorage.setItem("untwisted.guide", JSON.stringify({ model: "Org/M" }));
    const fresh = vi.fn();
    window.addEventListener("untwisted:new-intent", fresh);
    try {
      render(<Intents />);
      window.location.hash = "#/models";
      fireEvent.click(await screen.findByText("Add new model"));
      expect(screen.getByText(/One of Org\/M is part made/)).toBeTruthy();
      expect(window.location.hash).toBe("#/models");                    // not yet
      fireEvent.click(screen.getByText("resume it"));
      expect(window.location.hash).toBe("#/new");
      expect(fresh).not.toHaveBeenCalled();
      window.location.hash = "#/models";
      fireEvent.click(screen.getByText("Add new model"));
      fireEvent.click(screen.getByText("start a new one"));
      expect(fresh).toHaveBeenCalledTimes(1);
      expect(window.location.hash).toBe("#/new");
    } finally {
      window.removeEventListener("untwisted:new-intent", fresh);
      sessionStorage.removeItem("untwisted.guide");
    }
  });

  it("follows an intent made on the new intent page or the CLI without a reload", async () => {
    const one = (id: string, handle: string) => ({
      id, name: handle, handle, configuration_id: null, configuration: null, description: null,
      idle_release_minutes: null, origin: "authored", former_handles: [], model: null,
      modes: [], runs: [], requirements: null });
    serve("/api/intents", [one("int_1", "coder")]);
    render(<Intents />);
    expect(await screen.findByText("coder")).toBeTruthy();
    serve("/api/intents", [one("int_1", "coder"), one("int_2", "writer")]);
    act(() => FakeSource.last!.emit("intent.changed", { intent: "int_2", change: "created" }));
    expect(await screen.findByText("writer")).toBeTruthy();
  });
});

describe("an intent's quant, as it is chosen", () => {
  it("states a rule, not the quant it started from", async () => {
    const { quantOf } = await import("./Intents");
    expect(quantOf({ quant: "EXL3-yeasah", revision: "6.00bpw", select: null })).toBe("EXL3-yeasah@6.00bpw");
    expect(quantOf({ quant: "EXL3-yeasah", revision: "6.00bpw",
                     select: { by: "evals", family: "exl3", use: "agentic", rank_by: "kld", limits: [] } }))
      .toBe("EXL3 by quality evals (agentic, ranked by kld)");
    expect(quantOf({ quant: "EXL3-yeasah", revision: "6.00bpw",
                     select: { by: "bits", family: "exl3", min_bits: 0, quants: ["q1"] } }))
      .toBe("EXL3 (1 quant line) at any bit rate");
  });
});

describe("slots", () => {
  const device = (uuid: string, index: number, extra = {}) => ({
    uuid, name: "RTX 5060 Ti", total_gib: 15.93, capacity_gib: null, present: true, index,
    watch: { total_gib: 15.93, used_gib: 0.41, free_gib: 15.52, min_free_gib: 12.0, max_free_gib: 15.52,
             unexpected_gib: 0.41, max_unexpected_gib: 3.5, since: 1764800000, samples: 40 }, ...extra });

  it("says what overcommitting does here, shows each card, and makes a slot of a share", async () => {
    const { Slots } = await import("./Slots");
    serve("/api/devices", { wsl: true, devices: [device("GPU-a", 0), device("GPU-b", 1)] });
    serve("/api/slots", [{ id: "slot_h", name: "half", gpus: [0], vram_gib: 7.96, description: null,
                           devices: ["GPU-a"], share: 0.5, unusable: null, engines: 1 }]);
    const sent: { path: string; body: unknown; method?: string }[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method && init.method !== "GET") {
        sent.push({ path, method: init.method, body: init.body ? JSON.parse(String(init.body)) : null });
        return new Response(JSON.stringify({}), { status: 200 });
      }
      return previous(path, init);
    });
    render(<Slots />);
    expect(await screen.findByText(/runs under/)).toBeTruthy();
    expect(screen.getByText(/Windows pages the excess to host RAM/)).toBeTruthy();
    expect((await screen.findAllByText(/at most 3.5 GiB used/)).length).toBe(2);   // each card
    expect(screen.getByText(/1 engine running/)).toBeTruthy();
    // Three quarters of GPU 1 -- the big of a big and a little.
    fireEvent.click(screen.getByText(/GPU 1 RTX 5060 Ti/).closest("label")!.querySelector("input")!);
    expect(screen.queryByText("1/3")).toBeNull();
    fireEvent.click(screen.getByText("3/4").closest("label")!.querySelector("input")!);
    fireEvent.change(screen.getByPlaceholderText("e.g. half-gpu0"), { target: { value: "big" } });
    expect(screen.getByText(/room for 1 engine of it at once/)).toBeTruthy();
    fireEvent.click(screen.getByText("Add slot"));
    await vi.waitFor(() => expect(sent.some((x) => x.path === "/api/slots")).toBe(true));
    const made = sent.find((x) => x.path === "/api/slots")!.body as { devices: string[]; share: number };
    expect(made.devices).toEqual(["GPU-b"]);
    expect(made.share).toBeCloseTo(0.75);
    // The space for the appliance: all but the most seen used otherwise.
    fireEvent.click(screen.getAllByText(/use observed safe/)[0]);
    await vi.waitFor(() => expect(sent.some((x) => x.path === "/api/devices/GPU-a")).toBe(true));
    expect((sent.find((x) => x.path === "/api/devices/GPU-a")!.body as { capacity_gib: number }).capacity_gib)
      .toBe(12.4);
  });

  it("makes a slot of any one of like cards, and says what it holds", async () => {
    const { Slots } = await import("./Slots");
    serve("/api/devices", { wsl: false, devices: [device("GPU-a", 0), device("GPU-b", 1),
                                                  device("GPU-c", 2, { name: "RTX 5070" })] });
    serve("/api/slots", [{ id: "slot_e", name: "either", gpus: [0, 1], vram_gib: 7.96, description: null,
                           devices: ["GPU-a", "GPU-b"], share: 0.5, unusable: null, engines: 0, any_of: true }]);
    const sent: { path: string; body: unknown }[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        sent.push({ path, body: JSON.parse(String(init.body)) });
        return new Response(JSON.stringify({}), { status: 201 });
      }
      return previous(path, init);
    });
    render(<Slots />);
    expect(await screen.findByText(/any one of/, { selector: ".slotrow p" })).toBeTruthy();
    const pick = (re: RegExp) => fireEvent.click(screen.getByText(re, { selector: "label" }).querySelector("input")!);
    pick(/GPU 0 RTX 5060 Ti/);
    pick(/GPU 1 RTX 5060 Ti/);
    pick(/^1\/2$/);
    pick(/any one of them/);
    expect(screen.getByText(/room for 4 engines of it at once/)).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("e.g. half-gpu0"), { target: { value: "halves" } });
    // Another card, the same size: not the same card, so not any one of them.
    pick(/GPU 2 RTX 5070/);
    expect(screen.getByText(/must be the same card/)).toBeTruthy();
    expect((screen.getByText("Add slot") as HTMLButtonElement).disabled).toBe(true);
    pick(/GPU 2 RTX 5070/);
    fireEvent.click(screen.getByText("Add slot"));
    await vi.waitFor(() => expect(sent.length).toBe(1));
    expect(sent[0].body).toMatchObject({ devices: ["GPU-a", "GPU-b"], share: 0.5, any_of: true });
  });

  it("follows each card's memory as it is sampled", async () => {
    const { Slots } = await import("./Slots");
    serve("/api/devices", { wsl: false, devices: [device("GPU-a", 0)] });
    serve("/api/slots", []);
    render(<Slots />);
    expect(await screen.findByText(/an engine refuses to start/)).toBeTruthy();
    act(() => FakeSource.last!.emit("devices.sample", { cards: { "GPU-a": {
      ...device("GPU-a", 0).watch, used_gib: 9.0, free_gib: 6.9 } } }));
    expect(await screen.findByText(/Now 9.0 GiB used, 6.9 GiB free/)).toBeTruthy();
  });
});

describe("engines, starting", () => {
  it("says when a start has gone quiet, and charges it only what it has taken", async () => {
    serve("/api/engines", [{ ...engine, state: "starting" }]);
    serve("/api/devices", { wsl: false, devices: [] });
    serve("/api/box", { gpus: [], slots: [], memory: null, observations: {} });
    render(<Engines />);
    expect(await screen.findByText("starting")).toBeTruthy();
    act(() => FakeSource.last!.emit("devices.sample", { cards: {}, live: [engine.id], engines: {
      [engine.id]: { vram: {}, vram_source: "starting", host_gib: 0.2, quiet_seconds: 12 } } }));
    expect(screen.queryByText(/quiet/)).toBeNull();                  // under half a minute: fine
    act(() => FakeSource.last!.emit("devices.sample", { cards: {}, live: [engine.id], engines: {
      [engine.id]: { vram: {}, vram_source: "starting", host_gib: 0.2, quiet_seconds: 75 } } }));
    const note = await screen.findByText(/quiet 75s/);
    expect(note.getAttribute("title")).toContain("reading weights from a slow disk");
  });
});

describe("engines, under WSL", () => {
  it("shows when Windows is paging an engine's VRAM, and when it stops", async () => {
    serve("/api/engines", [{ ...engine, state: "ready", port: 5000 }]);
    render(<Engines />);
    expect(await screen.findByText("ready")).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.paging", { id: "run_1", paging: "WDDM budget exceeded: ..." }));
    expect(await screen.findByText(/paged to host RAM/)).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.paging", { id: "run_1", paging: null }));
    await vi.waitFor(() => expect(screen.queryByText(/paged to host RAM/)).toBeNull());
  });
});

describe("a card's bands", () => {
  it("shows only the bands wide enough to mean something", async () => {
    const { Slots } = await import("./Slots");
    const watch = { total_gib: 15.93, used_gib: 0.4, free_gib: 15.5, min_free_gib: 9.9, max_free_gib: 15.5,
                    unexpected_gib: 0.4, max_unexpected_gib: 6.0, min_unexpected_gib: 0.4,
                    p95_unexpected_gib: 2.1, since: 1764800000, samples: 100 };
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX", total_gib: 15.93,
      capacity_gib: null, present: true, index: 0, watch }] });
    serve("/api/slots", []);
    render(<Slots />);
    // Worse toward the right: peaks, then most of the time, then always.
    expect(await screen.findByText(/unusable 0.4 GiB: held always$/)).toBeTruthy();
    expect(screen.getByText(/danger 1.7 GiB: held most of the time/)).toBeTruthy();
    expect(screen.getByText(/caution 3.9 GiB: held only at peaks/)).toBeTruthy();
    expect(screen.getByText(/observed safe 9.9 GiB/)).toBeTruthy();
    const order = () => [...document.querySelectorAll(".vram .seg")]
      .sort((x, y) => parseFloat((x as HTMLElement).style.left) - parseFloat((y as HTMLElement).style.left))
      .map((e) => e.className.replace("seg ", ""));
    expect(order()).toEqual(["safe", "caution", "danger", "unusable"]);
    // A 12 GiB card whose peaks are 0.1 GiB past most of the time: no sliver of caution, the
    // tenth goes to danger.
    act(() => FakeSource.last!.emit("devices.sample", { cards: { "GPU-a": {
      ...watch, total_gib: 12.0, min_unexpected_gib: 0.7, p95_unexpected_gib: 1.5,
      max_unexpected_gib: 1.6, unexpected_gib: 0.9 } } }));
    expect(await screen.findByText(/danger 0.9 GiB: held most of the time/)).toBeTruthy();
    expect(screen.queryByText(/caution [\d.]+ GiB/)).toBeNull();
    expect(order()).toEqual(["safe", "danger", "unusable"]);
    expect(screen.getByText(/held now 0.9 GiB/)).toBeTruthy();
    // A quiet card: nothing but what is always held, or nearly.
    act(() => FakeSource.last!.emit("devices.sample", { cards: { "GPU-a": {
      ...watch, max_unexpected_gib: 0.45, p95_unexpected_gib: 0.42 } } }));
    await vi.waitFor(() => expect(screen.queryByText(/danger [\d.]+ GiB/)).toBeNull());
    expect(screen.queryByText(/caution [\d.]+ GiB/)).toBeNull();
    expect(screen.getByText(/held always, or nearly/)).toBeTruthy();
  });
});

describe("a card's space, as a pointer", () => {
  it("moves with the arrow keys, and at the end is all of the card", async () => {
    const { Slots } = await import("./Slots");
    const watch = { total_gib: 15.93, used_gib: 0.4, free_gib: 15.5, min_free_gib: 15.5, max_free_gib: 15.5,
                    unexpected_gib: 0.4, max_unexpected_gib: 0.4, since: 1764800000, samples: 3 };
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX", total_gib: 15.93,
      capacity_gib: 12.0, present: true, index: 0, watch }] });
    serve("/api/slots", []);
    const set: (number | null)[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "PATCH") {
        set.push(JSON.parse(String(init.body)).capacity_gib);
        return new Response("{}", { status: 200 });
      }
      return previous(path, init);
    });
    render(<Slots />);
    const pointer = await screen.findByRole("slider");
    expect(pointer.getAttribute("aria-valuetext")).toBe("12.0 GiB");
    fireEvent.keyDown(pointer, { key: "ArrowLeft" });
    await vi.waitFor(() => expect(set).toEqual([11.9]));
  });

  it("dragged or nudged to the end, is all of the card again", async () => {
    const { Slots } = await import("./Slots");
    const watch = { total_gib: 15.93, used_gib: 0.4, free_gib: 15.5, min_free_gib: 15.5, max_free_gib: 15.5,
                    unexpected_gib: 0.4, max_unexpected_gib: 0.4, since: 1764800000, samples: 3 };
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX", total_gib: 15.93,
      capacity_gib: 15.8, present: true, index: 0, watch }] });
    serve("/api/slots", []);
    const set: (number | null)[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "PATCH") {
        set.push(JSON.parse(String(init.body)).capacity_gib);
        return new Response("{}", { status: 200 });
      }
      return previous(path, init);
    });
    render(<Slots />);
    fireEvent.keyDown(await screen.findByRole("slider"), { key: "ArrowRight" });
    await vi.waitFor(() => expect(set).toEqual([null]));
  });
});

describe("a card, with our own starts over budget", () => {
  it("says how far they went, apart from the bands", async () => {
    const { Slots } = await import("./Slots");
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX", total_gib: 15.93,
      capacity_gib: null, present: true, index: 0, watch: { total_gib: 15.93, used_gib: 0.4, free_gib: 15.5,
        min_free_gib: 15.5, max_free_gib: 15.5, unexpected_gib: 0.4, max_unexpected_gib: 0.4,
        max_settling_over_gib: 4.6, since: 1764800000, samples: 3 } }] });
    serve("/api/slots", []);
    render(<Slots />);
    expect(await screen.findByText(/went up to 4.6 GiB over their budgets/)).toBeTruthy();
  });
});

describe("intents, operated on", () => {
  const coder = { id: "int_1", name: "Coder", handle: "coder", configuration_id: null, configuration: null,
    description: null, idle_release_minutes: null, origin: "authored", former_handles: [], model: "Org/M",
    modes: [{ id: "mode_small", mode: "small", as: "small" }], runs: [],
    requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1, kv_reserve: 1 },
      at_most: { slowdown: 0.1 }, exclude: {}, prefer: [], features: {}, offload: { gib: 0, families: [] } } };

  it("fits, renames, and turns on only the modes its fit still holds for", async () => {
    serve("/api/intents", [coder]);
    serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", entries: { quant: [], mode: [
      { id: "mode_small", name: "small", lora: "lora_s" }, { id: "mode_big", name: "big", lora: "lora_b" },
      { id: "mode_plain", name: "plain", sampling: "s" }] } }]);
    serve("/api/loras?model=Org%2FM", { loras: [
      { id: "lora_s", name: "s", repo: "o/s", rank: 16, downloaded: true, error: null },
      { id: "lora_b", name: "b", repo: "o/b", rank: 64, downloaded: true, error: null }],
      ranks: [1, 8, 16, 32, 64], bytes_per_rank: null, refused: {} });
    serve("/api/intents/int_1/fits", [{ slot: "card0", slot_id: "s", tier: 2, config: "c", config_id: "cfg",
      fitted_at: "now", stale: [], improvable: [], need_tokens: 1, measured: null, attempts: [], points: [],
      compromises: [], lora_rank: 16, max_loras: 1 }]);
    const sent: { path: string; body: unknown }[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "PATCH") { sent.push({ path, body: JSON.parse(String(init.body)) }); return new Response("{}"); }
      return previous(path, init);
    });
    render(<Intents />);
    // Edit and delete: fitting is the editor's last pane, not a button of its own.
    expect(await screen.findByText("edit")).toBeTruthy();
    expect(screen.queryByText("fit")).toBeNull();
    act(() => screen.getByText("coder").click());
    const big = (await screen.findByText("big")).closest("label")!.querySelector("input")!;
    await vi.waitFor(() => expect(big.disabled).toBe(true));       // rank 64 over the fitted 16
    expect(screen.getByText("big").closest("label")!.title).toMatch(/fitted for rank 16; it needs 64/);
    fireEvent.click(screen.getByText("plain").closest("label")!.querySelector("input")!);
    await vi.waitFor(() => expect(sent.at(-1)).toEqual({ path: "/api/intents/int_1",
      body: { modes: [{ mode: "mode_small" }, { mode: "mode_plain" }] } }));
    // The handle -- what clients send -- changed, the old one kept working beside it.
    fireEvent.change(screen.getByDisplayValue("coder"), { target: { value: "coder2" } });
    fireEvent.click(screen.getByText(/keep coder working too/).querySelector("input")!);
    fireEvent.click(screen.getByText("save"));
    await vi.waitFor(() => expect(sent.at(-1)).toEqual({ path: "/api/intents/int_1",
      body: { handle: "coder2", keep_old: "alias" } }));
  });

  it("shows a fit read back part way through, follows it, and cancels it", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [coder]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit/queue", []);                       // nothing behind it: cancelled at once
    serve("/api/fit", { intent: "int_1", name: "Coder", state: "running", events: [
      { type: "fit.started", data: { intent: "int_1", slots: ["card0"] } },
      { type: "fit.attempt", data: { intent: "int_1", slot: "card0", n: 1, kv_cache_dtype: "auto",
                                     outcome: "short", detail: "vLLM refused 65,536" } }] });
    const posted: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { posted.push(path); return new Response("{}"); }
      return previous(path, init);
    });
    render(<FitPanel id="int_1" />);
    expect(await screen.findByText(/vLLM refused 65,536/)).toBeTruthy();
    act(() => FakeSource.last!.emit("fit.attempt", { intent: "int_1", slot: "card0", n: 2,
      kv_cache_dtype: "fp8", outcome: "fits", detail: "fits nicely" }));
    expect(await screen.findByText(/fits nicely/)).toBeTruthy();
    fireEvent.click(screen.getByText("Cancel the fit"));
    await vi.waitFor(() => expect(posted).toContain("/api/fit/cancel"));
    window.location.hash = "";
  });

  it("asks, with fits queued behind, whether they go too", async () => {
    const { CancelFit } = await import("../components/CancelFit");
    serve("/api/fit/queue", [{ id: "fitq_1", intent: "int_2", name: "Other", slots: null, queued_at: 0 }]);
    const posted: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { posted.push(path); return new Response("{}"); }
      return previous(path, init);
    });
    render(<CancelFit />);
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    fireEvent.click(screen.getByText("cancel"));
    expect(posted).toEqual([]);                                     // asked first
    fireEvent.click(await screen.findByText("this and the 1 queued"));
    await vi.waitFor(() => expect(posted).toEqual(["/api/fit/cancel?queued=true"]));
  });
});

describe("a fit, told what to leave out", () => {
  it("sends the slots left out and the starts allowed", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw",
        at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", [{ id: "s1", name: "half", unusable: null }, { id: "s2", name: "whole", unusable: null }]);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", null);
    const posted: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { posted.push(JSON.parse(String(init.body))); return new Response("{}"); }
      return previous(path, init);
    });
    render(<FitPanel id="int_1" />);
    fireEvent.click((await screen.findByText("half")).closest("label")!.querySelector("input")!);
    fireEvent.change(screen.getByPlaceholderText("2"), { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: "Fit" }));
    await vi.waitFor(() => expect(posted).toEqual([{ slot: null, exclude_slots: ["half"], limit: null, confirms: 0 }]));
    window.location.hash = "";
  });
});

describe("things started say so at once", () => {
  it("shows a fit as starting from the click until the stream says it began", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", null);
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) =>
      (init?.method === "POST" ? new Response("{}") : previous(path, init)));
    render(<FitPanel id="int_1" />);
    fireEvent.click(await screen.findByRole("button", { name: "Fit" }));
    const starting = await screen.findByRole("button", { name: /Starting/ });
    expect(starting.getAttribute("aria-busy")).toBe("true");
    act(() => FakeSource.last!.emit("fit.started", { intent: "int_1", name: "Coder", slots: ["card0"] }));
    expect(await screen.findByRole("button", { name: /Cancel the fit/ })).toBeTruthy();
    // A start under way links to its engine's page; one that is over, not.
    act(() => FakeSource.last!.emit("fit.attempt", { intent: "int_1", slot: "card0", n: 1, kv_cache_dtype: "auto",
                                                       context: 32768, outcome: "starting", run_id: "run_9" }));
    const link = await screen.findByText(/its engine/);
    expect(link.getAttribute("href")).toBe("#/engine/run_9");
    act(() => FakeSource.last!.emit("fit.attempt", { intent: "int_1", slot: "card0", n: 1, kv_cache_dtype: "auto",
                                                       context: 32768, outcome: "short", run_id: "run_9", detail: "too little" }));
    await vi.waitFor(() => expect(screen.queryByText(/its engine/)).toBeNull());
    // Nothing met the bounds: what would is said where the fit was watched.
    act(() => FakeSource.last!.emit("fit.slot", { intent: "int_1", name: "Coder", slot: "card0",
      outcome: "nothing fits", detail: "#1 auto: short",
      compromises: [{ bound: "offload", from: 16, to: 28, with: "auto",
                      detail: "28 GiB of host RAM for experts, not 16 -- ~48% slower, with auto KV" }] }));
    expect(await screen.findByText(/would fit with 28 GiB of host RAM for experts/)).toBeTruthy();
    // Nothing kept: what it asks is the next thing to change.
    act(() => FakeSource.last!.emit("fit.done", { intent: "int_1", name: "Coder", fitted: [] }));
    expect(await screen.findByRole("button", { name: "Edit the model" })).toBeTruthy();
    window.location.hash = "";
  });
});

describe("queueing a fit behind another", () => {
  it("takes its own slots, and is not held back by another intent queued", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", [{ id: "slot_a", name: "card0", gpus: [0], vram_gib: 15, unusable: null }]);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", { state: "running", intent: "int_2", name: "Other", events: [] });
    serve("/api/fit/queue", [{ id: "q1", intent: "int_3", name: "Third" }]);
    render(<FitPanel id="int_1" />);
    const queue = await screen.findByRole("button", { name: "Queue the fit" });
    expect((queue as HTMLButtonElement).disabled).toBe(false);
    const box = (await screen.findByLabelText("card0")) as HTMLInputElement;
    expect(box.disabled).toBe(false);
    window.location.hash = "";
  });
});

describe("what fits learned", () => {
  it("lists what is believed of the model, and forgets it on asking", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", null);
    serve("/api/learned?model=Org%2FM", { model: "Org/M", backend: [], refused: [
      { what: "fp8", key: "fp8", kind: "kv", why: "fp8 KV did not start: exited with code 1",
        software: "0.35 0.0.1 abc", hardware: "sm_120" }] });
    serve("/api/learned?model=Org%2FM&key=fp8", { model: "Org/M", backend: [], refused: [] });
    // Whatever an earlier test left as fetch: the table, for a DELETE as for a GET.
    vi.stubGlobal("fetch", async (path: string) => (path in responses
      ? new Response(JSON.stringify(responses[path])) : new Response("{}", { status: 404 })));
    render(<FitPanel id="int_1" />);
    expect(await screen.findByText("fp8 KV refused")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "forget" }));
    expect(await screen.findByText(/Nothing: no KV type or quant ruled out/)).toBeTruthy();
    window.location.hash = "";
  });
});

describe("what fits learned of backends", () => {
  it("says each KV type's backend, and a cost only where one was measured", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", null);
    serve("/api/learned?model=Org%2FM", { model: "Org/M", refused: [], backend: [
      { costs: {}, backends: { auto: "FLASH_ATTN" }, draft_costs: { auto: 0.78 }, software: "0.35",
        hardware: "sm_120" },
      { costs: { fp8: 0.76 }, backends: { fp8: "FLASHINFER", nvfp4: "FLASHINFER" }, software: "0.34",
        hardware: "sm_120" }] });
    vi.stubGlobal("fetch", async (path: string) => (path in responses
      ? new Response(JSON.stringify(responses[path])) : new Response("{}", { status: 404 })));
    render(<FitPanel id="int_1" />);
    const plain = (await screen.findByText("attention backends")).closest("li")!;
    expect(plain.textContent).toContain("auto (FLASH_ATTN); with a drafter auto 0.78 GiB");
    const costly = screen.getByText("backend costs").closest("li")!;
    expect(costly.textContent).toContain("fp8 0.76 GiB (FLASHINFER), nvfp4 (FLASHINFER)");
    window.location.hash = "";
  });
});

describe("an intent's handles, and one made by hand", () => {
  it("lists an alias as answering and a retired handle as retired, and offers no fit for a hand-made one", async () => {
    serve("/api/intents", [
      { id: "int_1", name: "Coder", handle: "coder2", model: "Org/M", modes: [], runs: [], configuration: null,
        former_handles: [{ handle: "coder", kind: "alias" }, { handle: "old", kind: "retired" }],
        requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1, kv_reserve: 1 },
          at_most: { slowdown: 0.1 }, exclude: {}, prefer: [], features: {}, offload: { gib: 0, families: [] } } },
      { id: "int_2", name: "Byhand", handle: "byhand", model: null, modes: [], runs: [], configuration: "my-config",
        former_handles: [], requirements: null }]);
    serve("/api/catalogue", []);
    serve("/api/intents/int_1/fits", []);
    render(<Intents />);
    fireEvent.click(await screen.findByText("coder2"));
    expect(await screen.findByText(/Also answers to/)).toBeTruthy();
    expect(screen.getByText(/Retired -- a client sending one is told it is now coder2/)).toBeTruthy();
    fireEvent.click(screen.getByText("byhand"));
    expect(await screen.findByText(/It runs my-config as made by hand/)).toBeTruthy();
    expect(screen.getAllByText("edit").length).toBe(1);               // the hand-made one has none
  });
});

describe("storage", () => {
  it("lists the cache by repo and revision, and takes one out when asked twice", async () => {
    const { Storage } = await import("./Storage");
    const now = Date.now() / 1000;
    serve("/api/storage", { cache: "/hub", disk: { total: 2 ** 40, free: 2 ** 39 }, downloads: [
      { key: "org/m@6.0bpw", repo: "org/m", revision: "6.0bpw", state: "running", bytes: 2 ** 30, total: 4 * 2 ** 30, error: null }],
      repos: [{ kind: "model", repo: "org/m", bytes: 20 * 2 ** 30, incomplete_bytes: 0, revisions: [
        { commit: "a".repeat(40), commits: ["a".repeat(40)], names: ["4.0bpw"], files: 9, bytes: 12 * 2 ** 30,
          own_bytes: 11 * 2 ** 30, downloaded_at: now - 3 * 86400, used_by: ["coder @ card0"], running: [] },
        { commit: "b".repeat(40), commits: ["b".repeat(40)], names: ["3.0bpw"], files: 9, bytes: 8 * 2 ** 30,
          own_bytes: 8 * 2 ** 30, downloaded_at: now - 7200, used_by: [], running: ["run_1"] }] }] });
    const removed: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "DELETE") { removed.push(path); return new Response('{"freed": 1}'); }
      return previous(path, init);
    });
    render(<Storage />);
    expect(await screen.findByText(/20.0 GiB of weights in 1 repos/)).toBeTruthy();
    expect(screen.getByText("org/m@6.0bpw")).toBeTruthy();                 // a download under way
    fireEvent.click(screen.getByText("org/m"));
    expect(screen.getByText("3 days ago")).toBeTruthy();
    expect(screen.getByText("running")).toBeTruthy();
    const [first, second] = screen.getAllByText("remove");
    expect((second as HTMLButtonElement).disabled).toBe(true);              // running: not removable
    fireEvent.click(first);
    expect(screen.getByText(/free 11.0 GiB; coder @ card0 would download it again/)).toBeTruthy();
    fireEvent.click(screen.getAllByText("remove").find((b) => b.closest(".confirm"))!);
    await vi.waitFor(() => expect(removed[0]).toContain("commit=" + "a".repeat(40)));
  });
});

describe("storage, while revisions are taken out", () => {
  it("keeps each repo where it was, open, and the latest reading over an older one", async () => {
    const { Storage } = await import("./Storage");
    const rev = (c: string, name: string, gib: number) => ({ commit: c.repeat(40), commits: [c.repeat(40)],
      names: [name], files: 3, bytes: gib * 2 ** 30, own_bytes: gib * 2 ** 30, downloaded_at: 0, used_by: [], running: [] });
    const repo = (name: string, revisions: ReturnType<typeof rev>[]) => ({ kind: "model", repo: name,
      incomplete_bytes: 0, bytes: revisions.reduce((a, r) => a + r.bytes, 0), revisions });
    const listing = (repos: unknown[]) => ({ cache: "/hub", disk: null, downloads: [], repos });
    const before = listing([repo("org/big", [rev("a", "2.0bpw", 10), rev("b", "3.0bpw", 10)]),
                            repo("org/small", [rev("c", "4.0bpw", 8)])]);
    // Taken out: org/big is now the smaller, and the hub lists it second.
    const after = listing([repo("org/small", [rev("c", "4.0bpw", 8)]), repo("org/big", [rev("b", "3.0bpw", 10)])]);
    serve("/api/storage", before);
    render(<Storage />);
    fireEvent.click(await screen.findByText("org/big"));
    expect(screen.getByText("2.0bpw")).toBeTruthy();
    // Two readings cross: the first asked is answered last, with the cache as it was.
    let answerStale: (() => void) | null = null;
    const previous = globalThis.fetch;
    let n = 0;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path !== "/api/storage") return previous(path, init);
      const body = ++n === 1 ? before : after;
      if (n === 1) await new Promise<void>((r) => { answerStale = r; });
      return new Response(JSON.stringify(body));
    });
    act(() => FakeSource.last!.emit("storage.changed", {}));
    act(() => FakeSource.last!.emit("storage.changed", {}));
    await vi.waitFor(() => expect(screen.queryByText("2.0bpw")).toBeNull());
    await act(async () => { answerStale!(); await new Promise((r) => setTimeout(r, 0)); });
    vi.stubGlobal("fetch", previous);
    expect(screen.queryByText("2.0bpw")).toBeNull();                       // not brought back
    const repos = [...document.querySelectorAll("section.card h2 .mono")].map((e) => e.textContent);
    expect(repos).toEqual(["org/big", "org/small"]);                       // where it was
    expect(screen.getByText("3.0bpw")).toBeTruthy();                       // and still open
  });
});

describe("engines, at a glance", () => {
  it("draws each card and host RAM with every engine's share, and says what each card is doing", async () => {
    serve("/api/engines", [{ ...engine, state: "ready", port: 5000, resources: {} }]);
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX", total_gib: 15.93,
      capacity_gib: null, present: true, index: 0, watch: null }] });
    serve("/api/box", { gpus: [], slots: [], memory: { total_gib: 64, available_gib: 40, limit_gib: null }, observations: {} });
    render(<Engines />);
    expect(await screen.findByText("ready")).toBeTruthy();
    act(() => FakeSource.last!.emit("devices.sample", {
      cards: { "GPU-a": { total_gib: 15.93, used_gib: 6.0, free_gib: 9.9, util_pct: 87, power_w: 142.4, temp_c: 61,
                          min_free_gib: 9.9, max_free_gib: 15.5, unexpected_gib: 0.4, max_unexpected_gib: 0.4,
                          since: 0, samples: 3 } },
      engines: { run_1: { vram: { "GPU-a": 5.6 }, vram_source: "measured", host_gib: 7.5 } },
      host: { total_gib: 64, available_gib: 40, limit_gib: null } }));
    expect(await screen.findByText(/87% compute · 142 W · 61 °C/)).toBeTruthy();
    expect(screen.getByText(/24.0 GiB of 64.0 GiB used · engines 7.5 GiB/)).toBeTruthy();
    expect(screen.getByTitle(/coder \(run_1\): 5.6 GiB/)).toBeTruthy();
    expect(screen.getByTitle(/other: the driver, other programs: 0.4 GiB/)).toBeTruthy();
    expect(screen.getByText("run_1").getAttribute("href")).toBe("#/engine/run_1");
  });
});

describe("an engine's own page", () => {
  it("says what it is doing, what it holds, and follows its log", async () => {
    const { EngineView } = await import("./EngineView");
    window.location.hash = "#/engine/run_1";
    serve("/api/engines", [{ ...engine, state: "ready", port: 5000, in_flight: 2, intent_modes: ["fast"],
      launched: { model: "org/m-exl3", revision: "4.0bpw", max_model_len: 32768, kv_cache_dtype: "fp8" },
      facts: { weights_gib: "1.14", available_kv_cache_gib: "1.85", experts_pinned_gib: "3.0",
               experts_vram_pct: "45", experts_vram_gib: "6.8", experts_host_pct: "55", experts_host_gib: "8.2" },
      resources: { vram: { "GPU-a": 3.48 }, vram_source: "measured", host_gib: 5.39 } }]);
    serve("/api/engines/run_1/log", { id: "run_1", lines: ["INFO: started"] });
    render(<EngineView />);
    expect(await screen.findByText("serving 2 requests")).toBeTruthy();
    expect(screen.getByText(/org\/m-exl3@4.0bpw · 32,768 context/)).toBeTruthy();
    expect(screen.getByText(/weights 1.14 GiB · KV cache 1.85 GiB · the rest 0.49 GiB/)).toBeTruthy();
    expect(screen.getByText(/experts pinned 3.00 GiB · the rest 2.39 GiB/)).toBeTruthy();
    expect(screen.getByText(/in VRAM \(6.8 GiB\)/)).toBeTruthy();
    expect(screen.getByText(/INFO: started/)).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.log", { id: "run_1", line: "INFO: a request" }));
    expect(await screen.findByText(/INFO: a request/)).toBeTruthy();
    window.location.hash = "";
  });
});

describe("a fit's starts, with their logs", () => {
  it("opens a start's log where it is listed", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", { intent: "int_1", name: "Coder", state: "done", events: [
      { type: "fit.started", data: { intent: "int_1" } },
      { type: "fit.attempt", data: { intent: "int_1", slot: "dual", n: 1, kv_cache_dtype: "nvfp4", outcome: "short",
        detail: "vLLM refused", log: ["INFO loading", "ERROR not enough KV cache"] } }] });
    render(<FitPanel id="int_1" />);
    fireEvent.click(await screen.findByText("log"));
    expect(screen.getByText(/ERROR not enough KV cache/)).toBeTruthy();
    window.location.hash = "";
  });
});

describe("what is running, on every page", () => {
  it("says a survey is running and stops it", async () => {
    const { Activity } = await import("../components/Activity");
    serve("/api/activity", { running: { kind: "survey", name: "Org/M", slot: "card0" } });
    serve("/api/fit/queue", []);                       // nothing queued: cancelled at once
    const posted: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { posted.push(path); return new Response("{}"); }
      return previous(path, init);
    });
    render(<Activity />);
    expect(await screen.findByText("Surveying Org/M in card0")).toBeTruthy();
    fireEvent.click(screen.getByText("cancel"));
    await vi.waitFor(() => expect(posted).toContain("/api/fit/cancel"));
  });
});

describe("a fit asked for on the way in", () => {
  it("starts as the page opens, on every slot", async () => {
    const { FitPanel } = await import("./FitView");
    sessionStorage.setItem("untwisted.fit-now", "int_1");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", null);
    const posted: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { posted.push(JSON.parse(String(init.body))); return new Response("{}"); }
      return previous(path, init);
    });
    render(<FitPanel id="int_1" />);
    await vi.waitFor(() => expect(posted).toEqual([{ slot: null, exclude_slots: [], limit: null, confirms: null }]));
    expect(sessionStorage.getItem("untwisted.fit-now")).toBeNull();
    window.location.hash = "";
  });
});

describe("what fitting has found, while it is being found again", () => {
  it("shows the latest fit a slot, dimmed while a fit runs", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    const fit = (config: string, at: string) => ({ slot: "gpu1", slot_id: "s", tier: 2, config, config_id: "c",
      fitted_at: at, stale: [], improvable: [], need_tokens: 1, measured: null, attempts: [], points: [], compromises: [] });
    serve("/api/intents/int_1/fits", [fit("old one", "2026-12-01"), fit("new one", "2026-12-04")]);
    serve("/api/fit", { intent: "int_1", name: "Coder", state: "running", events: [] });
    render(<FitPanel id="int_1" />);
    expect(await screen.findByText(/gpu1: new one/)).toBeTruthy();
    expect(screen.queryByText(/gpu1: old one/)).toBeNull();
    expect(screen.getByText(/A fit is under way/)).toBeTruthy();
    window.location.hash = "";
  });
});

describe("a start, as it was started", () => {
  it("shows the file and command it was started with", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 1 } } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit", { intent: "int_1", name: "Coder", state: "done", events: [
      { type: "fit.attempt", data: { intent: "int_1", slot: "gpu1", n: 1, kv_cache_dtype: "fp8", outcome: "short",
        detail: "refused", log: [], config_yaml: "# env: CUDA_VISIBLE_DEVICES=1\\nmodel: org/m\\n",
        command: "vllm serve --config config.yaml --host 127.0.0.1 --port 8000" } }] });
    render(<FitPanel id="int_1" />);
    fireEvent.click(await screen.findByText("config"));
    expect(screen.getByText(/CUDA_VISIBLE_DEVICES=1/)).toBeTruthy();
    expect(screen.getByText(/vllm serve --config config.yaml/)).toBeTruthy();
    window.location.hash = "";
  });
});

describe("the regression suite", () => {
  it("shows the suite, takes a model into it, and reads a run's findings", async () => {
    const { Regress } = await import("./Regress");
    const summary = { fitted_at: "t", kept: true, quant: "EXL3@4.0bpw", kv_cache_dtype: "fp8", context: 262144,
                      offload_gib: 7, slowdown: 0.27, tokens: 264000, starts: 3, downloaded: [], hindered: [], seconds: 600 };
    serve("/api/regress", { suite: [{ intent: "int_1", name: "Qwen4", handle: "qwen4", slots: null }],
                            runs: [{ id: "reg_1", started_at: 0, ended_at: 1, state: "done", counts: { held: 0, changed: 0, regressed: 1 } }] });
    serve("/api/regress/runs/reg_1", { id: "reg_1", started_at: 0, ended_at: 1, state: "done",
      counts: { held: 0, changed: 0, regressed: 1 }, items: [
        { intent: "int_1", name: "Qwen4", handle: "qwen4", slot: "dual", before: summary,
          after: { ...summary, downloaded: ["org/m@6.0bpw"] }, verdict: "regressed",
          findings: [{ level: "bad", what: "downloaded org/m@6.0bpw" }] }] });
    serve("/api/intents", [
      { id: "int_1", name: "Qwen4", handle: "qwen4", model: "m", modes: [], runs: [], former_handles: [], requirements: { quant: "q" } },
      { id: "int_2", name: "LFM", handle: "lfm", model: "m", modes: [], runs: [], former_handles: [], requirements: { quant: "q" } }]);
    serve("/api/box", { gpus: [], slots: [{ name: "dual" }, { name: "half" }], memory: null, observations: {} });
    const put: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "PUT") { put.push(JSON.parse(String(init.body))); return previous("/api/regress"); }
      return previous(path, init);
    });
    render(<Regress />);
    expect(await screen.findByText("downloaded org/m@6.0bpw")).toBeTruthy();
    expect(screen.getByText("regressed")).toBeTruthy();
    const lfm = screen.getByText("lfm").closest("tr")!.querySelector("input")!;
    fireEvent.click(lfm);
    await vi.waitFor(() => expect(put.length).toBe(1));
    expect(put[0]).toEqual({ items: [{ intent: "int_1", slots: null }, { intent: "int_2", slots: null }] });
    vi.stubGlobal("fetch", previous);
  });
});

describe("a fit made stale elsewhere", () => {
  it("is shown stale as soon as its slot changes, without a reload", async () => {
    const { FitSummary } = await import("./Intents");
    const fit = { slot: "half", slot_id: "slot_h", config: "c", stale: [] as string[], degraded: [], improvable: [] };
    serve("/api/intents/int_1/fits", [fit]);
    render(<FitSummary intent="int_1" />);
    expect(await screen.findByText(/half: fitted/)).toBeTruthy();
    serve("/api/intents/int_1/fits", [{ ...fit, stale: ["the slot's budget shrank from 7.8 to 7.0 GiB a card"] }]);
    act(() => FakeSource.last!.emit("slots.changed", {}));
    expect(await screen.findByText(/half: stale/)).toBeTruthy();
  });
});

describe("the dashboard, on what the box was measured at", () => {
  it("gives each card its link and the model cache's disk its read, the disk it is on now", async () => {
    serve("/api/engines", []);
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX 3060", total_gib: 12,
      capacity_gib: null, present: true, index: 0, watch: null }] });
    serve("/api/box", { gpus: [], slots: [], memory: { total_gib: 21.5, available_gib: 17.6, limit_gib: null },
      cache_disk: "disk:dev2", observations: {
        "link:gpu0": { uva_gbps: 8.21, observed_at: "2026-12-12T06:00:00Z" },
        "disk:dev1": { gbps: 0.59, direct: true, observed_at: "2026-12-11T06:00:00Z" },   // the cache, before it moved
        "disk:dev2": { gbps: 2.38, direct: true, observed_at: "2026-12-12T06:00:00Z" } } });
    render(<Engines />);
    expect(await screen.findByText(/link 8.21 GB\/s/)).toBeTruthy();
    expect(screen.getByText(/2.38 GB\/s read/)).toBeTruthy();
    expect(screen.queryByText(/0.59/)).toBeNull();
  });
});

describe("storage, a download as it goes", () => {
  it("says its rate and time left, a stall, and pauses and resumes", async () => {
    const { Storage } = await import("./Storage");
    const d = { key: "org/m@4.0bpw", repo: "org/m", revision: "4.0bpw", state: "running", bytes: 2 ** 30,
                total: 4 * 2 ** 30, error: null, waiting: 0, rate: 50 * 2 ** 20, eta_s: 61, stalled_s: 0 };
    serve("/api/storage", { cache: "/hub", disk: null, repos: [], downloads: [d] });
    const asked: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { asked.push(path); return new Response("{}"); }
      return previous(path, init);
    });
    render(<Storage />);
    expect(await screen.findByText(/50 MiB\/s, about 61 s left/)).toBeTruthy();
    fireEvent.click(screen.getByText("pause"));
    await vi.waitFor(() => expect(asked).toContain("/api/downloads/pause"));
    act(() => FakeSource.last!.emit("download.progress", { ...d, stalled_s: 45 }));
    expect(await screen.findByText(/nothing arrived for 45 s/)).toBeTruthy();
    act(() => FakeSource.last!.emit("download.progress", { ...d, state: "paused", rate: null, eta_s: null }));
    expect(await screen.findByText(/paused/)).toBeTruthy();
    fireEvent.click(screen.getByText("resume"));
    await vi.waitFor(() => expect(asked).toContain("/api/downloads"));
    vi.stubGlobal("fetch", previous);
  });
});

describe("a hand-made configuration, edited", () => {
  it("opens its file, and saves the changed text in place", async () => {
    serve("/api/intents", [{ id: "int_2", name: "Test", handle: "test", model: null, modes: [], runs: [],
      configuration: "cfg_1", former_handles: [], requirements: null }]);
    serve("/api/catalogue", []);
    serve("/api/configs/cfg_1/yaml", { id: "cfg_1", name: "test", content: "model: org/m\nmax_model_len: 8192\n", fitted: false });
    const put: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "PUT") { put.push(JSON.parse(String(init.body))); return new Response("{}"); }
      return previous(path, init);
    });
    render(<Intents />);
    fireEvent.click(await screen.findByText("test"));
    fireEvent.click(await screen.findByText("edit its configuration"));
    const area = await screen.findByDisplayValue(/max_model_len: 8192/);
    fireEvent.change(area, { target: { value: "model: org/m\nmax_model_len: 16384\n" } });
    fireEvent.click(screen.getByText("Save"));
    await vi.waitFor(() => expect(put).toEqual([{ content: "model: org/m\nmax_model_len: 16384\n" }]));
    expect(await screen.findByText(/it runs this from its next start/)).toBeTruthy();
    vi.stubGlobal("fetch", previous);
  });
});

describe("the dashboard, on what the engines are built on", () => {
  it("says vLLM's base release and exllamav3's version", async () => {
    serve("/api/engines", []);
    serve("/api/devices", { wsl: false, devices: [{ uuid: "GPU-a", name: "RTX 3060", total_gib: 12,
      capacity_gib: null, present: true, index: 0, watch: null }] });
    serve("/api/box", { gpus: [], slots: [], memory: null, observations: {}, cache_disk: null,
      software: { vllm: "0.35", exllamav3: "0.0.21" } });
    render(<Engines />);
    expect(await screen.findByText(/Engines run on vLLM 0.35 · exllamav3 0.0.21/)).toBeTruthy();
  });
});

describe("updates, each reviewed and approved on its own", () => {
  it("shows an update's commits and a changed file before and after, and approves what was reviewed", async () => {
    const { UpdatesCheck } = await import("./Updates");
    const held = "a".repeat(40), hub = "b".repeat(40);
    const row = { key: "weights:org/m@4.0bpw", kind: "weights", repo: "org/m", ref: "4.0bpw", held, hub,
                  used_by: ["coder @ card0"], weights: true, target: "ref", reads: ["*"], gone: false, error: null, approved: null,
                  changed: [{ path: "config.json", change: "modified", old_size: 100, new_size: 120 },
                            { path: "model.safetensors", change: "modified", old_size: 2 ** 30, new_size: 2 ** 30 }] };
    serve("/api/updates", { state: "done", checked_at: Date.now() / 1000, components: [
      row, { ...row, key: "tokenizer:org/t@main", kind: "tokenizer", repo: "org/t", ref: "main", changed: [] }],
      buckets: [] });
    serve(`/api/updates/review?key=${encodeURIComponent(row.key)}`, { ...row, found: true, commits: [
      { id: hub, title: "fix rope scaling", message: "fix rope scaling\n\nit was wrong", authors: ["someone"], date: "2026-12-20T00:00:00" }] });
    serve(`/api/updates/text?key=${encodeURIComponent(row.key)}&path=config.json&side=old`, { text: '{\n "rope": 1\n}' });
    serve(`/api/updates/text?key=${encodeURIComponent(row.key)}&path=config.json&side=new`, { text: '{\n "rope": 2\n}' });
    const approved: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/updates/approve") { approved.push(JSON.parse(String(init?.body))); return new Response("{}"); }
      return previous(path, init);
    });
    render(<UpdatesCheck />);
    expect(await screen.findByText(/1 update to what is in use/)).toBeTruthy();
    expect(screen.getByText(/1 more moved upstream without changing anything read here/)).toBeTruthy();
    expect(screen.getByText(/the hub\s+signs nothing/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /approve/ })).toBeNull();   // not before it is reviewed
    fireEvent.click(screen.getByText("review"));
    expect(await screen.findByText("fix rope scaling")).toBeTruthy();
    expect(screen.getByText("bbbbbbbbbb").closest("a")!.getAttribute("href"))
      .toBe(`https://huggingface.co/org/m/commit/${hub}`);
    // Weights are not shown as text; a config is.
    const files = document.querySelectorAll(".changedfiles li");
    expect(files[1].querySelector("button")).toBeNull();
    fireEvent.click(files[0].querySelector("button")!);
    expect(await screen.findByText(/"rope": 2/)).toBeTruthy();
    expect(screen.getByText(/"rope": 2/).closest("div")!.className).toBe("diffadd");
    fireEvent.click(screen.getByText("Approve bbbbbbbbbb"));
    await vi.waitFor(() => expect(approved).toEqual([{ key: row.key, commit: hub }]));
  });

  it("says a template's file is gone from the new commit, and does not offer to approve it", async () => {
    const { UpdatesCheck } = await import("./Updates");
    const row = { key: "template:cat_t", kind: "template", repo: "org/templates", ref: "main",
                  held: "a".repeat(40), hub: "b".repeat(40), used_by: ["coder:fixed"], weights: false,
                  target: "template", reads: ["chat_template.jinja"], gone: false, error: null, approved: null,
                  changed: [{ path: "chat_template.jinja", change: "removed", old_size: 900, new_size: null }] };
    serve("/api/updates", { state: "done", components: [row], buckets: [] });
    serve(`/api/updates/review?key=${encodeURIComponent(row.key)}`, { ...row, found: true, commits: [
      { id: "b".repeat(40), title: "move templates into qwen3/ and qwen4/", message: "", authors: ["f"], date: null }] });
    render(<UpdatesCheck />);
    fireEvent.click(await screen.findByText("review"));
    expect(await screen.findByText(/the template this reads, is not in bbbbbbbbbb/)).toBeTruthy();
    expect((screen.getByText("Approve bbbbbbbbbb").closest("button") as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("a fit's priorities", () => {
  it("says each met or short, in the list's order, and how many fell short", async () => {
    const { Fits } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{
      slot: "card0", slot_id: "slot_a", tier: 2, config: "Coder @ card0", config_id: "cfg_1",
      fitted_at: "now", stale: [], improvable: [], degraded: [], need_tokens: null, measured: null,
      attempts: [], points: [], compromises: [],
      items: [
        { n: 1, item: { attribute: "context", target: 32768 }, said: "context 32768",
          achieved: 131072, achieved_said: "131,072 tokens", met: true, estimated: false },
        { n: 2, item: { attribute: "quality", target: 5, measure: "bpw" }, said: "quality 5 bpw",
          achieved: 4, achieved_said: "4 bpw", met: false, estimated: false },
        { n: 3, item: { attribute: "performance", target: 0.7 }, said: "performance 0.7",
          achieved: 0.82, achieved_said: "82% of base, estimated", met: true, estimated: true },
        { n: 4, item: { attribute: "context", best: true }, said: "best context",
          achieved: 131072, achieved_said: "131,072 tokens", met: null, estimated: false }],
    }]);
    render(<Fits intent="int_1" />);
    const short = (await screen.findByText("4 bpw")).closest("li")!;
    expect(short.className).toBe("short");
    expect(screen.getByText("82% of base, estimated").closest("li")!.className).toBe("met");
    expect(screen.getAllByText("131,072 tokens")[1].closest("li")!.className).toBe("even");
  });
});

describe("a refit", () => {
  it("says what changed in a line, the fit it replaced folded under it", async () => {
    const { Fits } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{
      slot: "single", slot_id: "slot_a", tier: 2, config: "Coder @ single", config_id: "cfg_2",
      fitted_at: "2026-12-28T06:00:00Z", stale: [], improvable: [], degraded: [], need_tokens: null,
      measured: null, attempts: [], points: [], compromises: [], items: [],
      changes: ["speculator dflash o/d → dspark o/s", "performance 116% → 151%"],
      previous: { fitted_at: "2026-12-28T04:40:00Z", config: "Coder @ single", kept: {},
                  attempts: [{ n: 1, quant: "EXL3@6.00bpw", kv_cache_dtype: "auto", context: 262144,
                               outcome: "fits", detail: "1.12x measured alone" }],
                  items: [{ n: 1, item: { attribute: "performance", target: 1.2 }, said: "performance 1.2",
                            achieved: 1.16, achieved_said: "116% of base", met: false, estimated: false }] },
    }]);
    render(<Fits intent="int_1" />);
    const line = await screen.findByText(/since the last fit .*speculator dflash o\/d → dspark o\/s · performance 116% → 151%/);
    const folded = line.closest("details")!;
    expect(folded.open).toBe(false);
    expect(folded.textContent).toContain("1.12x measured alone");
    expect(folded.textContent).toContain("116% of base");
  });
});

describe("the UI backlog of 2026-12-30", () => {
  it("leaves a fit's failed trials to its own page, and dismisses the rest all at once", async () => {
    serve("/api/engines", [{ ...engine, state: "ready" }, { ...engine, id: "run_2", state: "ready" },
                           { ...engine, id: "run_3", state: "ready" }]);
    const stopped: string[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") { stopped.push(path); return new Response("{}", { status: 404 }); }
      return previous(path, init);
    });
    render(<Engines />);
    await screen.findAllByText("ready");
    act(() => FakeSource.last!.emit("engine.state", { ...engine, id: "run_3", trial: true, state: "failed",
      failure_summary: "out of memory" }));
    expect(screen.queryByText(/out of memory/)).toBeNull();                 // the fit's to say
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "failed", failure_summary: "died" }));
    expect(await screen.findByText("An engine failed")).toBeTruthy();
    expect(screen.queryByText("dismiss all")).toBeNull();                   // one: its own button
    act(() => FakeSource.last!.emit("engine.state", { ...engine, id: "run_2", state: "failed", failure_summary: "died" }));
    fireEvent.click(await screen.findByText("dismiss all"));
    await vi.waitFor(() => expect(screen.queryByText(/engines? failed/)).toBeNull());
    expect(stopped.sort()).toEqual(["/api/engines/run_1/stop", "/api/engines/run_2/stop"]);
  });

  it("offers to accept a fit short only once a start in the slot loaded", async () => {
    const { FitPanel } = await import("./FitView");
    window.location.hash = "#/fit/int_1";
    serve("/api/intents", [{ id: "int_1", name: "Coder", handle: "coder", model: "Org/M", modes: [], runs: [],
      former_handles: [], requirements: { quant: "EXL3", revision: "4.0bpw" } }]);
    serve("/api/slots", []);
    serve("/api/intents/int_1/fits", []);
    serve("/api/fit/queue", []);
    serve("/api/fit", { intent: "int_1", name: "Coder", state: "running", events: [
      { type: "fit.started", data: { intent: "int_1", slots: ["card0"] } },
      { type: "fit.attempt", data: { intent: "int_1", slot: "card0", n: 1, kv_cache_dtype: "auto",
                                     outcome: "starting", detail: "" } }] });
    render(<FitPanel id="int_1" />);
    expect(await screen.findByText("Cancel the fit")).toBeTruthy();
    expect(screen.queryByText(/Accept the best so far/)).toBeNull();
    act(() => FakeSource.last!.emit("fit.attempt", { intent: "int_1", slot: "card0", n: 1, kv_cache_dtype: "auto",
      outcome: "short", detail: "too little KV", config_id: "cfg_t", context: 65536, tokens: 40000 }));
    expect(await screen.findByText(/Accept the best so far/)).toBeTruthy();
    // On to the next slot: nothing loaded there yet, so nothing to accept.
    act(() => FakeSource.last!.emit("fit.slot", { intent: "int_1", slot: "card0", outcome: "short" }));
    act(() => FakeSource.last!.emit("fit.attempt", { intent: "int_1", slot: "card1", n: 1, kv_cache_dtype: "auto",
      outcome: "starting", detail: "" }));
    await vi.waitFor(() => expect(screen.queryByText(/Accept the best so far/)).toBeNull());
    window.location.hash = "";
  });

  it("folds what a fit would start with by its triangle alone, read when first opened", async () => {
    const { Fits } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{ slot: "card0", slot_id: "slot_1", tier: 2, config: "c", config_id: "cfg",
      fitted_at: "now", stale: [], improvable: [], need_tokens: 1, measured: null, attempts: [], points: [],
      compromises: [] }]);
    serve("/api/intents/int_1/fits/slot_1/preview", { config_yaml: "model: org/m", command: "vllm serve" });
    render(<Fits intent="int_1" />);
    const summary = await screen.findByText(/what it would start with/);
    expect(screen.queryByText("hide")).toBeNull();
    const details = summary.closest("details")!;
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(await screen.findByText(/model: org\/m/)).toBeTruthy();
    expect(screen.queryByText("hide")).toBeNull();
  });

  it("takes a revision off the page once removed, without waiting to read the cache again", async () => {
    const { Storage } = await import("./Storage");
    const rev = (c: string, name: string) => ({ commit: c.repeat(40), commits: [c.repeat(40)], names: [name],
      files: 3, bytes: 2 ** 30, own_bytes: 2 ** 30, downloaded_at: 0, used_by: [], running: [] });
    serve("/api/storage", { cache: "/hub", disk: null, downloads: [], repos: [
      { kind: "model", repo: "org/m", bytes: 2 * 2 ** 30, incomplete_bytes: 0, revisions: [rev("a", "2.0bpw"), rev("b", "3.0bpw")] }] });
    render(<Storage />);
    fireEvent.click(await screen.findByText("org/m"));
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "DELETE") return new Response('{"freed": 1, "note": "0.5 GiB of shared payloads were left"}');
      if (path === "/api/storage") return new Promise<Response>(() => {});   // a large cache, still reading
      return previous(path, init);
    });
    fireEvent.click(screen.getAllByText("remove")[0]);
    fireEvent.click(screen.getAllByText("remove").find((b) => b.closest(".confirm"))!);
    await vi.waitFor(() => expect(screen.queryByText("2.0bpw")).toBeNull());
    expect(screen.getByText("3.0bpw")).toBeTruthy();
    expect(screen.getByText(/shared payloads were left/)).toBeTruthy();    // said, its row gone
    vi.stubGlobal("fetch", previous);
  });
});

describe("an edit not yet saved", () => {
  it("says against each slot's fit what its list would keep instead, and what needs a refit", async () => {
    const { Fits } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{
      slot: "card0", slot_id: "slot_a", tier: 2, config: "Coder @ card0", config_id: "cfg_1",
      fitted_at: "now", stale: [], improvable: [], degraded: [], need_tokens: null, measured: null,
      attempts: [], points: [], compromises: [], items: [] }]);
    const asked: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/intents/int_1/fits/preview" && init?.method === "POST") {
        asked.push(JSON.parse(String(init.body)));
        return new Response(JSON.stringify([{ slot: "card0", slot_id: "slot_a", choice: null, why: null,
          beyond: null, changes: ["KV fp8 → auto", "context 256K → 168K"],
          items: [{ n: 1, item: { attribute: "kv_precision", target: "auto" }, said: "KV auto",
                    achieved: "auto", achieved_said: "auto KV", met: true, estimated: false }] }]));
      }
      return previous(path, init);
    });
    const list = [{ attribute: "kv_precision", target: "auto" }, { attribute: "context", best: true }];
    render(<Fits intent="int_1" draft={{ priorities: list, floor_context: null, otherChanged: true }} />);
    const line = await screen.findByText(/with your changes: KV fp8 → auto · context 256K → 168K/);
    expect(line.textContent).toContain("your other changes need a refit to say");
    expect(asked[0]).toEqual({ priorities: list, floor_context: null });
    expect(line.closest("details")!.textContent).toContain("auto KV");
  });
});

describe("a model's card", () => {
  it("says what all its fits share, then each slot's highlights in a line", async () => {
    const { fitSaid } = await import("./Intents");
    const req = { quant: "EXL3", revision: "4.0bpw", at_least: { context: 32768, sequences: 4, kv_reserve: 1 },
      at_most: { slowdown: 0.3 }, exclude: {}, prefer: [] };
    const fit = { slot: "dual", slot_id: "s", tier: 2, config: "Coder @ dual", config_id: "c", fitted_at: "now",
      stale: [], improvable: [], need_tokens: null, measured: null, attempts: [], points: [], compromises: [],
      kept: { quant: { quant: "EXL3-yeasah", revision: "6.00bpw" }, context: 262144, sequences: 4,
              kv_cache_dtype: "fp8", offload_gib: 7, tokens: 1638400, slowdown: 0.06, speedup: 1.3,
              speculator: { method: "mtp" } } };
    expect(fitSaid(fit, req)).toBe("EXL3-yeasah@6.00bpw · 8-bit fp8 KV · 256K context, 1.6M tokens of KV · "
      + "4 at once · 122% of base, mtp 1.3× · 7 GiB host RAM");
    // KV no more than the context's, nothing offloaded, no speculator: none of it said.
    const plain = { ...fit, kept: { ...fit.kept, tokens: 300000, offload_gib: 0, speedup: null, speculator: null } };
    expect(fitSaid(plain, req)).toBe("EXL3-yeasah@6.00bpw · 8-bit fp8 KV · 256K context · 4 at once · 94% of base");
  });
});

describe("a completed fit", () => {
  it("keeps each slot's starts to review, folded, logs and all", async () => {
    const { Fits } = await import("./Intents");
    serve("/api/intents/int_1/fits", [{
      slot: "single", slot_id: "slot_a", tier: 2, config: "Coder @ single", config_id: "cfg_1",
      fitted_at: "now", stale: [], improvable: [], degraded: [], need_tokens: null, measured: null,
      points: [], compromises: [], items: [],
      attempts: [
        { n: 1, quant: "EXL3@2.00bpw", kv_cache_dtype: "auto", context: 24576, outcome: "unchosen",
          detail: "24,616 tokens of KV cache, 24,576 needed", log: ["INFO started"] },
        { n: 2, quant: "EXL3@2.00bpw", kv_cache_dtype: "turboquant_4bit_nc", context: 464896, outcome: "fits",
          detail: "decode 39.2 ms a token, ~46% of base" }] }]);
    render(<Fits intent="int_1" />);
    const starts = (await screen.findByText("its starts (2)")).closest("details")!;
    expect(starts.open).toBe(false);
    expect(starts.textContent).toContain("~46% of base");
    fireEvent.click(within(starts).getByText("log"));
    expect(within(starts).getByText("INFO started")).toBeTruthy();
  });
});

describe("a fit's grid", () => {
  it("says one figure throughout: performance everywhere where any cell has one", async () => {
    const { PointGrid } = await import("../components/PointGrid");
    const pt = (d: string, slowdown: number | null, tokens: number | null) => ({
      kv_cache_dtype: d, context: 32768, feasible: true, why: null, token_ms: null, slowdown,
      vram_share: null, kv_tokens: tokens, measured: false });
    render(<PointGrid points={[pt("fp8", null, 120000), pt("turboquant_4bit_nc", 0.2, 200000)]} />);
    expect(screen.getByText("100%").title).toContain("117K tok of KV");
    expect(screen.getByText("80%")).toBeTruthy();
    expect(screen.queryByText(/K tok$/)).toBeNull();
  });
});

describe("a fit's grid, sliced", () => {
  it("shows the kept option at the kept concurrency, its own contexts, and another chosen", async () => {
    const { GridSlice, keptSlice } = await import("../components/PointGrid");
    const pt = (quant: string, context: number, sequences: number, tokens: number) => ({
      kv_cache_dtype: "fp8", context, feasible: true, why: null, token_ms: null, slowdown: null,
      vram_share: null, kv_tokens: tokens, measured: false, quant, sequences, kv_reserve: 1 });
    const points = [pt("Q@2.0bpw", 32768, 1, 100 * 1024), pt("Q@2.0bpw", 49152, 1, 101 * 1024),
                    pt("Q@3.0bpw", 32768, 4, 50 * 1024), pt("Q@3.0bpw", 40960, 4, 51 * 1024),
                    pt("Q@3.0bpw", 32768, 1, 60 * 1024)];
    const keep = keptSlice({ quant: { quant: "Q", revision: "3.0bpw" }, sequences: 4, kv_reserve: 1 });
    render(<GridSlice points={points} keep={keep} />);
    expect(screen.getByText("50K tok")).toBeTruthy();
    expect(screen.queryByText("100K tok")).toBeNull();
    expect(screen.queryByText("60K tok")).toBeNull();            // another rung of the same
    expect(screen.queryByText("48K")).toBeNull();                // another option's context
    fireEvent.change(screen.getByLabelText("grid concurrency"), { target: { value: "1 at once" } });
    expect(screen.getByText("60K tok")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("grid option"), { target: { value: "Q@2.0bpw" } });
    expect(screen.getByText("100K tok")).toBeTruthy();
    expect(screen.getByText("48K")).toBeTruthy();
  });
});
