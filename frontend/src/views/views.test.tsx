import { act, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FakeSource, serve } from "../test-setup";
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
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "ready", port: 5000 }));
    expect(await screen.findByText("ready")).toBeTruthy();
    expect(screen.getByText("5000")).toBeTruthy();
    act(() => FakeSource.last!.emit("engine.state", { ...engine, state: "stopped" }));
    expect(await screen.findByText("Nothing is running.")).toBeTruthy();
  });
});

describe("intents", () => {
  it("states the bounds, and a fit's grid and compromises when opened", async () => {
    serve("/api/intents", [{
      id: "int_1", name: "Coder", handle: "coder", configuration_id: null,
      configuration: null, description: null, idle_release_minutes: null, origin: "authored",
      former_handles: [], model: "Org/M", modes: [], runs: [],
      requirements: {
        quant: "EXL3", revision: "4.0bpw",
        at_least: { context: 262144, sequences: 1, kv_reserve: 1 },
        at_most: { slowdown: 0.03 }, exclude: { kv_cache_dtype: ["nvfp4"] },
        prefer: ["kv_precision"], features: {}, offload: { gib: 16, families: ["experts"] },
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
    expect(await screen.findByText(/at most 3% slower/)).toBeTruthy();
    expect(screen.getByText(/never 4-bit nvfp4/)).toBeTruthy();
    act(() => screen.getByText("coder").click());
    expect(await screen.findByText("card0: nothing fits")).toBeTruthy();
    expect(screen.getByText(/would fit with at most 5% slower/)).toBeTruthy();
    expect(screen.getByText("11%").className).toContain("measured");
    expect(screen.getByText("256K")).toBeTruthy();
  });
});
