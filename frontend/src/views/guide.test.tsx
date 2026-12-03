import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { FakeSource, serve } from "../test-setup";
import { Guide } from "./Guide";

const point = (dtype: string, context: number, slowdown: number, feasible: boolean) => ({
  kv_cache_dtype: dtype, context, feasible, why: feasible ? null : "too slow", token_ms: 15,
  slowdown, vram_share: 0.5, kv_tokens: null, measured: false,
});

describe("guide", () => {
  it("surveys a slot, then re-evaluates as bounds change, and applies a compromise", async () => {
    serve("/api/catalogue", [{ id: "cat_m", name: "Org/M", entries: {
      quant: [{ id: "cat_q", name: "EXL3", repo: "org/m" }] } }]);
    serve("/api/box", { slots: [{ id: "slot_a", name: "card0", gpus: [0], vram_gib: 15.5 }] });
    serve("/api/revisions?model=Org%2FM&quant=EXL3", { quant: "EXL3", repo: "org/m",
      revisions: [{ revision: "4.0bpw", cached: true }] });
    serve("/api/facts?repo=org%2Fm&revision=4.0bpw", { summary: {
      architecture: "M", experts: 256, experts_per_token: 8, max_position_embeddings: 262144,
      weights_gib: 18.7, vision_gib: 0 } });
    serve("/api/surveys", { id: "int_s", slot: "card0", model: "Org/M" });
    serve("/api/surveys/int_s", { id: "int_s", state: "done", model: "Org/M", slot: "card0",
                                  error: null, attempts: [] });
    const asked: unknown[] = [];
    const original = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/surveys/int_s/evaluate") {
        const bounds = JSON.parse(String(init?.body));
        asked.push(bounds);
        const ok = bounds.at_most.slowdown >= 0.05;
        return new Response(JSON.stringify({
          points: [point("fp8", 32768, 0.05, ok)],
          choice: ok ? point("fp8", 32768, 0.05, true) : null,
          compromises: ok ? [] : [{ bound: "slowdown", from: 0.03, to: 0.05, with: "fp8",
                                   detail: "at most 5% slower, with fp8 KV" }],
        }));
      }
      return original(path, init);
    });

    render(<Guide />);
    const select = async (label: RegExp, value: string) => {
      const el = (await screen.findByText(label)).closest("label")!.querySelector("select")!;
      await waitFor(() => expect([...el.options].some((o) => o.value === value)).toBe(true));
      fireEvent.change(el, { target: { value } });
    };
    await select(/^Model/, "Org/M");
    await select(/^Quant/, "EXL3");
    expect(await screen.findByText(/MoE, 8 of 256 experts/)).toBeTruthy();
    fireEvent.click(screen.getByText("Survey this slot"));
    await waitFor(() => expect(screen.getByText("cancel")).toBeTruthy());
    act(() => FakeSource.last!.emit("survey.done", { id: "int_s", state: "done" }));
    expect(await screen.findByText(/Chosen:/)).toBeTruthy();

    // A tighter ceiling: nothing fits, and the compromise is offered...
    const slider = screen.getByText(/^At most .* slower than resident$/).closest("label")!.querySelector("input")!;
    fireEvent.change(slider, { target: { value: "3" } });
    const offer = await screen.findByText("at most 5% slower, with fp8 KV");
    // ...and taking it makes it so.
    fireEvent.click(offer);
    expect(await screen.findByText(/Chosen:/)).toBeTruthy();
    expect((asked.at(-1) as { at_most: { slowdown: number } }).at_most.slowdown).toBe(0.05);
  });
});
