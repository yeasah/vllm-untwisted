import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { EvalMember } from "../api/client";
import { responses, serve } from "../test-setup";
import { said } from "./ConcurrencyEditor";
import { DEFAULT_PRIORITIES, lint, PriorityList, type PriorityItem } from "./PriorityList";
import type { QualityContext } from "./QualityEditor";

afterEach(cleanup);
const CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144];

function mount(items: PriorityItem[] = DEFAULT_PRIORITIES, quality?: QualityContext) {
  let now = items;
  // Kept live through every change, as the guide keeps it: an editor open stays open.
  const list = () => <PriorityList items={now} contexts={CONTEXTS} measures={["bpw", "kld"]}
                                   quality={quality} onChange={(n) => { now = n; view.rerender(list()); }} />;
  const view = render(list());
  return { get: () => now };
}

function member(label: string, vram: number, kld: number, family: string | null = "exl3"): EvalMember {
  return { label, repo: "org/m", revision: label, engine: "vllm", vram_gib: vram,
           kld: { chat: kld, agentic: kld }, retention: null, retention_interval: null,
           confident_errors: null, confident_errors_interval: null,
           quant: family ? { id: "q", name: "EXL3" } : null, family, stale: false };
}

describe("priority list", () => {
  it("edits an item in line, moves it, and keeps the best-possible item last", () => {
    const list = mount();
    fireEvent.change(screen.getByLabelText("performance"), { target: { value: "85" } });
    expect(list.get()[2]).toEqual({ attribute: "performance", target: 0.85 });
    cleanup();
    const again = mount();
    fireEvent.click(screen.getAllByLabelText("down")[0]);
    expect(again.get().map((p) => p.attribute)).toEqual(
      ["quality", "context", "performance", "concurrency", "kv_precision", "context"]);
    expect(again.get()[5]).toEqual({ attribute: "context", best: true });
  });

  it("adds an item before the last, and removes one", () => {
    const list = mount();
    fireEvent.click(screen.getByText("+ context"));
    expect(list.get().length).toBe(7);
    expect(list.get()[6].best).toBe(true);
    cleanup();
    const again = mount();
    fireEvent.click(screen.getAllByLabelText("remove")[0]);
    expect(again.get()[0].attribute).toBe("quality");
  });

  it("shows a best-possible item before the last as one, and gives it a target", () => {
    const list = mount([{ attribute: "context", target: 32768 }, { attribute: "context", best: true },
                        { attribute: "performance", best: true }]);
    expect(screen.queryByDisplayValue("NaN")).toBeNull();
    fireEvent.click(screen.getByText("give a target"));
    expect(list.get()[1]).toEqual({ attribute: "context", target: 32768 });
  });

  it("says what can change nothing, as the manager does", () => {
    expect(lint(DEFAULT_PRIORITIES)).toEqual([]);
    const said = lint([
      { attribute: "context", target: 65536 }, { attribute: "context", target: 32768 },
      { attribute: "kv_precision", target: "fp8" }, { attribute: "kv_precision", target: "nvfp4" },
      { attribute: "quality", target: 0.02, measure: "kld" }, { attribute: "quality", target: 0.01, measure: "kld" },
      { attribute: "performance", best: true },
    ]);
    expect(said.map((s) => s.split(" ")[1])).toEqual(["2", "4"]);
    mount([{ attribute: "context", target: 65536 }, { attribute: "context", target: 32768 },
           { attribute: "performance", best: true }]);
    expect(screen.getByText(/item 2 .* changes nothing/)).toBeTruthy();
  });

  it("edits quality in its editor: the family's rungs, the default as it comes out here", () => {
    const list = mount(DEFAULT_PRIORITIES, { bits: [2, 3, 4, 6], defaultBits: 3 });
    expect(screen.getByText(/the default \(3 bpw here\)/)).toBeTruthy();
    fireEvent.click(screen.getByLabelText("edit quality"));
    const dialog = screen.getByRole("dialog", { name: "Quality" });
    expect(within(dialog).getByText("3 of the family's 4 bit rates meet it.")).toBeTruthy();
    fireEvent.click(within(dialog).getByText("4.00"));
    expect(list.get()[1]).toEqual({ attribute: "quality", target: 4, measure: "bpw" });
    expect(within(dialog).getByText("2 of the family's 4 bit rates meet it.")).toBeTruthy();
    fireEvent.click(within(dialog).getByText("Done"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("takes a family point's figure, and a reference as no worse than it", () => {
    const members = [member("org/m@3.0bpw", 10, 0.05), member("org/m@4.0bpw", 13, 0.02),
                     member("ref:other/m-gguf@Q4_K_M", 12, 0.03, null)];
    const list = mount(DEFAULT_PRIORITIES, { bits: [3, 4], defaultBits: 3, members, use: "chat", family: "exl3" });
    fireEvent.click(screen.getByLabelText("edit quality"));
    const dialog = screen.getByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "KLD" }));
    // The family's middle, to start: 0.05 or 0.02 of two.
    expect(list.get()[1].measure).toBe("kld");
    const pts = dialog.querySelectorAll("circle");
    fireEvent.click(pts[1]);
    expect(list.get()[1].target).toBe(0.02);
    expect(within(dialog).getByText(/1 of the 2 exl3 quants scored meet it/)).toBeTruthy();
    fireEvent.click(dialog.querySelector("rect.other")!);
    expect(list.get()[1].target).toEqual({ no_worse_than: "ref:other/m-gguf@Q4_K_M" });
    expect(within(dialog).getByText(/1 of the 2 exl3 quants scored meet it/)).toBeTruthy();
  });

  it("shows a figure taken from the chart to four places, and shares as percentages", () => {
    const members = [member("org/m@3.0bpw", 10, 0.0234567891), member("org/m@4.0bpw", 13, 0.0123456789)];
    const list = mount([{ attribute: "quality", target: 0.0234567891, measure: "kld" }, { attribute: "context", best: true }],
                       { bits: [3, 4], defaultBits: 3, members, use: "chat", family: "exl3" });
    fireEvent.click(screen.getByLabelText("edit quality"));
    const box = within(screen.getByRole("dialog")).getByLabelText("quality") as HTMLInputElement;
    expect(box.value).toBe("0.02346");
    expect(list.get()[0].target).toBe(0.0234567891);           // kept as it was taken
    cleanup();
    const shares = mount([{ attribute: "quality", target: 0.9, measure: "retention" }, { attribute: "context", best: true }],
                         { bits: [], defaultBits: null, members: [], use: "chat", family: "exl3" });
    fireEvent.click(screen.getByLabelText("edit quality"));
    const pctBox = within(screen.getByRole("dialog")).getByLabelText("quality") as HTMLInputElement;
    expect(pctBox.value).toBe("90");
    fireEvent.change(pctBox, { target: { value: "92.5" } });
    expect(shares.get()[0].target).toBeCloseTo(0.925);
  });

  it("edits concurrency in its editor, requests first, and says what it comes to", () => {
    const list = mount();
    fireEvent.click(screen.getByLabelText("edit concurrency"));
    const dialog = screen.getByRole("dialog", { name: "Concurrency" });
    fireEvent.click(within(dialog).getByRole("button", { name: "8" }));
    fireEvent.click(within(dialog).getByRole("button", { name: "2×" }));
    expect(list.get()[3].target).toEqual({ sequences: 8, kv_reserve: 2 });
    // Fewer at once: the reserve kept to one context a request.
    fireEvent.click(within(dialog).getByRole("button", { name: "1" }));
    expect(list.get()[3].target).toEqual({ sequences: 1, kv_reserve: 1 });
    expect(within(dialog).getByText(/One request at a time/)).toBeTruthy();
    expect(said(4, 2, 32768)).toBe("4 at once, KV for 64K tokens (2× 32K): 2 may use the whole context "
      + "at once, all 4 if each keeps to 50% of it -- 16K each.");
    expect(said(4, 4, 32768)).toMatch(/every one of the 4 may use the whole context at once\.$/);
  });

  it("asks throughput mode of concurrency once met, and LoRAs in a batch where there are adapters", () => {
    const list = mount();
    fireEvent.click(screen.getByLabelText("edit concurrency"));
    const dialog = screen.getByRole("dialog", { name: "Concurrency" });
    expect(within(dialog).queryByLabelText("LoRAs in one batch")).toBeNull();   // no adapters
    fireEvent.click(within(dialog).getByLabelText("throughput mode"));
    expect(list.get()[3].target).toEqual({ sequences: 4, kv_reserve: 1, throughput: true });
    fireEvent.click(within(dialog).getByText("Done"));
    expect(screen.getByText(/4 at once, sharing 1× the KV, then throughput mode/)).toBeTruthy();
  });
});

describe("priority list, dragged", () => {
  it("shows the order a drop would make as it goes, and makes it on the drop", () => {
    const list = mount();
    const rows = () => [...document.querySelectorAll(".prioritylist li")];
    const attrs = () => rows().map((li) => (li.querySelector("select") as HTMLSelectElement).value);
    const dataTransfer = { effectAllowed: "" };
    fireEvent.dragStart(rows()[0], { dataTransfer });
    fireEvent.dragOver(rows()[2], { dataTransfer });
    // Shown where it would land, before letting go -- and nothing changed yet.
    expect(attrs()).toEqual(["quality", "performance", "context", "concurrency", "kv_precision", "context"]);
    expect(rows()[2].className).toBe("dragging");
    expect(list.get()).toBe(DEFAULT_PRIORITIES);
    // Over the last: it lands just above it, which stays last.
    fireEvent.dragOver(rows()[5], { dataTransfer });
    expect(attrs()).toEqual(["quality", "performance", "concurrency", "kv_precision", "context", "context"]);
    fireEvent.drop(rows()[4], { dataTransfer });
    expect(list.get().map((p) => p.attribute)).toEqual(
      ["quality", "performance", "concurrency", "kv_precision", "context", "context"]);
    expect(list.get()[5]).toEqual({ attribute: "context", best: true });
  });

  it("goes back as it was when let go outside the list", () => {
    const list = mount();
    const rows = () => [...document.querySelectorAll(".prioritylist li")];
    const dataTransfer = { effectAllowed: "" };
    fireEvent.dragStart(rows()[0], { dataTransfer });
    fireEvent.dragOver(rows()[3], { dataTransfer });
    fireEvent.dragEnd(rows()[3], { dataTransfer });
    expect(list.get()).toBe(DEFAULT_PRIORITIES);
    expect(rows().map((li) => li.className)).not.toContain("dragging");
    expect((rows()[0].querySelector("select") as HTMLSelectElement).value).toBe("context");
  });
});

describe("priority list, restored to the defaults", () => {
  afterEach(() => { delete responses["/api/priorities/default"]; });

  it("asks before replacing the whole list, and offers nothing already the defaults", async () => {
    mount();
    expect((screen.getByText("restore defaults") as HTMLButtonElement).disabled).toBe(true);
    cleanup();
    const changed = mount([{ attribute: "performance", target: 0.9 }, { attribute: "quality", best: true }]);
    fireEvent.click(screen.getByText("restore defaults"));
    expect(screen.getByText(/replace the whole list with the defaults\?/)).toBeTruthy();
    fireEvent.click(screen.getByText("cancel"));
    expect(changed.get()[0]).toEqual({ attribute: "performance", target: 0.9 });   // asked, not done
    fireEvent.click(screen.getByText("restore defaults"));
    fireEvent.click(screen.getByText("restore"));
    expect(changed.get()).toEqual(DEFAULT_PRIORITIES);
    expect((screen.getByText("restore defaults") as HTMLButtonElement).disabled).toBe(true);
  });

  it("restores the manager's defaults as they are now, not this page's copy of them", async () => {
    const now: PriorityItem[] = [{ attribute: "context", target: 65536 }, { attribute: "quality", best: true, measure: "bpw" }];
    serve("/api/priorities/default", now);
    const list = mount();
    // Its copy no longer the defaults: offered once the manager has said.
    await waitFor(() => expect((screen.getByText("restore defaults") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("restore defaults"));
    fireEvent.click(screen.getByText("restore"));
    expect(list.get()).toEqual(now);
  });
});
