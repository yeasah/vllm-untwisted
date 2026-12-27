import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { DEFAULT_PRIORITIES, lint, PriorityList, type PriorityItem } from "./PriorityList";

afterEach(cleanup);
const CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144];

function mount(items: PriorityItem[] = DEFAULT_PRIORITIES) {
  let now = items;
  const view = render(<PriorityList items={now} contexts={CONTEXTS} measures={["bpw", "kld"]}
                                    onChange={(n) => { now = n; view.rerender(
                                      <PriorityList items={now} contexts={CONTEXTS} measures={["bpw", "kld"]}
                                                    onChange={() => {}} />); }} />);
  return { get: () => now };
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
});
