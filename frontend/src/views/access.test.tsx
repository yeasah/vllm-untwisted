import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { serve } from "../test-setup";
import { App } from "../App";
import { Settings } from "./Settings";

afterEach(cleanup);

/** The manager's answers: `me` as given, everything else as served. */
function manager(me: { status: number; body: unknown }, posted: { path: string; body: unknown }[] = []) {
  const previous = globalThis.fetch;
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/auth/me") return new Response(JSON.stringify(me.body), { status: me.status });
    if (init?.method === "POST") posted.push({ path, body: init.body ? JSON.parse(String(init.body)) : null });
    if (path === "/api/auth/login") {
      const ok = (posted.at(-1)!.body as { password: string }).password === "right password";
      return new Response(JSON.stringify(ok ? { user: { id: "user_1", name: "admin" } } : { detail: "no such account, or not its password" }),
                          { status: ok ? 200 : 401 });
    }
    return previous(path, init);
  });
  return posted;
}

describe("logging in", () => {
  it("shows nothing of the appliance until someone has", async () => {
    manager({ status: 401, body: { user: null, required: true, accounts: true } });
    render(<App />);
    expect(await screen.findByRole("button", { name: "Log in" })).toBeTruthy();
    expect(screen.queryByText("Dashboard")).toBeNull();
    fireEvent.change(screen.getByLabelText("Account"), { target: { value: "admin" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "wrong password" } });
    fireEvent.click(screen.getByRole("button", { name: "Log in" }));
    expect(await screen.findByText(/not its password/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "right password" } });
    fireEvent.click(screen.getByRole("button", { name: "Log in" }));
    expect(await screen.findByText("Dashboard")).toBeTruthy();
    expect(screen.getByText("log out")).toBeTruthy();
  });

  it("says how to make the first account when there is none", async () => {
    manager({ status: 401, body: { user: null, required: true, accounts: false } });
    render(<App />);
    expect(await screen.findByText("untwisted user add NAME")).toBeTruthy();
  });

  it("goes back to the login when a login ends while the page is open", async () => {
    manager({ status: 200, body: { user: { id: "user_1", name: "admin" }, required: true } });
    render(<App />);
    expect(await screen.findByText("Dashboard")).toBeTruthy();
    window.dispatchEvent(new CustomEvent("untwisted:logged-out"));
    expect(await screen.findByRole("button", { name: "Log in" })).toBeTruthy();
  });
});

describe("settings", () => {
  it("shows a new key once, and the router's state", async () => {
    serve("/api/settings", { on_demand: true, switch_idle_minutes: 5, idle_release_minutes: 30,
                             evals_repo: "yeasah/exl3-evals", evals_dir: "", router_requires_key: false });
    serve("/api/keys", []);
    serve("/api/users", [{ id: "user_1", name: "admin", created_at: "", last_login_at: null }]);
    serve("/api/intents", [{ id: "int_1", handle: "coder", name: "Coder" }]);
    const posted: { path: string; body: unknown }[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/keys" && init?.method === "POST") {
        posted.push({ path, body: JSON.parse(String(init.body)) });
        return new Response(JSON.stringify({ id: "key_1", name: "laptop", shown: "utw_abcdef…", scope: "serve",
          user: null, enabled: true, models: [{ id: "int_1", handle: "coder" }], extras: [],
          created_at: "", last_used_at: null, secret: "utw_abcdefSECRET" }), { status: 201 });
      }
      return previous(path, init);
    });
    render(<Settings />);
    expect(await screen.findByText(/Anyone who can reach the router/)).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("e.g. laptop, ci, opencode"), { target: { value: "laptop" } });
    fireEvent.click(screen.getByLabelText(/only some models/));
    fireEvent.click(await screen.findByText("coder"));
    fireEvent.click(screen.getByText("Make key"));
    expect(await screen.findByText("utw_abcdefSECRET")).toBeTruthy();
    expect(posted[0].body).toEqual({ name: "laptop", scope: "serve", models: ["int_1"], extras: [] });
    fireEvent.click(screen.getByText("done"));
    await waitFor(() => expect(screen.queryByText("utw_abcdefSECRET")).toBeNull());
  });
});

describe("settings fields", () => {
  it("keeps a timer changed without ever being focused -- Firefox's spinner arrows", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    serve("/api/settings", { on_demand: true, switch_idle_minutes: 5, idle_release_minutes: 30,
                             evals_repo: "", evals_dir: "", router_requires_key: true, default_intent: "" });
    serve("/api/keys", []);
    serve("/api/users", []);
    serve("/api/intents", []);
    serve("/api/settings/default", { intent: null, why: null });
    const patched: unknown[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (path === "/api/settings" && init?.method === "PATCH") {
        patched.push(JSON.parse(String(init.body)));
        return new Response(JSON.stringify({ on_demand: true, switch_idle_minutes: 6, idle_release_minutes: 30,
          evals_repo: "", evals_dir: "", router_requires_key: true, default_intent: "" }));
      }
      return previous(path, init);
    });
    render(<Settings />);
    const field = (await screen.findByText(/Switch after idle/)).closest("label")!.querySelector("input")!;
    fireEvent.change(field, { target: { value: "6" } });       // no focus, no blur
    expect(patched).toEqual([]);
    await vi.advanceTimersByTimeAsync(700);
    expect(patched).toEqual([{ switch_idle_minutes: 6 }]);
    vi.useRealTimers();
  });
});

describe("starting and adding by hand", () => {
  it("starts a model in a free slot its fits allow, from the dashboard", async () => {
    const { Engines } = await import("./Engines");
    serve("/api/engines", []);
    serve("/api/devices", { wsl: false, devices: [] });
    serve("/api/box", { gpus: [], slots: [], memory: null, observations: {} });
    serve("/api/engines/startable", [
      { intent: "int_1", handle: "coder", name: "Coder", slots: [
        { slot: "dual", slot_id: "slot_d", config: "Coder @ dual" },
        { slot: "single", slot_id: "slot_s", config: "Coder @ single" }] }]);
    const sent: { path: string; body: unknown }[] = [];
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method === "POST") {
        sent.push({ path, body: JSON.parse(String(init.body)) });
        return new Response(JSON.stringify({ id: "run_1" }), { status: 202 });
      }
      return previous(path, init);
    });
    render(<Engines />);
    const where = (await screen.findByText(/^in/, { selector: "label" })).querySelector("select")!;
    fireEvent.change(where, { target: { value: "slot_s" } });
    expect(screen.getByText("runs Coder @ single")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(sent).toEqual([{ path: "/api/engines", body: { intent: "int_1", slot: "slot_s" } }]));
  });

  it("adds a model from a pasted configuration, and takes it out again if the model is refused", async () => {
    const { Intents } = await import("./Intents");
    serve("/api/intents", []);
    serve("/api/fits/needed", []);
    serve("/api/fit/queue", []);
    serve("/api/settings", { default_intent: "" });
    const calls: string[] = [];
    let refuse = true;
    const previous = globalThis.fetch;
    vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
      if (init?.method && init.method !== "GET") {
        calls.push(`${init.method} ${path}`);
        if (path === "/api/configs/import-yaml") return new Response(JSON.stringify({ id: "cfg_1", name: "Hand" }), { status: 201 });
        if (path === "/api/intents" && refuse) return new Response(JSON.stringify({ detail: "the handle 'hand' is taken" }), { status: 409 });
        return new Response(JSON.stringify({ id: "int_9" }), { status: 201 });
      }
      return previous(path, init);
    });
    render(<Intents />);
    fireEvent.click(await screen.findByText(/add a model from a configuration file/));
    fireEvent.change(screen.getByPlaceholderText("e.g. Coder (hand-made)"), { target: { value: "Hand" } });
    fireEvent.change(screen.getByPlaceholderText("e.g. coder-hand"), { target: { value: "hand" } });
    fireEvent.change(document.querySelector(".addconfig textarea")!, { target: { value: "model: org/m\n" } });
    fireEvent.click(screen.getByText("Add model"));
    expect(await screen.findByText(/is taken/)).toBeTruthy();
    expect(calls).toEqual(["POST /api/configs/import-yaml", "POST /api/intents", "DELETE /api/configs/cfg_1"]);
    refuse = false;
    fireEvent.click(screen.getByText("Add model"));
    expect(await screen.findByText(/Added hand/)).toBeTruthy();
  });
});
