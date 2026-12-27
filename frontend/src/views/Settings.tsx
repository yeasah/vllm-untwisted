// The box's own settings (`GET/PATCH /api/settings`), its API keys and its accounts
// (`api/access.py`). A key is shown once, when made or reset -- the page says so while it
// shows one, and forgets it when told to.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type ApiKey, type Intent, type Settings as Box, type User } from "../api/client";
import { Act } from "../components/Act";

const when = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : "never");

type HfTokenState = { set: boolean; from: "settings" | "environment" | null; hint: string | null;
                     user?: string; check?: string };

/** The Hugging Face token downloads use: given here, kept in the store, never shown back --
 * its last four characters, to tell one from another. An env file is a poor place for it. */
function HfToken() {
  const [state, setState] = useState<HfTokenState | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.hfToken().then(setState).catch((e) => setError(e.message)); }, []);
  const put = (token: string | null) => api.putHfToken(token)
    .then((s) => { setState(s); setText(""); }).catch((e) => setError(e.message));
  return (
    <section className="card">
      <h2>Hugging Face</h2>
      <p className="quiet">
        The token downloads use, for gated models and higher rate limits.{" "}
        {state?.set
          ? `One is set (${state.hint}), ${state.from === "settings" ? "here" : "from the manager's environment"}.`
          : "None is set."}
        {state?.user && ` It is ${state.user}'s.`}
        {state?.check && <span className="warn"> It could not be checked: {state.check}</span>}
      </p>
      <div className="row">
        <input type="password" value={text} onChange={(e) => setText(e.target.value)} placeholder="hf_…"
               autoComplete="off" aria-label="Hugging Face token" />
        <Act disabled={!text.trim()} run={() => put(text)}>{state?.from === "settings" ? "Replace" : "Set"}</Act>
        {state?.from === "settings" && <Act run={() => put(null)}>Remove</Act>}
      </div>
      {error && <p className="error">{error}</p>}
    </section>
  );
}

export function Settings() {
  const [settings, setSettings] = useState<Box | null>(null);
  const [error, setError] = useState<string | null>(null);
  // A change that failed is said above the page, which stays: only failing to read the
  // settings at all leaves nothing to show.
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => { api.settings().then(setSettings).catch((e) => setError(e.message)); }, []);
  const set = (body: Partial<Box>) => {
    setFailed(null);
    return api.setSettings(body).then(setSettings).catch((e) => setFailed(e.message));
  };

  if (error) return <p className="error">{error}</p>;
  if (!settings) return <p className="quiet">Loading…</p>;
  return (
    <div className="settings cards">
      {failed && <p className="error">{failed} <button className="add" onClick={() => setFailed(null)}>×</button></p>}
      <section className="card">
        <h2>When engines run</h2>
        <label className="check">
          <input type="checkbox" checked={settings.on_demand} onChange={(e) => set({ on_demand: e.target.checked })} />
          start a model's engine when a request names it
        </label>
        <div className="row">
          <Minutes label="Switch after idle (minutes)" value={settings.switch_idle_minutes}
                   hint="how long an engine must have been idle before a request for another model may stop it"
                   onSet={(v) => set({ switch_idle_minutes: v })} />
          <Minutes label="Stop when idle (minutes)" value={settings.idle_release_minutes}
                   hint="stop an engine nobody has used for this long; 0 for never. A model may set its own"
                   onSet={(v) => set({ idle_release_minutes: v })} />
        </div>
        <label>A model starts in
          <select value={settings.placement} onChange={(e) => set({ placement: e.target.value as Box["placement"] })}>
            <option value="best">the slot where its fit is most capable</option>
            <option value="smallest">the smallest slot that holds it</option>
          </select>
          <span className="hint">
            of the free slots it has fits for. Most capable serves the strongest version a fit found -- a big model
            fitted into a small slot is the fallback; smallest leaves the most room for other models to run at once.
          </span>
        </label>
        <p className="quiet">Sleeping an idle engine, rather than stopping it, is not built yet.</p>
      </section>

      <DefaultModel value={settings.default_intent} onSet={(v) => set({ default_intent: v })} />

      <section className="card">
        <h2>The router</h2>
        <label className="check">
          <input type="checkbox" checked={settings.router_requires_key}
                 onChange={(e) => set({ router_requires_key: e.target.checked })} />
          clients need an API key
        </label>
        <Text label="Models said to be owned by" value={settings.models_owned_by ?? "untwisted"} placeholder="untwisted"
              onSet={(v) => set({ models_owned_by: v || "untwisted" })} />
        <p className="quiet">
          What <span className="mono">/v1/models</span> reports. Some clients only read the list from a server whose
          models a known engine owns -- opencode takes <span className="mono">vllm</span> or <span className="mono">lmstudio</span>,
          nothing else -- so set it to one of those for them to find every model without being told.
        </p>
        <div className="row">
          <Minutes label="Longest reply (% of context)" value={Math.round(settings.output_share * 100)}
                   hint="what harnesses that read /model/info are told a reply may take, up to the cap. A model may set its own"
                   onSet={(v) => set({ output_share: v / 100 })} />
          <Minutes label="Longest reply (tokens)" value={settings.output_cap}
                   hint="the most a reply is said to take, however long the context"
                   onSet={(v) => set({ output_cap: Math.round(v) })} />
        </div>
        {!settings.router_requires_key && (
          <p className="warn">
            Anyone who can reach the router can use every model. Only for a box nobody else can reach --
            and loopback is reachable from more than it looks under WSL and in containers.
          </p>
        )}
      </section>

      <Keys />
      <Accounts />

      <HfToken />

      <section className="card">
        <h2>Quality evals</h2>
        <div className="row">
          <Text label="From the hub repo" value={settings.evals_repo} placeholder="none"
                onSet={(v) => set({ evals_repo: v })} />
          <Text label="Or a local directory" value={settings.evals_dir} placeholder="unset: the repo"
                onSet={(v) => set({ evals_dir: v })} />
        </div>
      </section>

      <section className="card">
        <h2>LoRA index</h2>
        <p className="quiet">
          Every adapter published for each catalogue model, as a scanner of the hub found them: what
          the Modes pane browses beyond the catalogue's own.
        </p>
        <div className="row">
          <Text label="From the hub bucket" value={settings.loras_bucket} placeholder="none"
                onSet={(v) => set({ loras_bucket: v })} />
          <Text label="Or a local directory" value={settings.loras_dir} placeholder="unset: the bucket"
                onSet={(v) => set({ loras_dir: v })} />
        </div>
      </section>
    </div>
  );
}

/** The model kept hot: started whenever a slot that holds it is free, on standby until
 * asked for -- anything that wants its slot takes it at once -- and back on standby when
 * idle rather than stopped. Why it is not running, when it is not. */
function DefaultModel({ value, onSet }: { value: string; onSet: (v: string) => void }) {
  const [intents, setIntents] = useState<Intent[]>([]);
  const [why, setWhy] = useState<string | null>(null);
  useEffect(() => { api.intents().then(setIntents).catch(() => {}); }, []);
  useEffect(() => {
    const look = () => api.defaultStatus().then((s) => setWhy(s.why)).catch(() => {});
    look();
    const every = setInterval(look, 5000);
    return () => clearInterval(every);
  }, [value]);
  return (
    <section className="card">
      <h2>Default model</h2>
      <p className="quiet">
        Kept running whenever a slot that holds it is free, so it answers at once. Until it is asked for it is on
        standby: a request for another model, a fit, or a start by hand takes its slot straight away. Idle again,
        it goes back on standby rather than stopping.
      </p>
      <label>Model
        <select value={value} onChange={(e) => onSet(e.target.value)}>
          <option value="">none</option>
          {intents.map((i) => <option key={i.id} value={i.id}>{i.handle}{i.name !== i.handle ? ` (${i.name})` : ""}</option>)}
        </select>
      </label>
      {value && why && <p className="warn">Not running: {why}.</p>}
    </section>
  );
}

/** A number, set a moment after it stops changing -- and when left. Not only when left:
 * Firefox's spinner arrows change the value without ever focusing the field, so it is
 * never left either (found by the user, 2026-12-05). */
const SETTLE_MS = 600;

function Minutes({ label, value, hint, onSet }: { label: string; value: number; hint: string; onSet: (v: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const valid = (t: string) => t.trim() !== "" && Number.isFinite(Number(t)) && Number(t) >= 0;
  const commit = (t: string) => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    if (valid(t) && Number(t) !== value) onSet(Number(t));
  };
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  return (
    <label>{label}
      <input type="number" min={0} value={text}
             onChange={(e) => {
               const t = e.target.value;
               setText(t);
               if (timer.current) clearTimeout(timer.current);
               timer.current = setTimeout(() => commit(t), SETTLE_MS);
             }}
             onBlur={() => { commit(text); if (!valid(text)) setText(String(value)); }} />
      <span className="hint">{hint}</span>
    </label>
  );
}

function Text({ label, value, placeholder, onSet }: { label: string; value: string; placeholder: string; onSet: (v: string) => void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <label>{label}
      <input value={text} placeholder={placeholder} onChange={(e) => setText(e.target.value)}
             onBlur={() => text !== value && onSet(text.trim())} />
    </label>
  );
}

function Keys() {
  const [keys, setKeys] = useState<ApiKey[] | null>(null);
  const [intents, setIntents] = useState<Intent[]>([]);
  const [shown, setShown] = useState<{ name: string; secret: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => { api.keys().then(setKeys).catch((e) => setError(e.message)); }, []);
  useEffect(() => { load(); api.intents().then(setIntents).catch(() => {}); }, [load]);
  const made = (k: ApiKey & { secret: string }) => { setShown({ name: k.name, secret: k.secret }); load(); };

  return (
    <section className="card">
      <h2>API keys</h2>
      <p className="quiet">
        For clients of the router -- sent as a bearer token, or as <span className="mono">x-api-key</span> -- and, made
        for the CLI, for <span className="mono">untwisted --url … --key …</span> as you. A key is shown once.
      </p>
      {shown && (
        <div className="secret note">
          <p><b>{shown.name}</b>: copy it now -- it will not be shown again.</p>
          <p className="mono">{shown.secret}</p>
          <button onClick={() => navigator.clipboard?.writeText(shown.secret)}>copy</button>
          <button className="add" onClick={() => setShown(null)}>done</button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {keys && keys.length > 0 && (
        <table className="keys">
          <thead><tr><th>name</th><th>key</th><th>for</th><th>made</th><th>last used</th><th /></tr></thead>
          <tbody>{keys.map((k) => <KeyRow key={k.id} k={k} onChange={load} onSecret={made} onError={setError} />)}</tbody>
        </table>
      )}
      {keys && keys.length === 0 && <p className="quiet">None yet.</p>}
      <NewKey intents={intents} onMade={made} onError={setError} />
    </section>
  );
}

function KeyRow({ k, onChange, onSecret, onError }: {
  k: ApiKey; onChange: () => void; onSecret: (k: ApiKey & { secret: string }) => void; onError: (e: string) => void;
}) {
  const [asking, setAsking] = useState<"reset" | "remove" | null>(null);
  const fail = (e: Error) => onError(e.message);
  const what = k.scope === "manage" ? `the CLI, as ${k.user ?? "?"}`
    : (k.models === null ? "every model" : k.models.map((m) => m.handle ?? "(gone)").join(", ") || "no model")
      + (k.extras.length ? ` + ${k.extras.join(", ")}` : "");
  return (
    <tr className={k.enabled ? "" : "off"}>
      <td>{k.name}</td>
      <td className="mono">{k.shown}</td>
      <td>{what}</td>
      <td>{when(k.created_at)}</td>
      <td>{when(k.last_used_at)}</td>
      <td>
        {asking ? (
          <span className="confirm">
            {asking === "reset" ? "a new key; the old stops working now?" : "remove it; clients using it stop working?"}
            <Act run={() => (asking === "reset" ? api.resetKey(k.id).then(onSecret) : api.deleteKey(k.id).then(onChange))
              .catch(fail).finally(() => setAsking(null))}>{asking}</Act>
            <button onClick={() => setAsking(null)}>cancel</button>
          </span>
        ) : (
          <>
            <button className="add" onClick={() => api.editKey(k.id, { enabled: !k.enabled }).then(onChange).catch(fail)}>
              {k.enabled ? "disable" : "enable"}</button>
            <button className="add" onClick={() => setAsking("reset")}>reset</button>
            <button className="add" onClick={() => setAsking("remove")}>remove</button>
          </>
        )}
      </td>
    </tr>
  );
}

function NewKey({ intents, onMade, onError }: {
  intents: Intent[]; onMade: (k: ApiKey & { secret: string }) => void; onError: (e: string) => void;
}) {
  const [name, setName] = useState("");
  const [forCli, setForCli] = useState(false);
  const [some, setSome] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [metrics, setMetrics] = useState(false);
  const make = () => api.addKey({ name: name.trim(), scope: forCli ? "manage" : "serve",
                                  models: forCli || !some ? null : models,
                                  extras: forCli || !metrics ? [] : ["metrics"] })
    .then((k) => { onMade(k); setName(""); setSome(false); setModels([]); setMetrics(false); })
    .catch((e) => onError(e.message));
  return (
    <div className="newkey">
      <h3>Make a key</h3>
      <div className="row">
        <label>Name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. laptop, ci, opencode" /></label>
        <label className="check"><input type="radio" checked={!forCli} onChange={() => setForCli(false)} /> for clients of the router</label>
        <label className="check"><input type="radio" checked={forCli} onChange={() => setForCli(true)} /> for the CLI, as me</label>
      </div>
      {!forCli && (
        <div className="row">
          <label className="check"><input type="checkbox" checked={some} onChange={(e) => setSome(e.target.checked)} /> only some models:</label>
          {some && intents.map((i) => (
            <label key={i.id} className="check">
              <input type="checkbox" checked={models.includes(i.id)}
                     onChange={(e) => setModels(e.target.checked ? [...models, i.id] : models.filter((m) => m !== i.id))} />
              <span className="mono">{i.handle}</span>
            </label>
          ))}
          <label className="check" title="the router's Prometheus metrics, once they are served">
            <input type="checkbox" checked={metrics} onChange={(e) => setMetrics(e.target.checked)} /> metrics
          </label>
        </div>
      )}
      <Act className="primary" disabled={!name.trim() || (some && !forCli && models.length === 0)} run={make}>Make key</Act>
    </div>
  );
}

function Accounts() {
  const [users, setUsers] = useState<User[] | null>(null);
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [changing, setChanging] = useState<string | null>(null);
  const [newPassword, setNewPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const load = useCallback(() => { api.users().then(setUsers).catch((e) => setError(e.message)); }, []);
  useEffect(load, [load]);
  const fail = (e: Error) => setError(e.message);
  return (
    <section className="card">
      <h2>Accounts</h2>
      <p className="quiet">Who may log in here. A new password ends every login of the account.</p>
      {error && <p className="error">{error} <button className="add" onClick={() => setError(null)}>×</button></p>}
      {note && <p className="note">{note}</p>}
      <table className="users">
        <tbody>
          {users?.map((u) => (
            <tr key={u.id}>
              <td><b>{u.name}</b></td>
              <td className="quiet">last login {when(u.last_login_at)}</td>
              <td>
                {changing === u.id ? (
                  <span className="confirm">
                    <input type="password" autoComplete="new-password" placeholder="new password" value={newPassword}
                           onChange={(e) => setNewPassword(e.target.value)} />
                    <Act run={() => api.setPassword(u.id, newPassword).then(() => {
                      setChanging(null); setNewPassword(""); setNote(`${u.name}'s password changed`);
                    }).catch(fail)}>set</Act>
                    <button onClick={() => { setChanging(null); setNewPassword(""); }}>cancel</button>
                  </span>
                ) : (
                  <>
                    <button className="add" onClick={() => setChanging(u.id)}>new password</button>
                    <button className="add" onClick={() => api.deleteUser(u.id).then(load).catch(fail)}>remove</button>
                  </>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row">
        <label>Name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
        <label>Password<input type="password" autoComplete="new-password" value={password}
                              onChange={(e) => setPassword(e.target.value)} /></label>
        <Act disabled={!name.trim() || !password} run={() => api.addUser(name.trim(), password)
          .then(() => { setName(""); setPassword(""); load(); }).catch(fail)}>Add account</Act>
      </div>
    </section>
  );
}
