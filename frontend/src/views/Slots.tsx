// The cards and the slots made of them (docs/design/engines.md, "Slots, revisited"). Each card says
// what it is and what its memory has done since the watch was reset -- least and most free,
// and the most used that our engines' budgets do not account for -- and how much of it is
// counted as the appliance's to share out, chosen against that. A slot is a share of that
// space on one or more like cards, and runs as many engines as the cards hold.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Device, type SlotInfo, type Watched } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";

const gib = (v: number | null | undefined) => (v == null ? "–" : `${v.toFixed(1)} GiB`);
// 3/4 pairs with 1/4: a big slot and a little one on one card.
const SHARES = [1, 0.75, 0.5, 0.25];

export function Slots() {
  const [wsl, setWsl] = useState(false);
  const [devices, setDevices] = useState<Device[]>([]);
  const [slots, setSlots] = useState<SlotInfo[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api.devices().then((d) => { setWsl(d.wsl); setDevices(d.devices); }).catch((e) => setError(e.message));
    api.slotList().then(setSlots).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);
  useEvents("slots.changed", load);
  // The watch's samples, live: each card's memory as it moves.
  useEvents("devices.sample", ({ data }) => {
    const cards = data.cards as Record<string, Watched>;
    setDevices((ds) => ds.map((d) => (cards[d.uuid] ? { ...d, watch: cards[d.uuid] } : d)));
  });
  useEvents("engine.state", () => api.slotList().then(setSlots).catch(() => {}));

  const present = devices.filter((d) => d.present);
  const name = (uuid: string) => {
    const d = devices.find((x) => x.uuid === uuid);
    return d ? `${d.index != null ? `GPU ${d.index}` : "absent"} ${d.name ?? ""}`.trim() : uuid.slice(0, 12);
  };

  return (
    <div className="slots">
      {error && <p className="error">{error}</p>}
      <section className="card">
        <h2>What overcommitting a card does here</h2>
        {wsl ? (
          <p>
            This box runs under <b>WSL</b>. When engines together ask for more of a card than it has,
            Windows pages the excess to host RAM instead of failing: everything keeps running, but slower --
            possibly much slower, and without saying so unless something watches. The plugin logs when an
            engine is being paged, and the Dashboard shows it.
          </p>
        ) : (
          <p>
            When engines together ask for more of a card than it has, something fails: an engine refuses to
            start, or runs out of memory later. Plain, and dangerous.
          </p>
        )}
        <p className="quiet">
          On a card only the appliance uses, slots are made safe for you: each engine is sized to its share,
          less what starting it costs. On a card something else uses -- a desktop, another program -- the
          appliance cannot know what that will want; set the card's space from what it has been seen to do.
        </p>
      </section>

      {devices.map((d) => <Card key={d.uuid} device={d} onChange={load} />)}

      <section className="card">
        <h2>Slots</h2>
        <p className="quiet">
          A slot is a share of some cards' space: an engine runs in it as many times over as the cards hold
          -- a quarter of a card is four engines' worth. Every engine of a slot is the same size, so what is
          fitted to it holds for each. Over several cards, an engine takes all of them (tensor parallel) or
          any one of them -- the same card, so one fit serves each.
        </p>
        {slots.length === 0 && <p className="quiet">None yet: engines run on the whole box.</p>}
        {slots.map((s) => <SlotRow key={s.id} slot={s} name={name} onChange={load} />)}
        <NewSlot devices={present} onMade={load} />
      </section>
    </div>
  );
}

/** A card on one scale, from the left: what has always been free of anything but the
 * appliance's engines; then, toward the right, what something else holds at its worst
 * (caution: only at peaks), most of the time (danger: up to the 95th percentile), and always
 * (unusable) -- worse the further right, as the colours say. A band too narrow to mean
 * anything (`NARROW`) goes to the worse one beside it. The space counted as the appliance's
 * is a line on the same scale; what something else holds right now, a strip beneath. */
const NARROW = 0.25;

function Bands({ watch: w, total, space, onSpace }: {
  watch: Watched;
  total: number;
  space: number | null;
  onSpace: (gib: number | null) => void;
}) {
  const at = (v: number) => `${Math.max(0, Math.min(100, (v / total) * 100))}%`;
  let always = w.min_unexpected_gib ?? 0;
  let usually = Math.max(w.p95_unexpected_gib ?? w.max_unexpected_gib, always);
  const worst = Math.max(w.max_unexpected_gib, usually);
  // Narrow bands join the worse band beside them: peaks into "most of the time", and that
  // into "always" -- said as "always, or nearly".
  if (worst - usually < NARROW) usually = worst;
  const nearly = usually - always > 0 && usually - always < NARROW;
  if (nearly) always = usually;
  const bands = [
    { cls: "safe", from: 0, to: total - worst, label: `observed safe ${gib(total - worst)}` },
    worst > usually && { cls: "caution", from: total - worst, to: total - usually,
                         label: `caution ${gib(worst - usually)}: held only at peaks` },
    usually > always && { cls: "danger", from: total - usually, to: total - always,
                          label: `danger ${gib(usually - always)}: held most of the time` },
    always > 0 && { cls: "unusable", from: total - always, to: total,
                    label: `unusable ${gib(always)}: held always${nearly ? ", or nearly" : ""}` },
  ].filter((b): b is { cls: string; from: number; to: number; label: string } => !!b);
  const now = w.unexpected_gib;
  return (
    <>
      <SpacePointer total={total} space={space} onSpace={onSpace} />
      <div className="vram">
        {bands.map((b) => (
          <div key={b.cls} className={`seg ${b.cls}`} title={b.label}
               style={{ left: at(b.from), width: at(b.to - b.from) }} />
        ))}
        <div className="space" title={`the appliance's space: ${gib(space ?? total)}`}
             style={{ left: at(space ?? total) }} />
      </div>
      <div className="nowstrip" title={`held right now by something else: ${gib(now)}`}>
        <div style={{ left: at(total - now), width: at(now) }} />
      </div>
      <p className="legend">
        {bands.map((b) => <span key={b.cls} className="key"><i className={`seg ${b.cls}`} />{b.label}</span>)}
        <span className="key"><i className="seg nowkey" />held now {gib(now)}</span>
      </p>
    </>
  );
}

/** The appliance's space on the card's scale: a pointer above the bar, dragged to a new
 * place -- or nudged with the arrow keys -- in 0.1 GiB steps. Let go, and it is set; dragged
 * to the end, it is all of the card again. */
function SpacePointer({ total, space, onSpace }: {
  total: number;
  space: number | null;
  onSpace: (gib: number | null) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState<number | null>(null);
  const shown = dragging ?? space ?? total;
  const at = (v: number) => `${Math.max(0, Math.min(100, (v / total) * 100))}%`;
  const snap = (v: number) => Math.min(Math.max(Math.round(v * 10) / 10, 0.1), Math.floor(total * 10) / 10);
  const commit = (v: number) => onSpace(v >= Math.floor(total * 10) / 10 ? null : v);
  const from = (e: React.PointerEvent) => {
    const box = track.current?.getBoundingClientRect();
    return box && box.width ? snap(((e.clientX - box.left) / box.width) * total) : shown;
  };
  return (
    <div className="pointertrack" ref={track}>
      <div className={`pointer ${dragging != null ? "on" : ""}`} style={{ left: at(shown) }}
           role="slider" tabIndex={0} aria-label="the appliance's space on this card"
           aria-valuemin={0.1} aria-valuemax={total} aria-valuenow={shown}
           aria-valuetext={`${shown.toFixed(1)} GiB`}
           onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setDragging(from(e)); }}
           onPointerMove={(e) => { if (dragging != null) setDragging(from(e)); }}
           onPointerUp={() => { if (dragging != null) commit(dragging); setDragging(null); }}
           onPointerCancel={() => setDragging(null)}
           onKeyDown={(e) => {
             const by = e.key === "ArrowRight" || e.key === "ArrowUp" ? 0.1
               : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -0.1 : 0;
             if (by) { e.preventDefault(); commit(snap(shown + by)); }
           }}>
        <span className="pointerlabel">{shown.toFixed(1)} GiB</span>
      </div>
    </div>
  );
}

/** One card: what it is, what its memory has done, and the space counted as ours. */
function Card({ device: d, onChange }: { device: Device; onChange: () => void }) {
  const total = d.total_gib ?? d.watch?.total_gib ?? 0;
  const [space, setSpace] = useState<string>("");
  useEffect(() => setSpace(d.capacity_gib == null ? "" : String(d.capacity_gib)), [d.capacity_gib]);
  const w = d.watch;
  const set = (v: number | null) => api.setCapacity(d.uuid, v).then(onChange);
  return (
    <section className="card device">
      <h2>
        {d.present ? `GPU ${d.index}` : "Not present"} · {d.name ?? "a GPU"}
        <span className="quiet"> {gib(total)} · {d.uuid}</span>
      </h2>
      {w && total > 0 && (
        <>
          <Bands watch={w} total={total} space={d.capacity_gib} onSpace={set} />
          <p className="quiet">
            Now {gib(w.used_gib)} used, {gib(w.free_gib)} free. Since {new Date(w.since * 1000).toLocaleString()}:
            free between {gib(w.min_free_gib)} and {gib(w.max_free_gib)}; at most {gib(w.max_unexpected_gib)} used
            beyond what the appliance's engines are budgeted -- the driver's own, other programs, or an engine
            over its budget.
            {(w.max_settling_over_gib ?? 0) >= 0.1 && ` Its own engines, while starting or stopping, went up to
              ${gib(w.max_settling_over_gib)} over their budgets -- loading weights, profiling -- kept out of the bands
              above, which are what else uses the card.`}
            <button className="add" onClick={() => api.resetWatch(d.uuid).then(onChange)}>reset</button>
          </p>
        </>
      )}
      <div className="row">
        <label>Space for the appliance (GiB)
          <input value={space} placeholder={`all ${total.toFixed(1)}`} onChange={(e) => setSpace(e.target.value)}
                 onBlur={() => { const v = space.trim() === "" ? null : Number(space);
                                 if (v === null || (Number.isFinite(v) && v > 0 && v <= total)) set(v); }} />
          <span className="hint">
            what its slots are shares of. All of it on a card nothing else uses; on a shared one, what can
            be counted on -- the least it has had free is the cautious choice.
          </span>
        </label>
        {w && w.max_unexpected_gib > 0 && (
          <button onClick={() => set(Math.floor((total - w.max_unexpected_gib) * 10) / 10)}
                  title="the card, less the most anything but the appliance's engines has held since the reset">
            use observed safe ({gib(total - w.max_unexpected_gib)})</button>
        )}
        {d.capacity_gib != null && <button onClick={() => set(null)}>all of it</button>}
      </div>
      {/* Not said by anyone: an assumption, or the whole card -- either worth a look. */}
      {d.capacity_assumed ? (
        <p className="warn">
          Assumed, not set: {gib(d.capacity_gib ?? 0)} -- the card less the {gib(d.capacity_assumed.held_gib)} others
          held on it when first seen, and {gib(d.capacity_assumed.margin_gib)} kept back. Kept as it is until set, so
          fits to it stay good.{" "}
          <button className="add" onClick={() => set(d.capacity_gib)}>keep it</button>
        </p>
      ) : d.capacity_gib == null && d.present ? (
        <p className="warn">
          Not set: all {gib(total)} of it is counted as the appliance's, with nothing kept back for the driver, a
          desktop or other programs. Set it unless nothing else uses the card.
        </p>
      ) : null}
    </section>
  );
}

function SlotRow({ slot: s, name, onChange }: { slot: SlotInfo; name: (u: string) => string; onChange: () => void }) {
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [title, setTitle] = useState(s.name);
  const [share, setShare] = useState(String(Math.round((s.share ?? 1) * 1000) / 10));
  const [anyOf, setAnyOf] = useState(s.any_of);
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    setError(null);
    try {
      await api.editSlot(s.id, { name: title !== s.name ? title : undefined,
                                 share: Number(share) / 100 !== s.share ? Number(share) / 100 : undefined,
                                 any_of: anyOf !== s.any_of ? anyOf : undefined });
      setEditing(false);
      onChange();
    } catch (e) { setError((e as Error).message); }
  };
  return (
    <div className={`slotrow ${s.unusable ? "no" : ""}`}>
      {editing ? (
        <div className="row">
          <label>Name<input value={title} onChange={(e) => setTitle(e.target.value)} /></label>
          <label>Share of each card (%)<input value={share} onChange={(e) => setShare(e.target.value)} /></label>
          {s.devices.length > 1 && (
            <label className="check" title="an engine on any one of its cards, rather than across all of them">
              <input type="checkbox" checked={anyOf} onChange={(e) => setAnyOf(e.target.checked)} /> any one card
            </label>
          )}
          <Act run={save}>save</Act>
          <button className="add" onClick={() => setEditing(false)}>cancel</button>
        </div>
      ) : (
        <p>
          <b>{s.name}</b> · {s.share != null ? `${Math.round(s.share * 1000) / 10}% of ` : ""}
          {s.any_of && s.devices.length > 1 ? "any one of " : ""}
          {(s.devices.length ? s.devices.map(name) : s.gpus.map((g) => `GPU ${g}`)).join(s.any_of ? " / " : " + ")}
          {!s.unusable && ` · ${gib(s.vram_gib)} ${s.any_of && s.gpus.length > 1 ? "an engine" : "on each"}`}
          {s.engines > 0 && ` · ${s.engines} engine${s.engines > 1 ? "s" : ""} running`}
          {s.unusable && <span className="warn"> · unusable: {s.unusable}</span>}
          {" "}<button className="add" onClick={() => setEditing(true)}>edit</button>
          <button className="add" disabled={s.engines > 0 || deleting} title={s.engines ? "stop its engines first" : "remove it"}
                  onClick={() => { setDeleting(true); api.deleteSlot(s.id).then(onChange)
                    .catch((e) => setError(e.message)).finally(() => setDeleting(false)); }}>
            {deleting && <span className="spinner" aria-hidden />}delete</button>
        </p>
      )}
      {s.description && <p className="quiet">{s.description}</p>}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

function NewSlot({ devices, onMade }: { devices: Device[]; onMade: () => void }) {
  const [chosen, setChosen] = useState<string[]>([]);
  const [share, setShare] = useState(1);
  const [anyOf, setAnyOf] = useState(false);
  const [title, setTitle] = useState("");
  const [error, setError] = useState<string | null>(null);
  const cards = devices.filter((d) => chosen.includes(d.uuid));
  const space = cards.length ? Math.min(...cards.map((d) => d.capacity_gib ?? d.total_gib ?? 0)) : 0;
  const sizes = cards.map((d) => d.total_gib ?? 0);
  const unlike = sizes.length > 1 && Math.max(...sizes) > Math.min(...sizes) * 1.03;
  // Any one of them runs what was fitted on another: the same card, not just the same size.
  const several = cards.length > 1;
  const mixed = several && anyOf && new Set(cards.map((d) => d.name)).size > 1;
  const make = async () => {
    setError(null);
    try {
      await api.addSlot({ name: title.trim(), devices: chosen, share, any_of: several && anyOf });
      setChosen([]); setTitle(""); setShare(1); setAnyOf(false);
      onMade();
    } catch (e) { setError((e as Error).message); }
  };
  return (
    <div className="newslot">
      <h3>Add a slot</h3>
      <div className="row">
        <span className="quiet">Cards:</span>
        {devices.map((d) => (
          <label key={d.uuid} className="check">
            <input type="checkbox" checked={chosen.includes(d.uuid)}
                   onChange={(e) => setChosen(e.target.checked ? [...chosen, d.uuid] : chosen.filter((x) => x !== d.uuid))} />
            GPU {d.index} {d.name} ({gib(d.capacity_gib ?? d.total_gib)})
          </label>
        ))}
      </div>
      {unlike && <p className="warn">A slot's cards must be alike in size.</p>}
      {several && (
        <div className="row">
          <span className="quiet">An engine takes:</span>
          <label className="check">
            <input type="radio" name="spread" checked={!anyOf} onChange={() => setAnyOf(false)} />
            all of them, as one (tensor parallel)
          </label>
          <label className="check">
            <input type="radio" name="spread" checked={anyOf} onChange={() => setAnyOf(true)} />
            any one of them -- fitted once, run on whichever has room
          </label>
        </div>
      )}
      {mixed && <p className="warn">Any one of them must be the same card: what is fitted on one runs on another.</p>}
      <div className="row">
        <span className="quiet">Share of each:</span>
        {SHARES.map((v) => (
          <label key={v} className="check">
            <input type="radio" name="share" checked={Math.abs(share - v) < 1e-6} onChange={() => setShare(v)} />
            {v === 1 ? "all" : v === 0.75 ? "3/4" : `1/${Math.round(1 / v)}`}
          </label>
        ))}
        <label>or %
          <input value={Math.round(share * 1000) / 10} onChange={(e) => {
            const v = Number(e.target.value) / 100;
            if (Number.isFinite(v) && v > 0 && v <= 1) setShare(v);
          }} />
        </label>
        <label>Name<input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. half-gpu0" /></label>
        <Act disabled={!chosen.length || !title.trim() || unlike || mixed} run={make}>Add slot</Act>
      </div>
      {cards.length > 0 && (
        <p className="quiet">
          {(() => {
            const each = Math.floor(1 / share + 1e-6);
            const engines = several && anyOf ? each * cards.length : each;
            return <>
              {gib(share * space)} on {!several ? "the card" : anyOf ? `any one of ${cards.length} cards`
                : `each of ${cards.length} cards (tensor parallel)`}:
              room for {engines} engine{engines > 1 ? "s" : ""} of it at once,
              each a little smaller than its share for what starting it costs.
            </>;
          })()}
        </p>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}
