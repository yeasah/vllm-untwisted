// The shell: a view per hash route, and the stream's state, since every view depends on it
// -- behind a login, when the manager asks for one: nothing mounts, and no event stream
// opens, until someone has logged in.
import { useEffect, useState } from "react";
import { api, type Me } from "./api/client";
import { useConnected } from "./api/events";
import { Login } from "./views/Login";
import { Settings } from "./views/Settings";
import { Activity } from "./components/Activity";
import { Engines } from "./views/Engines";
import { EngineView } from "./views/EngineView";
import { FitView } from "./views/FitView";
import { EditIntent, Guide } from "./views/Guide";
import { Intents } from "./views/Intents";
import { Slots } from "./views/Slots";
import { Regress } from "./views/Regress";
import { Storage } from "./views/Storage";
import { held } from "./leave";

const VIEWS = {
  // In the order a box is set up -- the cards, then what runs on them -- after the page
  // that says how it is going. The interface's words, not the code's: an intent is what
  // a client sees as a model, slots are made of GPUs, and the engines page is more.
  dashboard: { title: "Dashboard", view: Engines },
  gpus: { title: "GPUs", view: Slots },
  models: { title: "Models", view: Intents },
  storage: { title: "Storage", view: Storage },
  settings: { title: "Settings", view: Settings },
  // How an intent is made: reached from the Models page, not the navigation.
  new: { title: "New model", view: Guide, hidden: true, under: "models" },
  // Always about one intent: reached from it, or from making it -- not from the navigation.
  fit: { title: "Fit", view: FitView, hidden: true, under: "models" },
  // An intent opened to change it: the guide's own draft is left as it was.
  edit: { title: "Edit", view: EditIntent, hidden: true, under: "models" },
  engine: { title: "Engine", view: EngineView, hidden: true, under: "dashboard" },
  // Refits of a chosen set, judged: reached from the Models page.
  regress: { title: "Regression suite", view: Regress, hidden: true, under: "models" },
} as const;
type ViewName = keyof typeof VIEWS;

/** Routes as they were named, before the interface's own words. */
const FORMER: Record<string, ViewName> = {
  guide: "new", engines: "dashboard", slots: "gpus", intents: "models",
};

function current(): ViewName {
  const name = window.location.hash.replace(/^#\/?/, "").split("/")[0];
  if (name in FORMER) return FORMER[name];     // where it was, bookmarked
  return name in VIEWS ? (name as ViewName) : "dashboard";
}

export function App() {
  const [me, setMe] = useState<Me | null>(null);
  useEffect(() => {
    api.me().then(setMe).catch(() => setMe({ user: null, required: true, accounts: true }));
    // A login that ended while the page was open -- any call answered 401.
    const out = () => setMe((m) => (m && m.required ? { ...m, user: null } : m));
    window.addEventListener("untwisted:logged-out", out);
    return () => window.removeEventListener("untwisted:logged-out", out);
  }, []);
  if (me === null) return null;
  if (me.required && !me.user) {
    return <Login accounts={me.accounts ?? true} onIn={(user) => setMe({ user, required: true })} />;
  }
  return <Shell me={me} />;
}

function Shell({ me }: { me: Me }) {
  const [view, setView] = useState<ViewName>(current);
  const connected = useConnected();
  useEffect(() => {
    const onHash = (e: HashChangeEvent) => {
      // Held -- something unsaved on the page being left: the address put back, and the
      // page asks what to do with it.
      if (held(window.location.hash, new URL(e.oldURL).hash)) {
        window.history.replaceState(null, "", e.oldURL);
        return;
      }
      setView(current());
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="shell">
      <header>
        <span className="brand">untwisted</span>
        <nav>
          {(Object.keys(VIEWS) as ViewName[]).filter((name) => !("hidden" in VIEWS[name])).map((name) => (
            <a key={name} href={`#/${name}`}
               className={name === view || ("under" in VIEWS[view] && VIEWS[view].under === name) ? "active" : ""}>
              {VIEWS[name].title}
            </a>
          ))}
        </nav>
        <Activity />
        {me.user && (
          <span className="who">
            {me.user.name}{" "}
            {/* A reload after: nothing of the session stays in the page's memory. */}
            <button className="add" onClick={() => api.logout().finally(() => window.location.reload())}>log out</button>
          </span>
        )}
        <span className={connected ? "live up" : "live down"}
              title={connected ? "following the manager's events" : "reconnecting"}>
          {connected ? "live" : "offline"}
        </span>
      </header>
      <main>
        {/* Every view stays mounted, hidden when not shown: a survey started making an
            intent is still that page's when someone looks at the engines and comes back. */}
        {(Object.keys(VIEWS) as ViewName[]).map((name) => {
          const View = VIEWS[name].view;
          return <div key={name} hidden={name !== view}><View /></div>;
        })}
      </main>
    </div>
  );
}
