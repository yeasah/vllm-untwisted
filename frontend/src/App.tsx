// The shell: a view per hash route, and the stream's state, since every view depends on it.
import { useEffect, useState } from "react";
import { useConnected } from "./api/events";
import { Activity } from "./components/Activity";
import { Engines } from "./views/Engines";
import { EngineView } from "./views/EngineView";
import { FitView } from "./views/FitView";
import { EditIntent, Guide } from "./views/Guide";
import { Intents } from "./views/Intents";
import { Slots } from "./views/Slots";
import { Storage } from "./views/Storage";

const VIEWS = {
  engines: { title: "Engines", view: Engines },
  intents: { title: "Intents", view: Intents },
  slots: { title: "Slots", view: Slots },
  storage: { title: "Storage", view: Storage },
  // How an intent is made: reached from the Intents page, not the navigation.
  new: { title: "New intent", view: Guide, hidden: true, under: "intents" },
  // Always about one intent: reached from it, or from making it -- not from the navigation.
  fit: { title: "Fit", view: FitView, hidden: true, under: "intents" },
  // An intent opened to change it: the guide's own draft is left as it was.
  edit: { title: "Edit", view: EditIntent, hidden: true, under: "intents" },
  engine: { title: "Engine", view: EngineView, hidden: true, under: "engines" },
} as const;
type ViewName = keyof typeof VIEWS;

function current(): ViewName {
  const name = window.location.hash.replace(/^#\/?/, "").split("/")[0];
  if (name === "guide") return "new";     // where it was, bookmarked
  return name in VIEWS ? (name as ViewName) : "engines";
}

export function App() {
  const [view, setView] = useState<ViewName>(current);
  const connected = useConnected();
  useEffect(() => {
    const onHash = () => setView(current());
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
