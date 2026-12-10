# The API, and the CLI over it

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## The API is the only surface

Manager and frontend talk over one contract, and the CLI is a client of it rather than
a parallel implementation. The discipline that makes that hold is worth stating as a
rule, because it is cheap from the start and near-impossible to retrofit:

> **The manager has no internal path that bypasses its own API.** Every action the UI
> can take is an action the API exposes, taken the same way.

Without it the UI quietly grows privileged access, the CLI can never catch up, and
maintaining both surfaces becomes the tax it was supposed to avoid.

### Two transports, split by traffic shape

- **State changes and queries** -- list configurations, create one, start or stop an
  engine, fetch a fit result -- over plain HTTP. Curl-able, scriptable, testable with
  no client library, and a CLI over it is nearly free.
- **Events** -- engine state, log lines, fit-loop and depth-probe progress, telemetry
  -- over a single multiplexed SSE stream with typed events.

SSE rather than WebSockets because nothing in the management surface is actually
bidirectional: every event is server-to-client and every command is fine as a POST. SSE
rides the same HTTP stack, reconnects on its own, and is consumable with `curl`, which
matters given the CLI is a first-class client here. WebSockets is the more flexible
tool and stays the escape hatch for the case that would earn it -- an interactive
console into a running engine is the plausible one.

Two constraints that are easy to miss:

- **One stream, not one per subject.** Browsers cap concurrent connections per origin
  on HTTP/1.1, and a UI watching four things would spend the budget on plumbing.
- **The stream is also what keeps request rate low.** POST has real overhead past some
  rate of independent commands. The way that rate stays low is that clients never poll
  for state -- so polling appearing anywhere is a signal that something belongs on the
  stream instead.

### What a container-shaped CLI would need, and what that says about now

The CLI has come out looking like `docker`, which makes the missing verbs obvious:
detached start, `ps`, `logs`, `stop`. Most are thin -- `ps` and `stop` are one request
each -- and they only mean anything against a manager that outlives the client. Two of
them point at design decisions worth settling before something is built on the wrong one.

**An id has to reach the boundary or it is not really there.** `EngineRecord` carried an
`id` from the first commit specifically so multi-engine would not be foreclosed, and it
was exposed in no response and no event. A frontend written against that API would have
keyed on nothing, and adding the key later is the breaking change the id existed to
avoid. Responses and events carry it now. The URL space is still singular
(`/api/engine`), and that is fine: adding `/api/engines` alongside it later is additive.
What is *not* additive is a client that never learned engines have identity.

**Log history is not the live stream with a buffer bolted on.** Following works today;
attaching to something already running does not, because the bus has no replay and the
supervisor's ring is 400 lines and unexposed. The obvious fix has a race in it: fetch the
buffer and then subscribe and the lines in between are lost; subscribe and then fetch and
they arrive twice. Neither is visible in testing and both are wrong. The shape that works
is a **sequence number per line**, so history and follow come from one ordered source and
a client can say where it got to -- which is also what makes SSE's own reconnect
(`Last-Event-ID`) exact rather than approximate.

The ring should not become the archive, either. 400 lines does not cover one startup of a
loaded engine, and the answer to that is not a bigger ring, which just moves the outage.
**Engine output belongs on disk, one file per run**, keyed by the run id the store
already records. That makes `logs` work for a run that failed last week, which is what
the `log_tail` currently stapled to a failure record is a poor substitute for, and it
leaves the in-memory ring doing the one job it is good at.

**Detaching is the first thing the embedded server cannot do.** With no `--url` the
manager is part of the command and its shutdown stops the engine, so `--detach` is
refused there rather than silently producing an engine that dies on exit. Worth noting
precisely: running the API in-process is still one code path, but it is not the same
capability set, and anything that outlives a command belongs to a manager that does too.

### The CLI is a generic client, not a mirrored command surface

Parity is the trap: mirroring every UI feature into a command means maintaining two
surfaces forever. Instead, one verb that speaks the API generically -- the shape
`gh api` has -- plus a little sugar for what gets done constantly: run a named
configuration, import and export the store. A new feature then costs no CLI work by
default, and a shortcut is added only once a workflow proves hot.

This is consistent with the day-one import/export requirement above rather than in
tension with it: that is a data path and a hot workflow, not a mirror of the UI.

### The API's first consumer is the CLI, and that is lucky

The frontend will not exist for a while, so the contract gets exercised by the client
that is cheapest to write, and the UI arrives against an API that has already been used
in anger. It is also why the endpoint schema should not be designed up front: pick the
transports now, because those are expensive to change, and let the endpoints accrete.

### What "frontend foundation" means beyond the framework

The built bundle is served by the same uvicorn process -- one port, one process, no
separate node server in the container -- and the dev loop is HMR against a running
manager. Neither is a large decision, but both are the difference between UI work being
pleasant and being miserable, and the first one shapes the container.

*Built 2026-12-02* (`frontend/`; `api/app.py`, `ui_routes`): React + TypeScript + Vite,
built into the package (`vllm_untwisted/ui/`, ignored by git, declared a wheel artifact) and
served by the manager: files as they are, hashed assets cached for good, `index.html` for
the UI's own routes -- registered last, and never for `/api` or `/v1`, which stay JSON 404s
(the latter naming the router's port, for a client that has the wrong one). Unbuilt, `/`
says how to build it. The UI's types are generated from the manager's OpenAPI schema
(`scripts/openapi.py`, `npm run api`), so it is held to the CLI's contract -- which at once
found two places the contract said less than it did (an engine's id optional, its trial
flag missing). Views fetch once and keep up from one shared event-stream connection that
reconnects with backoff. `npm run dev` is Vite with hot reload, `/api` and the stream passed
through to a running manager; `npm test` renders views under jsdom with fetch and the
stream stubbed. First views: engines, live; intents with their bounds, and each fit's
grid, staleness and compromises. Node.js is a build-time dependency only.

**The image** (`docker/`, 2026-12-02) puts the manager, router and UI on the plugin's serve
image, the manager in its own venv beside the engine's. Run with podman, it showed a cost no
development run could: **every cache an engine fills has to be on the cache volume, and
three are not by default** -- Triton's (`~/.triton`), torch inductor's
(`/tmp/torchinductor_*`), and the CUDA driver's JIT cache (`~/.nv/ComputeCache`), which turns
kernels shipped only as PTX into this card's code at load. Without the last, FlashInfer's
autotuning and the FULL CUDA graph capture took a minute on every container start of a 1B
model, where the host -- whose driver cache had filled its 1 GiB default over months --
took a second. Moved: 143 s cold, 17 s warm. The plugin's own serve image has the same gap.
And setting those locations meant saying which of an environment's variables it intends
engines to have, since untwisted drops ambient tuning variables (`engine/runtime.py`) --
which had also been dropping the plugin image's `VLLM_WSL2_ENABLE_PIN_MEMORY`.
`UNTWISTED_ENGINE_ENV` names them: declared, not ambient.

But pinning under WSL2 is not a setting anyone chooses: without `VLLM_WSL2_ENABLE_PIN_MEMORY=1`
vLLM pins no host RAM there, and every configuration that offloads fails under untwisted
while working from the same shell by hand -- the image declared it, a manager run from a
shell did not (found by the user, 2026-12-04). So untwisted sets what the platform needs
itself (`runtime.WSL_ENV`, under WSL only), and the command kept with each start, to run it
by hand, now leads with the environment it was given -- its cards included -- rather than
leaving that to comments in the file vLLM ignores.
