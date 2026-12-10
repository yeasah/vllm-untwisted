# Platform: the container, the shippable, what is fresh

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## One container, engines as child processes, one endpoint

**Single container.** Separate per-engine containers are not merely out of scope,
they are wrong here: the value proposition is a shared, correct memory budget on
one box, and once each engine is its own container, each believes it owns the GPU
and nothing arbitrates. The ledger has to be built either way -- containers only
remove the ability to see into the processes. Sharing the HF cache is also free
in-container.

**Engines as supervised child processes, not in-process.** In-process couples an
engine segfault to the manager, and the manager is what has to notice and report
it. Put a thin `EngineRuntime` interface at that boundary with a subprocess
implementation only.

**This is forced, not merely preferred: vLLM leaks in-process across engine
starts**, badly enough that serving in-process is not available even if the
supervision argument went the other way. The rule that follows is short and will be
violated by the first person who tries to make the fit loop faster:

> **One engine start per process, always.** No process is reused across engine
> constructions -- not in the supervisor, not in the fit loop, not in the
> characterizer.

That forecloses the obvious optimization on `fit-shortlist`'s successor: keeping a
warm process and re-constructing the engine with new parameters to skip interpreter
start, imports and CUDA context creation. It is not available. Budget a full process
launch per candidate configuration and design the loop around that cost rather than
around removing it.

**Open question, and it is an appliance question:** does the leak have a
per-*request* component, or is it only per-engine-construction? An appliance is
supposed to run unattended for weeks. If a long-lived engine process drifts, the
supervisor needs uptime and RSS monitoring with a restart policy, and that is a v1
feature rather than a later one.

The prior is that it does not -- a per-request leak would hit ordinary vLLM operators
hard enough to have been found. That prior is good but weaker for us than for them:
**we do not run their code.** A fork plus several plugins with custom kernels and
cache dtypes is exactly where a leak survives that mainstream serving would have
flushed out. Which also cuts the other way -- if it is ours, it is both more
tractable and more our job.

**Fixing rather than routing around it is on the table**, since a fork is already
being carried for EXL3. What prices that work is `TODO: start-latency`: the leak's
cost is process launch minus engine construction, paid per engine start. If weight
load dominates, fixing buys little; if interpreter start, imports and CUDA context
dominate, it buys the fit loop and every model change. Measure before committing.

**One OpenAI-compatible endpoint, not a port per instance.** vLLMManager's
port-per-instance leaks manager state into every client config. A stable address
that survives engine restarts means openwebui and agent configs are not rewritten
on every model change, and gives somewhere to answer a coherent 503 when nothing
is loaded rather than connection-refused. It is also the seam multi-engine lands
on later, which is the second reason to have it on day one.

Two ways to get the router wrong, both of which look fine in a smoke test:

- **Buffering SSE.** Pass streamed chunks through unbuffered or every token
  arrives in a clump.
- **Swallowing client disconnects.** vLLM aborts generation when the client goes
  away. A proxy that does not propagate the disconnect leaves orphaned requests
  generating on a box with no spare GPU to burn.

Built 2026-12-01 (`vllm_untwisted/router.py`), and two things about doing it are not
visible from the outside:

- **Starlette's streaming response cannot be the relay.** Under ASGI 2.4 it notices a
  departed client only when it next writes, and the silences that matter -- a long
  prefill, a non-streamed request that sends no headers until generation ends -- write
  nothing. So the relay watches the client connection itself for the whole request, and
  closes the engine connection the moment the client goes. Each of the two failures above
  has a test that a relay without that watch fails.
- **One server, two sockets.** The router and the management API are separate addresses
  -- clients and administration should not share one, and API keys will apply to only one
  of them -- but they are one uvicorn server, with each connection handed to the app for
  the socket it arrived on. Two servers in one process both capture SIGINT and SIGTERM
  while serving, and only one of them hears a shutdown.

Engines are started bound to loopback, on the command line where no stored configuration
can override it, so the router is the only way to reach one.

## The container is not the boundary, and in development it is not there at all

The manager will not be containerized during development -- doing so for every edit is
burdensome enough that it would simply not happen. So in development the manager shares a
filesystem, and potentially other host resources, with everything else on the box, and in
deployment it does not.

**Anything that works because the manager can see the host filesystem is a development
accident.** The first instance was the shell importer's checkpoint resolution, which
tested `is_dir()` against a path only the caller can see; it worked perfectly and would
have failed in the image. There will be more, because nothing in a development run
exercises the constraint.

This is the same shape as the compile-cache result earlier in this note: development
conditions differ from deployment conditions, the difference changes behaviour, and
nothing announces it. The mitigation is the same too -- **make the constraint active in
development rather than relying on the container to impose it**. The manager declares the
roots it may touch (checkpoints, store, caches) and refuses anything outside them
identically in both environments, so a development run fails the way the image would
instead of succeeding by accident. The container then becomes defence in depth rather
than the only defence. See `TODO: resource-boundary`.

## Platform

Python backend (uvicorn/FastAPI) and a React frontend, held as weak preferences.
The one argument that is not a preference: a Python manager can import
`huggingface_hub` and `transformers` directly and reuse vLLM's own accounting,
where Easy-vLLM had to reimplement config parsing in JavaScript. Sizing is where
silent wrongness lives, and reimplementation is where it enters. Keep the manager
in its own venv from the engine's, in the same container.

## The shippable is the product's real entry point

This is a complicated system to bootstrap by hand -- a forked vLLM, a forked
exllamav3, several plugins, and a CUDA/torch stack that has to agree with all of
them. If a user has to assemble that, none of the rest matters. **The container is
not packaging applied at the end; it is the thing being shipped**, and the manager is
what runs inside it.

Contents: the vLLM fork, the exllamav3 fork, the plugins we choose to ship (EXL3
today, `kv-pager` and others if they land), the manager and frontend, on the CUDA and
torch versions the forks were built against. Models are **not** in the image -- the
HF cache is a volume, so the image is pullable and cacheable without them.

### The engine half is already built and published

*Rewritten 2026-12-01.* This section used to plan a wheel builder and a runtime image
from `~/podman/vast-vllm` and the fork's own Dockerfile. Neither is needed now. The
plugin publishes `yeasah/vllm-exl3-serve`
([`vllm-exl3-plugin/docker/serve`](../../vllm-exl3-plugin/docker/serve/Dockerfile)), a
two-stage build whose second stage is the serving image: the vLLM fork, exllamav3 with
its extension prebuilt for a broad `TORCH_CUDA_ARCH_LIST`, the plugin, and the torch
fix it needs, in a venv on a CUDA devel base (Ubuntu 24.04). The fork's series is
Python-only on top of a released vLLM wheel's binaries, so nothing in vLLM is compiled
at all -- which is what made the planned wheel builder unnecessary.

**untwisted's image is `FROM` that one**, adding the manager's own venv (see below) and
replacing the entrypoint with the manager. The plugin keeps its image for running
without the appliance, which is the same split as everything else between the two
repos. Two things the base does that untwisted has to keep doing correctly:

- **The entrypoint sweeps stale build locks, and it is only safe once.** torch's JIT
  extension builds lock by file existence, and a process killed mid-build leaves the
  lock behind and hangs every later build. The base entrypoint removes them on the
  basis that at container start nothing holds a lock yet -- and says outright that this
  is wrong when another live process shares the cache. Under untwisted, several engines
  in one container share it. So the sweep runs **once, at manager start, before any
  engine** -- never per engine start, where it would delete a live engine's lock in the
  middle of its build.
- **Pin the base by digest or exact tag, never `latest`.** The base image is part of
  what a measurement was taken on; a floating tag changes the engine environment under
  every stored result without anything recording it.

### Two venvs, one container

The manager keeps its own venv, separate from the engine's, in the same image. The
container makes this nearly free, and it stops FastAPI/uvicorn/frontend dependencies
from perturbing an engine environment whose resolution is already delicate and gets
re-litigated on every vLLM bump.

**Development does not split them yet** -- untwisted runs from its checkout under the
engine's own venv -- which is the same development-versus-deployment gap as the
filesystem one below, and it already produced one accident: the run fingerprint read
package versions in the manager's process, which would have seen no vLLM at all in the
image. The fingerprint now asks the engine's interpreter (resolved from the launcher)
through a stdlib-only probe, so nothing depends on the two sharing an environment, and
splitting them in development is one more venv rather than a code change.

### Podman is the native path here, not an alternative

The development box is CentOS Stream 10 with podman and `nvidia-ctk` installed and
**no docker at all**. The image is OCI and will run either place, but the commands
around it are not interchangeable: builds are `podman build`, and GPU access is CDI
(`nvidia-ctk cdi generate`, then `--device nvidia.com/gpu=all`) rather than docker's
`--gpus all`. Whatever run scripts and docs untwisted ships have to lead with the podman
form, because it is the only one we can actually test.

### The bootstrap floor, stated honestly

One host prerequisite cannot be containerized away: an NVIDIA driver and a working
container GPU path (toolkit or CDI). The image removes assembly complexity down to
that floor and no further. Say so in the README rather than letting a user discover
it after a multi-gigabyte pull.

### The image has to describe itself

The fit cache is keyed partly on vLLM and plugin versions, so the image must be able
to report exactly what it contains -- both fork commits, every shipped plugin's
version, torch and CUDA. This is also the only honest way to attach a measurement to
a build. Pin by submodule commit at build time and record it in the image.

**The published base did not record this** until 2026-12-01. It clones the plugin's
branch head and its submodules, and kept no record of which commits it got; vLLM's
version string carries the fork's hash, but exllamav3's and the plugin's were not
recoverable from the image. The plugin's build now writes
`/usr/local/share/vllm-exl3-serve/manifest.json` and prints a one-line summary at
startup, and the run fingerprint reads it. Not OCI labels: a label is fixed from build
arguments before any step runs, and the commits are only known after the clone.

## What is fresh, and what might not be

The whole project is early, and obviously so on contact; nothing here is offered at
higher confidence than that. The operating stance is **trust nothing** -- every
measurement quoted is dated, was taken against a moving vLLM, and may have been
overtaken by it.

The dates are not a disclaimer, they are the useful part. They are what lets us tell
a fact that was checked last week from one carried forward for a month, which is the
only distinction that matters while the tree underneath moves this fast. Keep dating
anything measured; re-verification happens when a decision leans hard on a number,
not on a schedule.
