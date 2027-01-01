# The manager is the commodity; the sizing is the product

untwisted serves models on one box and makes it easy to point a client at. That
much exists five times over. What does not exist anywhere is the thing that
decides *what the engine's command line should be* -- and on the hardware this is
aimed at, that decision is the whole difference between a model that runs and one
that does not.

This note records the initial design and the reasoning behind the calls, so the
ones made for a reason survive contact with the first refactor.

## The design, by subject

- [Overview: the manager is the commodity; the sizing is the product](design/overview.md)
  - The bugs worth fixing here are the ones that scale inversely with VRAM
  - Scope, and the boundary below it
  - What the neighbours do, and the seam between them
- [Engines: one at a time, swapped, in slots](design/engines.md)
  - v1 serves one engine
  - Engines swap, because an idle model costs memory
- [Platform: the container, the shippable, what is fresh](design/platform.md)
  - One container, engines as child processes, one endpoint
  - The container is not the boundary, and in development it is not there at all
  - Platform
  - The shippable is the product's real entry point
  - What is fresh, and what might not be
- [The router: modes, templates, and what a client may reach](design/router.md)
  - The router applies modes, and is the only gate on templates
- [The API, and the CLI over it](design/api.md)
  - The API is the only surface
- [The catalogue: what is known about a base model](design/catalogue.md)
  - A model reference is an identifier, not a path
  - Three layers: catalogue, intent, configuration
  - LoRAs come from an index of the hub, not from curation
  - A mode's parts may be written inside it
- [System knowledge: what is true of the stack](design/knowledge.md)
  - System knowledge: what is true of the stack
  - Most of tier 0 already exists
  - The transient characterizer
- [Characterization: what the stack costs, measured offline](design/characterization.md)
  - Why not the profiler
  - The suite: sweeps, what is recorded, what is fitted
  - Where results go, and as a gate for new software
- [Identity: ids, names and handles](design/identity.md)
  - Identity: ids for the machine, names for people, handles for clients
- [Configurations](design/configurations.md)
  - Configurations are named and stored, however they were arrived at
- [Fitting](design/fitting.md)
  - Fit is four tiers, because the cheap ones are structurally blind
  - Fitting, decomposed
- [Intents: bounds and priorities](design/intents.md)
  - Bounds and priorities: intents that cannot ask the impossible
- [Choosing a quant by quality](design/quality.md)
  - Choosing a quant by quality
- [The guider](design/guider.md)
  - The guider as panes
- [Inputs beyond text and images: audio, video, documents](design/inputs.md)
  - One budget, set by the largest item of any modality
  - Audio; video, and the media store
  - Documents: the converter, in a container of its own
  - Prefix-stable request transformation
- [Hosted tools: web search and fetch from the appliance](design/tools.md)
  - Why the appliance, and not the harness
  - The loop in the router
  - The search backend, and network safety
- [The MCP proxy: tools configured once, for every harness](design/mcp.md)
  - The protocol made this easier in July
  - Tools pinned, toolsets, and the tool count as a budget
  - Credentials, both ways
