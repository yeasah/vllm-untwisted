# The MCP proxy: tools configured once, for every harness

Recorded 2027-01-01, as a design pass; nothing here is built. It sits beside `tools.md`, whose
hosted-tool loop it later meets (below), and reuses what the appliance already has: the router's
one endpoint, admin users, API keys with scopes, pins, and the Updates view.

## Why the appliance

Setting up an MCP server is per harness: each has its own configuration format, its own way to
give credentials, its own idea of which transports it takes. Worse, it is per harness *every
time something changes* -- a server moves, a token is rotated, a tool is added or should no
longer be offered -- and each harness on each machine has to be updated to match. The appliance
is already the one address and the one key a harness is configured with. If it also serves one
MCP endpoint that aggregates the servers an administrator has configured, a harness is set up
for MCP once, and every later change happens in one place, with the harnesses told by the
protocol's own list-changed notifications rather than by hand.

It stays within the appliance's purpose -- making a local stack easy to point a client at -- so
long as it stays a proxy: it serves tools that live elsewhere, and does not host them.

**Out of scope, from the start: stdio servers.** Running them properly means a container per
user, or per session, with its own filesystem and network policy; from inside a containerized
appliance that means managing sibling containers through the host's runtime, which is platform
work of a kind this project has avoided. A stdio server can still be served, by running it
behind one of the common stdio-to-HTTP bridges wherever the user wants it to run: the appliance
sees a remote server, and the decision of where that code runs stays the user's.

## Prior art

| project | what it is | for this |
|---|---|---|
| MetaMCP | aggregator with namespaces (servers grouped), endpoints per namespace, tool filtering and overrides, middleware | the model to take -- namespaces, per-tool overrides; archived by its developer, and without admin user management |
| [ContextForge](https://github.com/IBM/mcp-context-forge) (IBM) | registry and federation gateway, Apache-2.0 | broad, and heavy for one box |
| [agentgateway](https://github.com/agentgateway/agentgateway) (Linux Foundation) | data-plane proxy in Rust | a proxy without the registry, policy or UI |
| MCPJungle | team registry with ACLs, MPL-2.0 | one-to-one endpoints, no aggregation under one endpoint |
| Docker MCP Gateway | runs stdio servers in containers | the part left out of scope |

None is adopted, for the reason LiteLLM is not adopted for search (`tools.md`): the appliance
already has the identity system, the scopes, the pins and the UI a gateway needs, and a second
gateway means a second set of users and keys to keep in step with the first. What is taken is
MetaMCP's shape.

## The protocol made this easier in July

MCP's 2026-07-28 revision removed the session: no `initialize` handshake, no `Mcp-Session-Id`;
each request carries its protocol version and client capabilities in `_meta`, and a server
answers `server/discover`. For a proxy this is the difference between holding an upstream
session per client connection and forwarding requests. Three provisions in it matter most here:

- **Lists may vary by authorization.** A tool list "MAY vary by the authorization presented on
  the request", though never per connection -- so a list filtered by API key is conformant, and
  is marked `cacheScope: private` so no shared intermediary caches one key's list for another.
  Servers SHOULD list in a deterministic order; the proxy does.
- **Routing headers.** Requests mirror the method and the tool name into `Mcp-Method` and
  `Mcp-Name` so gateways can route without parsing the body. This proxy parses the body anyway,
  since it renames tools (below) -- and the spec says a gateway that enforces policy on those
  headers must reject versions that predate header-body validation rather than trust them, which
  it will not be doing.
- **Server-to-client requests became retries.** Sampling, elicitation and roots are now
  Multi Round-Trip Requests: an `input_required` result with an opaque `requestState`, which
  the client echoes on a retry carrying its answers. A proxy passes these through -- but the
  `requestState` a client sees must be the proxy's own, sealed (authenticated encryption, bound
  to the key, the upstream, the tool and a short expiry) with the upstream's inside it, or a
  client could replay one upstream's state to another, or another key's. The spec asks the same
  of servers; for a proxy it is what stops a retry being redirected. It is the rule `tools.md`
  arrived at for search results: state a client carries is sealed and self-contained, never a
  reference it could name.

**But the field is not modern yet.** Most harnesses and servers speak the 2025 revisions, with
sessions, for a while yet, and the spec's own compatibility table is plain: modern and legacy
peers do not interoperate; only a dual-era peer talks to both. So the proxy is **dual-era on
both sides** -- serving legacy clients with sessions scoped to themselves, and probing each
upstream's era (a modern request first, falling back to `initialize`, then to the old HTTP+SSE
transport), cached per origin and probed again when it stops holding. Most of the protocol work
is here, and whether the official Python SDK (MIT) does it for us is the first thing to settle
in a prototype; the proxy's value is in its policy, not in its JSON-RPC.

**List changes are fanned out.** Notifications now arrive on `subscriptions/listen` streams.
The proxy holds one upstream, per server, and forwards a tool-list change to each client
stream whose key can see that server, tagged with that client's subscription id -- and sends
its own when an administrator changes anything. That second case is the feature: the harness
learns of the change without anyone touching it.

## What an administrator configures

- **Servers**: an upstream's URL, its credentials, and a short name that becomes its tools'
  prefix. Its era and health are observed, not configured.
- **Tools, pinned.** What a server offers is not exposed as it arrives. Its tool definitions
  -- name, description, input and output schema, annotations -- are shown for approval, and an
  approved tool is pinned by a hash of its definition, as a mode's template is pinned
  (`router.md`). When an upstream changes a pinned tool, that tool is withheld until the change
  is approved, and the change appears in the Updates view with a diff; a new tool waits for
  approval the same way. Two reasons, either sufficient:
  - **Rug pulls.** A tool's description is instructions to the model, and a server that changes
    one after it was approved has changed what the model is told to do. Hash-pinning at a
    gateway is the common defence (OWASP's MCP Top 10 files this under tool poisoning). It does
    not catch a tool poisoned from the first listing -- only reading the definition at approval
    does, which is why approval shows it whole.
  - **Prefix stability.** Tool definitions render into the prompt's tools section, before the
    conversation. A server that rewords a description on each release would miss the prefix
    cache for every conversation on every harness using it; pinned, it changes only when
    someone decides it should.
- **Overrides.** Per tool: hidden, renamed, or given a description of the administrator's own
  -- a long upstream description is tokens in every prompt, and a shorter one that works is a
  real saving on a small model.
- **Toolsets**: named selections of tools across servers, which is MetaMCP's namespace. A key is
  given toolsets; the single endpoint `/mcp` shows a key every tool its toolsets contain, and
  `/mcp/<toolset>` shows one toolset, for a harness that should see fewer tools than its key
  allows.

**The tool count is a budget here.** Every tool a harness is offered is a definition in every
prompt, and on a 16 GB card with a 9B model, eighty tool definitions are thousands of tokens of
context and a choice the model makes worse the more it has. So the guide should say what a
toolset costs -- its definitions' tokens under the model's own template, measured as efforts
are measured (`router.md`) -- beside the context it takes them from.

**Names stay put.** A tool's exposed name (`prefix__tool`) is in harnesses' histories and in
conversations; renaming a server's prefix would break every conversation that called one of its
tools. So a renamed prefix keeps its former name as an alias, as a renamed handle does
(`identity.md`).

## Credentials, both ways

**From harnesses: the API key.** A key gains toolsets, as it has intents; the MCP endpoint is
one more route the router allows, with the key's scope deciding what is listed and what may be
called -- checked on every call, not only in the list, since a client can call a name it was
never shown. Most harnesses configure a remote MCP server with a static header, so a bearer key
is enough for them. Clients that accept only OAuth (hosted chat products' connectors, some
desktop apps) need the appliance to be an authorization server; the spec's move from dynamic
client registration to client metadata documents makes that smaller than it was, and it is a
later step.

**To upstreams: the appliance's own.** The client's key is never sent upstream -- the spec
forbids passing tokens through, and the key is the appliance's secret regardless. Each upstream
has credentials of its own, in three stages:

1. **Shared and static**: a header or bearer token an administrator enters once, for servers
   the whole box uses under one identity.
2. **Shared, by OAuth**: the appliance as the OAuth client, authorized once through the UI,
   holding and refreshing the token -- RFC 9207 issuer checks and audience-bound tokens as the
   current spec requires.
3. **Per user**: the same, per user, for servers where whose identity acts matters (a code host,
   a mailbox). Keys already belong to users (`api_keys.user_id`), so the call is made with the
   credentials of the key's user; a user who has not authorized a server does not see its
   tools.

Upstream tokens are more sensitive than anything the appliance holds today -- a code host's
token acts as a person -- and the secrets table keeps values as given. Encrypting them under a
key kept outside the database does not stop someone with a shell on the box, but keeps them
out of a copied database, and is worth deciding before stage 2.

## Safety

- **Upstreams are the administrator's to name**, never a client's. A server on the local
  network is legitimate here (a home automation server is the obvious one), so the public-only
  rule of `tools.md` does not apply; instead each upstream is reached only at the address it was
  configured with, and a redirect elsewhere is refused.
- **The endpoint checks `Origin`**, as the spec requires of servers, so a web page in a browser
  on the same network cannot drive it through DNS rebinding.
- **Tool results are untrusted**, and MCP sharpens the risk `tools.md` describes: tools can
  read private data *and* act outwardly, so a prompt injection in one tool's result can drive
  another tool's call. The proxy cannot judge intent. What it can do is keep each harness's
  toolset to what it needs, show each tool's annotations (`readOnlyHint`, `destructiveHint`) at
  approval, and keep a record.
- **The record is of calls, not contents**: which key called which tool, when, how long it took,
  how large the arguments and result were, and whether it failed -- never the arguments or
  results themselves, for the reason the request tap is not built (`router.md`).
- **Bounded**: a timeout, a result size cap and a concurrency limit per upstream, so one slow
  or hostile server cannot hold the router's workers.

## Where it meets hosted tools

Two convergences, later and each optional:

- **The search backend as an upstream.** `tools.md`'s SearXNG service, served through the proxy
  as a built-in server, gives search to harnesses that take MCP but not hosted tools.
- **MCP tools executed by the router.** The Responses API takes `{"type": "mcp", "server_url":
  ...}` in `tools`, and the Messages API an `mcp_servers` connector: the provider, not the
  client, calls the MCP server inside the request. With the hosted-tool loop built, a request
  naming one of the appliance's own toolsets can have its tools run by the router in the same
  way -- harnesses that support neither MCP nor any tool configuration still get tools. A
  request naming any other server URL is refused: the appliance does not fetch what a client
  names (`TODO: media-fetch`).

Answering upstream sampling requests with the appliance's own models is possible under MRTR, and
deliberately not planned: sampling is deprecated in the current spec, and it would make the
appliance spend its GPU on requests no user made.

## Order of work

1. **Tools through one endpoint**: the dual-era endpoint and upstream client, tools only,
   static credentials, pinning and approval, toolsets, keys' toolsets, the call record, and
   per-harness setup snippets generated for a key (Claude Code's `claude mcp add`, opencode's
   and VS Code's JSON) -- the one-time setup, made copy-and-paste.
2. **Changes pushed**: list-changed fan-out; resources and prompts; MRTR passed through with
   sealed state.
3. **OAuth upstreams**, shared and then per user; encrypted upstream secrets before the first.
4. **The appliance as an authorization server**, for OAuth-only clients.
5. **Convergence** with hosted tools, once `TODO: hosted-tools` exists.
