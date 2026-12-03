# untwisted UI

React + TypeScript + Vite. Built into the Python package (`vllm_untwisted/ui/`, ignored by
git and shipped in the wheel) and served by the manager itself, on its own port.

    npm install
    npm run dev       # Vite with hot reload; /api (events included) goes to a manager
    npm run build     # typecheck, test, build into the package
    npm test          # views rendered under jsdom
    npm run api       # regenerate src/api/schema.ts from the manager's OpenAPI schema
    npm run shot -- URL OUT.png [light|dark] [click-text...]   # a headless screenshot

`npm run dev` expects a manager at `http://127.0.0.1:8080` (`untwisted serve`); point it
elsewhere with `UNTWISTED_URL`. `npm run api` runs `../scripts/openapi.py` with `python3`,
which must be the interpreter untwisted is installed in (its venv first on `PATH`).

The types in `src/api/schema.ts` are the API's own: an endpoint that answers with a plain
dict is typed by hand in `src/api/client.ts`, and each of those is a place the schema could
say more. Views fetch once and keep up from the event stream (`src/api/events.ts`), never by
polling.
