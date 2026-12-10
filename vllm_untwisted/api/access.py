"""Who may use the management API, and the endpoints that say so: logins, accounts, keys
(`docs/design/engines.md`, "Accounts and keys").

Every `/api` request is someone's, but logging in and asking whether one is. A browser is
known by its login's cookie -- HttpOnly, SameSite=Strict, so another site's page cannot
send it, and a changing request carrying it from another origin is refused besides. The
CLI with `--url` sends a managing key, made for an account; run without one, it starts a
manager of its own for the command, and is let in by a token that manager made for it,
never written down. Nothing is let in for where it comes from: under WSL and in containers
loopback is forwarded more often than it looks.

The UI's files are not behind it: they hold nothing, and the page has to load to show the
login.
"""

from __future__ import annotations

import time
from dataclasses import asdict

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from vllm_untwisted import auth
from vllm_untwisted.store import ApiKey, Store, User
from vllm_untwisted.store.db import SESSION_DAYS

COOKIE = "untwisted_session"
#: What may be asked without being anyone.
OPEN = frozenset({"/api/auth/login", "/api/auth/me", "/api/health"})
#: Failed logins for a name from an address within `FAILURE_WINDOW_S` before it is told to
#: wait: a guesser at scrypt's pace is slow already, and slower still with this.
FAILURES = 5
FAILURE_WINDOW_S = 300.0


class Login(BaseModel):
    name: str
    password: str


class UserIn(BaseModel):
    name: str
    password: str


class UserPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str


class KeyIn(BaseModel):
    name: str
    #: "serve": the router. "manage": the management API, for an account -- the caller's,
    #: or with the CLI's own token, the one named.
    scope: str = "serve"
    user: str | None = None
    #: Intent ids or handles it may use; None for every one.
    models: list[str] | None = None
    extras: list[str] = []


class KeyPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    enabled: bool | None = None
    models: list[str] | None = None
    extras: list[str] | None = None


def install(app: FastAPI, api: APIRouter, *, require_login: bool) -> None:
    """The check on every `/api` request, and the endpoints for logins, accounts and keys.
    `require_login` False lets every request in -- tests, and nothing else."""
    app.state.require_login = require_login
    #: The token a manager started by the CLI for one command lets that command in by.
    app.state.local_token = None
    failures: dict[tuple[str, str], list[float]] = {}
    store: Store = app.state.store

    def who(request: Request) -> User | str | None:
        """The account a request is from; "local" for the CLI's own manager; None."""
        secret = _bearer(request)
        if secret:
            if app.state.local_token and auth.digest(secret) == auth.digest(app.state.local_token):
                return "local"
            key = store.key_for(secret, "manage")
            return store.get_user(key.user_id) if key and key.user_id else None
        cookie = request.cookies.get(COOKIE)
        return store.session_user(cookie) if cookie else None

    @app.middleware("http")
    async def check(request: Request, call_next):
        path = request.url.path
        if not app.state.require_login or not path.startswith("/api/") or path in OPEN:
            return await call_next(request)
        user = who(request)
        if user is None:
            return JSONResponse({"detail": (
                "that is not a managing key, or it is disabled" if _bearer(request) else
                "log in first -- or, from the CLI, send a managing key (--key or "
                "UNTWISTED_KEY; `untwisted key add NAME --manage --user ACCOUNT`)")},
                status_code=401)
        if request.method not in ("GET", "HEAD", "OPTIONS") and not _bearer(request) \
                and not _own_page(request):
            return JSONResponse({"detail": "not from this interface's own pages"},
                                status_code=403)
        request.state.user = user
        return await call_next(request)

    def me(request: Request) -> User | None:
        user = getattr(request.state, "user", None)
        return user if isinstance(user, User) else None

    # -- logging in ---------------------------------------------------------------------

    @api.post("/auth/login")
    def login(body: Login, request: Request, response: Response) -> dict:
        where = (body.name.strip().lower(), request.client.host if request.client else "")
        now = time.monotonic()
        recent = [t for t in failures.get(where, []) if now - t < FAILURE_WINDOW_S]
        if len(recent) >= FAILURES:
            raise HTTPException(429, "too many failed logins; try again in a few minutes")
        user = store.check_login(body.name, body.password)
        if user is None:
            failures[where] = [*recent, now]
            raise HTTPException(401, "no such account, or not its password")
        failures.pop(where, None)
        response.set_cookie(COOKIE, store.open_session(user.id), max_age=SESSION_DAYS * 86400,
                            httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", path="/")
        return {"user": _user_out(user)}

    @api.post("/auth/logout")
    def logout(request: Request, response: Response) -> dict:
        cookie = request.cookies.get(COOKIE)
        if cookie:
            store.close_session(cookie)
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @api.get("/auth/me")
    def whoami(request: Request) -> dict:
        """Who is logged in -- or that nobody is, and whether there is any account to log
        in to: none yet is made with the CLI."""
        if not app.state.require_login:
            return {"user": None, "required": False}
        user = who(request)
        if user is None:
            return JSONResponse({"user": None, "required": True,
                                 "accounts": bool(store.users())}, status_code=401)
        return {"user": _user_out(user) if isinstance(user, User) else {"name": user},
                "required": True}

    # -- accounts -----------------------------------------------------------------------

    @api.get("/users")
    def users() -> list[dict]:
        return [_user_out(u) for u in store.users()]

    @api.post("/users", status_code=201)
    def add_user(body: UserIn) -> dict:
        try:
            uid = store.add_user(body.name, body.password)
        except ValueError as exc:
            raise HTTPException(409 if "already exists" in str(exc) else 422, str(exc)) from exc
        return _user_out(store.get_user(uid))

    @api.patch("/users/{ref}")
    def set_password(ref: str, body: UserPatch) -> dict:
        try:
            store.set_password(ref, body.password)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return _user_out(store.get_user(ref))

    @api.delete("/users/{ref}", status_code=204)
    def delete_user(ref: str, request: Request) -> None:
        user = store.get_user(ref)
        if user is None:
            raise HTTPException(404, f"no account {ref!r}")
        if len(store.users()) == 1 and app.state.require_login:
            raise HTTPException(409, "the last account: nobody could log in to the "
                                "interface. Make another first")
        store.delete_user(user.id)

    # -- keys ---------------------------------------------------------------------------

    def models_of(refs: list[str] | None) -> list[str] | None:
        if refs is None:
            return None
        out = []
        for ref in refs:
            # By id, name, or the handle clients send.
            found = store.get_intent(ref) or store.resolve(ref)
            intent = getattr(found, "intent", found)
            if intent is None:
                raise HTTPException(404, f"no intent {ref!r}")
            out.append(intent.id)
        return out

    @api.get("/keys")
    def keys(request: Request) -> list[dict]:
        """Every router key, and the managing keys of the account asking."""
        mine = me(request)
        return [_key_out(store, k) for k in store.keys()
                if k.scope == "serve" or mine is None or k.user_id == mine.id]

    @api.post("/keys", status_code=201)
    def add_key(body: KeyIn, request: Request) -> dict:
        """A key, and the key itself -- the only time it is shown."""
        user_id = None
        if body.scope == "manage":
            caller = getattr(request.state, "user", None)
            if body.user is not None and caller in (None, "local"):
                found = store.get_user(body.user)
                if found is None:
                    raise HTTPException(404, f"no account {body.user!r}")
                user_id = found.id
            elif isinstance(caller, User):
                user_id = caller.id
            else:
                raise HTTPException(422, "a managing key is made for an account: name one")
        try:
            key, secret = store.add_key(body.name, body.scope, user_id=user_id,
                                        models=models_of(body.models), extras=body.extras)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**_key_out(store, key), "secret": secret}

    @api.patch("/keys/{kid}")
    def patch_key(kid: str, body: KeyPatch) -> dict:
        try:
            key = store.update_key(
                kid, name=body.name, enabled=body.enabled, models=models_of(body.models),
                clear_models="models" in body.model_fields_set and body.models is None,
                extras=body.extras)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return _key_out(store, key)

    @api.post("/keys/{kid}/reset")
    def reset_key(kid: str) -> dict:
        """A new secret for the key; the old one stops working now."""
        try:
            key, secret = store.reset_key(kid)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        return {**_key_out(store, key), "secret": secret}

    @api.delete("/keys/{kid}", status_code=204)
    def delete_key(kid: str) -> None:
        try:
            store.delete_key(kid)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc


def _own_page(request: Request) -> bool:
    """Whether a changing request on a login's cookie came from this interface's own pages.

    By the browser's own word (`Sec-Fetch-Site`), which a proxy does not change: the Host
    an origin would be compared with is rewritten by Vite's dev proxy and by relays, and
    every request from the interface was refused (found by the user, 2026-12-05). Only
    `same-origin` -- `same-site` is any other port of the same host, and SameSite=Strict
    still sends the cookie from there. Without the header, an older browser or not a
    browser at all, the Origin against the host it was sent to."""
    fetched = request.headers.get("sec-fetch-site")
    if fetched is not None:
        return fetched in ("same-origin", "none")
    origin = request.headers.get("origin")
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    return origin is None or origin.split("://", 1)[-1] == host


def _bearer(request: Request) -> str | None:
    value = request.headers.get("authorization", "")
    return value[7:].strip() or None if value[:7].lower() == "bearer " else None


def _user_out(user: User) -> dict:
    return {"id": user.id, "name": user.name, "created_at": user.created_at,
            "last_login_at": user.last_login_at}


def _key_out(store: Store, key: ApiKey) -> dict:
    doc = asdict(key)
    doc["models"] = None if key.models is None else [
        {"id": m, "handle": (i.handle if (i := store.get_intent(m)) else None)}
        for m in key.models]
    doc["user"] = (u.name if key.user_id and (u := store.get_user(key.user_id)) else None)
    return doc
