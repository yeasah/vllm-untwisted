"""Who may use the appliance: a login or managing key for the management API, an API key
for the router -- what each may reach, and what never leaves the router."""

import sys

import httpx
import pytest

from vllm_untwisted.api import create_app
from vllm_untwisted.api.app import router_for
from vllm_untwisted.api.serve import running_server
from vllm_untwisted.engine import EngineConfig, Supervisor
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store

from test_router import FAKE, chat, recorded

PASSWORD = "a long enough password"


@pytest.fixture
async def app(tmp_path):
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, lambda: Supervisor(start_timeout=15.0,
                                                              poll_interval=0.05,
                                                              shm_root=str(tmp_path)),
                                    fingerprint={}, reap_orphans=False, gpus=[]))
    store.add_user("admin", PASSWORD)
    yield app
    await app.state.manager.stop()
    store.close()


@pytest.fixture
async def api(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        yield c


async def login(api, name="admin", password=PASSWORD):
    return await api.post("/api/auth/login", json={"name": name, "password": password})


async def test_nothing_but_logging_in_without_a_login(api):
    assert (await api.get("/api/intents")).status_code == 401
    assert (await api.get("/api/events")).status_code == 401
    me = await api.get("/api/auth/me")
    assert me.status_code == 401 and me.json() == {"user": None, "required": True,
                                                   "accounts": True}
    assert (await api.get("/api/health")).status_code == 200
    # The page itself loads, to show the login.
    assert (await api.get("/")).status_code == 200


async def test_a_login_lasts_until_it_is_ended(api):
    assert (await login(api, password="not the password")).status_code == 401
    assert (await login(api, name="nobody")).status_code == 401
    r = await login(api)
    assert r.status_code == 200 and r.json()["user"]["name"] == "admin"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert (await api.get("/api/intents")).status_code == 200
    assert (await api.get("/api/auth/me")).json()["user"]["name"] == "admin"
    await api.post("/api/auth/logout")
    assert (await api.get("/api/intents")).status_code == 401


async def test_guessing_is_told_to_wait(api):
    for _ in range(5):
        assert (await login(api, password="wrong guess!")).status_code == 401
    assert (await login(api)).status_code == 429          # even the right one, for now


async def test_another_sites_page_cannot_change_anything_with_the_cookie(api):
    await login(api)

    async def change(**headers):
        return (await api.patch("/api/settings", json={"on_demand": False},
                                headers=headers)).status_code
    # The browser's own word: the interface's page, even through a proxy that rewrote
    # the host (Vite's dev server; every change was refused by the host check before).
    assert await change(**{"sec-fetch-site": "same-origin",
                           "origin": "http://localhost:5173"}) == 200
    assert await change(**{"sec-fetch-site": "cross-site",
                           "origin": "http://elsewhere.example"}) == 403
    # Another port of the same host is the same site, and gets the cookie: still refused.
    assert await change(**{"sec-fetch-site": "same-site",
                           "origin": "http://localhost:3000"}) == 403
    # No word from the browser: the origin against the host, or the host a proxy forwarded.
    assert await change(origin="http://elsewhere.example") == 403
    assert await change(origin="http://t") == 200
    assert await change(**{"origin": "http://ui:5173", "x-forwarded-host": "ui:5173"}) == 200
    # And logging out is a change like any other.
    r = await api.post("/api/auth/logout", headers={"sec-fetch-site": "same-origin"})
    assert r.status_code == 200
    assert (await api.get("/api/intents")).status_code == 401


async def test_a_new_password_ends_every_login(api, app):
    await login(api)
    app.state.store.set_password("admin", "another long password")
    assert (await api.get("/api/intents")).status_code == 401
    assert (await login(api, password="another long password")).status_code == 200


async def test_the_cli_gets_in_with_a_managing_key_and_only_that(api, app):
    await login(api)
    made = (await api.post("/api/keys", json={"name": "laptop cli", "scope": "manage"})).json()
    serving = (await api.post("/api/keys", json={"name": "client"})).json()
    assert made["secret"].startswith("utw_") and made["user"] == "admin"
    api.cookies.clear()
    bearer = {"Authorization": f"Bearer {made['secret']}"}
    assert (await api.get("/api/intents", headers=bearer)).status_code == 200
    # A router key is not one for the management API.
    assert (await api.get("/api/intents", headers={
        "Authorization": f"Bearer {serving['secret']}"})).status_code == 401
    # Nor is a managing key one for the router: different scopes.
    assert app.state.store.key_for(made["secret"], "serve") is None


async def test_a_key_is_shown_once_and_can_be_switched_off_reset_and_removed(api, app):
    await login(api)
    made = (await api.post("/api/keys", json={"name": "client"})).json()
    unknown = await api.post("/api/keys", json={"name": "x", "models": ["nope"]})
    assert unknown.status_code == 404
    listed = (await api.get("/api/keys")).json()
    assert [k["shown"] for k in listed] == [made["shown"]] and "secret" not in listed[0]
    assert made["secret"].startswith(made["shown"].rstrip("…"))
    store = app.state.store
    await api.patch(f"/api/keys/{made['id']}", json={"enabled": False})
    assert store.key_for(made["secret"], "serve") is None
    await api.patch(f"/api/keys/{made['id']}", json={"enabled": True})
    again = (await api.post(f"/api/keys/{made['id']}/reset")).json()
    assert store.key_for(made["secret"], "serve") is None
    assert store.key_for(again["secret"], "serve").name == "client"
    assert (await api.delete(f"/api/keys/{made['id']}")).status_code == 204
    assert store.key_for(again["secret"], "serve") is None


async def test_the_last_account_stays(api):
    await login(api)
    assert (await api.delete("/api/users/admin")).status_code == 409
    assert (await api.post("/api/users", json={"name": "b", "password": "short"})).status_code == 422
    assert (await api.post("/api/users", json={"name": "b", "password": PASSWORD})).status_code == 201
    assert (await api.delete("/api/users/b")).status_code == 204


# -- the router ---------------------------------------------------------------------------

@pytest.fixture
async def router(app, tmp_path):
    store = app.state.store
    events = tmp_path / "events"
    for handle in ("coder", "chat"):
        cid = store.add(EngineConfig(name=handle, options={"model": handle,
                                                           "events_file": str(events)},
                                     launcher=(sys.executable, FAKE)))
        store.add_intent(handle.title(), handle, cid)
    async with running_server(router_for(app).app) as url:
        async with httpx.AsyncClient(base_url=url, timeout=15.0) as client:
            yield client, store, events


async def test_the_router_wants_a_key_and_says_so_as_openai_would(router):
    client, store, _ = router
    r = await client.get("/v1/models")
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    assert r.headers["www-authenticate"] == "Bearer"
    bad = await client.get("/v1/models", headers={"Authorization": "Bearer utw_nope"})
    assert bad.status_code == 401
    # The router's own health needs nothing.
    assert (await client.get("/health")).status_code == 200
    _, secret = store.add_key("client")
    assert (await client.get("/v1/models", headers={"Authorization": f"Bearer {secret}"})
            ).status_code == 200
    # As Anthropic's clients send it.
    assert (await client.get("/v1/models", headers={"x-api-key": secret})).status_code == 200
    # Switched off: open, for a box nobody else can reach.
    store.set_setting("router_requires_key", False)
    assert (await client.get("/v1/models")).status_code == 200


async def test_a_key_for_some_models_sees_only_those(router):
    client, store, events = router
    coder = store.get_intent("Coder").id
    _, secret = store.add_key("coder only", models=[coder])
    auth = {"Authorization": f"Bearer {secret}"}
    ids = [m["id"] for m in (await client.get("/v1/models", headers=auth)).json()["data"]]
    assert ids == ["coder"]
    r = await client.post("/v1/chat/completions", json={**chat(), "model": "chat"}, headers=auth)
    assert r.status_code == 404 and "does not exist" in r.json()["error"]["message"]
    r = await client.post("/v1/chat/completions", json={**chat(), "model": "coder"}, headers=auth)
    assert r.status_code == 200
    # The key went no further than the router.
    assert await recorded(events, "request /v1/chat/completions")
    assert "header authorization" not in events.read_text()
    # The model gone, the key may use nothing -- not everything.
    store.delete_intent("Coder")
    assert (await client.get("/v1/models", headers=auth)).json()["data"] == []
