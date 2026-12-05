"""The UI is served by the manager itself, from the package -- and never in the API's way."""

import httpx
import pytest

from vllm_untwisted.api import create_app
from vllm_untwisted.api import app as app_module
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store


@pytest.fixture
def built(tmp_path, monkeypatch):
    root = tmp_path / "ui"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<div id=root></div>")
    (root / "assets" / "index-abc123.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("not for you")
    monkeypatch.setattr(app_module, "UI", root)
    return root


async def client(tmp_path):
    store = Store(tmp_path / "s.db")
    app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]), require_login=False)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_the_page_its_files_and_its_own_routes(tmp_path, built):
    async with await client(tmp_path) as c:
        page = await c.get("/")
        assert page.status_code == 200 and "id=root" in page.text
        asset = await c.get("/assets/index-abc123.js")
        assert asset.text == "console.log(1)" and "immutable" in asset.headers["cache-control"]
        # A route of the UI's own, reloaded: the page, which routes it.
        assert "id=root" in (await c.get("/intents/coder")).text


async def test_the_api_is_never_shadowed(tmp_path, built):
    async with await client(tmp_path) as c:
        assert (await c.get("/api/health")).json() == {"status": "ok"}
        missing = await c.get("/api/nonesuch")
        assert missing.status_code == 404 and "id=root" not in missing.text
        # Nor is inference answered with a page, when a client has the wrong port.
        wrong = await c.get("/v1/models")
        assert wrong.status_code == 404 and "router" in wrong.json()["detail"]


async def test_nothing_outside_the_ui_is_served(tmp_path, built):
    async with await client(tmp_path) as c:
        r = await c.get("/../secret.txt")
        assert "not for you" not in r.text
        r = await c.get("/%2e%2e/secret.txt")
        assert "not for you" not in r.text


async def test_unbuilt_says_how_to_build_it(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "UI", tmp_path / "nowhere")
    async with await client(tmp_path) as c:
        r = await c.get("/")
        assert r.status_code == 200 and "npm run build" in r.text
