"""What an engine reads from the hub, component by component: the repos, the commits each is
held to, and which files of each are read -- what updates are checked and approved by."""

import textwrap

import pytest

from vllm_untwisted import pins, uses
from vllm_untwisted.catalogue import load_shipped
from vllm_untwisted.engine import EngineConfig
from vllm_untwisted.store import Store

CATALOGUE = """\
    models:
    - model: 'Org/Base'
      quants:
      - name: 'q'
        repo: 'org/quant'
      loras:
      - name: 'Followed'
        repo: 'org/followed-lora'
      - name: 'Fixed'
        repo: 'org/fixed-lora'
        revision: '0123456789abcdef0123456789abcdef01234567'
      chat_templates:
      - name: 'Sharp'
        type: 'hf_repo'
        repo: 'org/templates'
        path: 'sharp.jinja'
    """
COMMIT = "a" * 40


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    with Store() as s:
        path = tmp_path / "models.yaml"
        path.write_text(textwrap.dedent(CATALOGUE))
        load_shipped(s, path)
        yield s


def components(store, options, modes=(), env=None):
    if store.get_intent("Coder") is None:
        cid = store.add(EngineConfig(name="Coder", options=options, env=env or {}))
        store.add_intent("Coder", "coder", cid, model="Org/Base",
                         modes=[(m, None) for m in modes])
    return {c.key: c for c in uses.in_use(store)}


def test_a_quants_weights_are_read_but_not_the_files_the_base_models_replace(store):
    base = store.find_entry("model", "Org/Base")
    store.pin_template(base.id, "{{ x }}", COMMIT, "chat_template.jinja")
    store.pin_ref("org/quant", "4.0bpw", "c" * 40)
    found = components(store, {"model": "org/quant", "revision": "4.0bpw"})
    weights = found["weights:org/quant@4.0bpw"]
    assert weights.commit == "c" * 40 and weights.weights
    assert weights.reads("model.safetensors") and weights.reads("tokenizer.json")
    assert not weights.reads("chat_template.jinja") and not weights.reads("README.md")
    template = found[f"base_template:{base.id}"]
    assert (template.repo, template.commit, template.target) == ("Org/Base", COMMIT, "template")
    assert template.reads("generation_config.json") and not template.reads("model.safetensors")


def test_a_quant_trusted_with_its_template_has_it_read(store, tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent(CATALOGUE).replace("repo: 'org/quant'",
                                                       "repo: 'org/quant'\n    trust_quant_template: true"))
    load_shipped(store, path)
    found = components(store, {"model": "org/quant", "revision": "4.0bpw"})
    assert found["weights:org/quant@4.0bpw"].reads("chat_template.jinja")
    assert not any(k.startswith("base_template:") for k in found)


def test_a_draft_a_tokenizer_and_another_revisions_tables_are_each_their_own(store):
    found = components(store, {"model": "org/quant", "revision": "4.0bpw",
                               "tokenizer": "org/tok",
                               "speculative_config": {"model": "org/draft", "revision": "4.00bpw"}},
                       env={"EXL3_NGRAM_REVISION": "8.0bpw"})
    assert not found["weights:org/quant@4.0bpw"].reads("ngram_embedding.safetensors")
    tables = found["tables:org/quant@8.0bpw"]
    assert tables.reads("ngram_embedding.safetensors") and not tables.reads("model.safetensors")
    assert found["draft:org/draft@4.00bpw"].weights
    tokenizer = found["tokenizer:org/tok@main"]
    assert tokenizer.reads("tokenizer.json") and not tokenizer.reads("model.safetensors")
    assert not tokenizer.weights


def test_a_loras_directory_is_read_and_who_moves_it_depends_on_who_named_its_commit(store):
    base = store.find_entry("model", "Org/Base")
    hub = store.add_hub(base.id, "Browsed", {"type": "hf_repo", "repo": "org/browsed",
                                              "path": "final", "revision": "b" * 40}, None)
    store.pin_ref("org/followed-lora", "main", "d" * 40)
    found = components(store, {"model": "org/quant"}, modes=["Followed", "Fixed", "Browsed"])
    by_repo = {c.repo: c for c in found.values() if c.kind == "lora"}
    assert (by_repo["org/followed-lora"].target, by_repo["org/followed-lora"].commit) == \
        ("ref", "d" * 40)
    assert by_repo["org/fixed-lora"].target == "fixed"          # the catalogue named it
    browsed = by_repo["org/browsed"]
    assert (browsed.target, browsed.ref, browsed.commit) == ("hub_lora", "main", "b" * 40)
    assert browsed.reads("final/adapter_model.safetensors")
    assert not browsed.reads("epoch-3/adapter_model.safetensors")
    store.set_hub_revision(store.get_entry(hub).doc["lora"], "e" * 40)
    found = components(store, {"model": "org/quant"}, modes=["Browsed"])
    assert next(c for c in found.values() if c.repo == "org/browsed").commit == "e" * 40


def test_a_mode_template_is_held_where_it_was_pinned(store):
    sharp = store.find_entry("chat_template", "Sharp", store.find_entry("model", "Org/Base").id)
    store.pin_template(sharp.id, "{{ s }}", COMMIT, "sharp.jinja")
    found = components(store, {"model": "org/quant"}, modes=["Sharp"])
    t = found[f"template:{sharp.id}"]
    assert (t.repo, t.ref, t.commit, t.files) == ("org/templates", "main", COMMIT, ("sharp.jinja",))


def test_a_branch_downloaded_before_pins_is_held_where_the_cache_has_it(store, tmp_path):
    root = tmp_path / "hub" / "models--org--quant"
    (root / "snapshots" / COMMIT).mkdir(parents=True)
    (root / "refs").mkdir()
    (root / "refs" / "4.0bpw").write_text(COMMIT)
    assert store.ref_pin("org/quant", "4.0bpw") is None
    assert pins.held(store, "org/quant", "4.0bpw") == COMMIT
    assert store.ref_pin("org/quant", "4.0bpw") == COMMIT
    # The cache's branch moving on does not move it.
    (root / "refs" / "4.0bpw").write_text("f" * 40)
    assert pins.held(store, "org/quant", "4.0bpw") == COMMIT
    pins.hold(store, "org/quant", "4.0bpw", "e" * 40)
    assert (root / "refs" / "4.0bpw").read_text() == "e" * 40
