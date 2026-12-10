"""LoRAs from the hub index: read from where the settings say, named for a mode, and made into
catalogue entries when one is chosen -- once, and kept."""

import gzip
import json

import pytest

from vllm_untwisted import hub_index
from vllm_untwisted.hub_index import HubIndex, HubIndexError, mode_name
from vllm_untwisted.store import Store


@pytest.mark.parametrize("base,repo,name", [
    ("Qwen/Qwen4-35B-A3B", "OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA", "Uncensored"),
    ("Qwen/Qwen4-35B-A3B", "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA", "Multilingual-Fix"),
    ("google/gemma-4-31B-it", "someone/gemma-4-31b-financial-reasoning-lora",
     "financial-reasoning"),
    ("Qwen/Qwen3.5-2B", "x/budgetrouter-qwen3.5-2b-lora", "budgetrouter"),
    ("Qwen/Qwen3.5-9B", "ZefanCai/Open-Jev-9B", "Open-Jev-9B"),
    # Nothing left but what it is: the repo's own name, rather than none.
    ("Qwen/Qwen4-35B-A3B", "x/Qwen4-35B-A3B-LoRA", "Qwen4-35B-A3B-LoRA"),
])
def test_a_browsed_loras_mode_is_named_for_what_sets_it_apart(base, repo, name):
    assert mode_name(base, repo) == name


def test_only_a_hub_reference_names_a_repo():
    assert hub_index.repo_of("hub:org/repo") == "org/repo"
    assert hub_index.repo_of("Thinking") is None
    with pytest.raises(HubIndexError, match="names no repo"):
        hub_index.repo_of("hub:repo")


def record(path="adapter_config.json", **adapter):
    return {"sha": "c0ffee", "repo": "org/Base-Uncensored-LoRA",
            "adapters": [{"path": path, "max_rank": 16, **adapter}]}


@pytest.fixture
def store():
    with Store() as s:
        yield s


@pytest.fixture
def base(store):
    eid = store.upsert_shipped("model", "", "Org/Base", {})
    store.commit()
    return store.get_entry(eid)


def test_a_chosen_lora_is_pinned_to_the_commit_its_record_names(store, base):
    name, lora, template = hub_index.entries(store, base.id, base.name, "org/Base-Uncensored-LoRA",
                                             record("sub/adapter_config.json"))
    assert name == "Uncensored"
    assert lora == {"type": "hf_repo", "repo": "org/Base-Uncensored-LoRA", "revision": "c0ffee",
                    "path": "sub", "standalone": False}
    assert template is None


def test_a_template_is_bound_only_when_it_is_not_the_base_models(store, base):
    repo = "org/Base-Uncensored-LoRA"
    own = hub_index.entries(store, base.id, base.name, repo,
                            record(chat_template="chat_template.jinja"))[2]
    assert own == {"type": "hf_repo", "repo": repo, "path": "chat_template.jinja",
                   "revision": "c0ffee", "standalone": False}
    copied = hub_index.entries(store, base.id, base.name, repo,
                               record(chat_template="chat_template.jinja",
                                      chat_template_base="b45e"))[2]
    assert copied is None


def test_an_adapter_of_the_embeddings_or_head_is_refused(store, base):
    with pytest.raises(HubIndexError, match="embeddings or the head"):
        hub_index.entries(store, base.id, base.name, "org/Base-Uncensored-LoRA",
                          record(embed=True))


def test_a_name_already_taken_gets_the_org_back(store, base):
    store.upsert_shipped("lora", base.id, "Uncensored", {"repo": "else/where"})
    name, *_ = hub_index.entries(store, base.id, base.name, "org/Base-Uncensored-LoRA", record())
    assert name == "org-Uncensored"


class Recorded(HubIndex):
    """An index whose records are given, counting how often one is asked for."""

    def __init__(self, records):
        super().__init__()
        self.records, self.asked = records, 0

    async def record(self, settings, launcher, base, repo):
        self.asked += 1
        if repo not in self.records:
            raise HubIndexError(f"no {repo}")
        return self.records[repo]


async def test_choosing_makes_one_mode_and_choosing_again_finds_it(store, base):
    repo = "org/Base-Uncensored-LoRA"
    index = Recorded({repo: record(chat_template="chat_template.jinja")})
    mode_id = await hub_index.choose(store, index, {}, (), base, repo)
    mode = store.get_entry(mode_id)
    assert (mode.kind, mode.name, mode.origin) == ("mode", "Uncensored", "hub")
    assert store.get_entry(mode.doc["lora"]).doc["repo"] == repo
    assert store.get_entry(mode.doc["chat_template"]).kind == "chat_template"
    # Neither half is offered on its own, and the second choice asks nothing of the index.
    assert await hub_index.choose(store, index, {}, (), base, repo) == mode_id
    assert index.asked == 1
    assert [m.name for m in store.catalogue(kind="mode", parent=base.id)] == ["Uncensored"]


async def test_a_catalogue_reload_keeps_what_was_chosen(store, base, tmp_path):
    from vllm_untwisted.catalogue import load_shipped
    repo = "org/Base-Uncensored-LoRA"
    mode_id = await hub_index.choose(store, Recorded({repo: record()}), {}, (), base, repo)
    (tmp_path / "models.yaml").write_text("models:\n- model: 'Org/Base'\n")
    load_shipped(store, tmp_path / "models.yaml")
    assert not store.get_entry(mode_id).withdrawn


def tree(tmp_path, entries):
    (tmp_path / "lora_index.json.gz").write_bytes(gzip.compress(json.dumps(entries).encode()))
    return tmp_path


async def test_a_local_tree_is_read_instead_of_the_bucket(tmp_path):
    root = tree(tmp_path, {"Org/Base": {"org/a": {"cat": "other"}}})
    (root / "Org" / "Base").mkdir(parents=True)
    (root / "Org" / "Base" / "org--a.json").write_text(json.dumps(record()))
    index = HubIndex()
    settings = {"loras_dir": str(root), "loras_bucket": "never/asked"}
    assert (await index.models(settings, ()))["Org/Base"]["org/a"]["cat"] == "other"
    assert (await index.record(settings, (), "Org/Base", "org/a"))["sha"] == "c0ffee"
    with pytest.raises(HubIndexError, match="no Org/Base/org--b.json"):
        await index.record(settings, (), "Org/Base", "org/b")


async def test_without_a_source_there_is_no_index():
    with pytest.raises(HubIndexError, match="no LoRA index is configured"):
        await HubIndex().models({"loras_dir": "", "loras_bucket": ""}, ())


async def test_the_bucket_is_asked_again_only_after_a_while(monkeypatch, tmp_path):
    from vllm_untwisted import templates
    tree(tmp_path, {"Org/Base": {}})
    asked = []

    async def run(request, launcher, timeout=0):
        asked.append(request)
        return {"path": str(tmp_path / "lora_index.json.gz"), "stale": None}
    monkeypatch.setattr(templates, "run", run)
    index, settings = HubIndex(), {"loras_dir": "", "loras_bucket": "o/b"}
    await index.models(settings, ())
    await index.models(settings, ())
    assert asked == [{"op": "bucket_file", "bucket": "o/b", "path": "lora_index.json.gz"}]
    monkeypatch.setattr(hub_index, "TTL", 0.0)
    await index.models(settings, ())
    assert len(asked) == 2


def card(monkeypatch, tmp_path, text):
    import huggingface_hub

    from vllm_untwisted import hub_fetch
    local = tmp_path / "README.md"
    local.write_text(text)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(local))
    return hub_fetch.readme({"repo": "org/a"})


def test_a_cards_front_matter_is_its_tags_and_not_its_text(monkeypatch, tmp_path):
    got = card(monkeypatch, tmp_path, "---\nlicense: apache-2.0\nlibrary_name: peft\n"
               "tags:\n- lora\n- roleplay\nbase_model: Org/Base\nlanguage: [en, fr]\n"
               "datasets:\n- org/chats\n---\n\n# A\n")
    assert got["text"] == "# A\n"
    assert got["meta"] == {"library_name": ["peft"], "tags": ["lora", "roleplay"],
                           "datasets": ["org/chats"], "language": ["en", "fr"],
                           "license": ["apache-2.0"]}


def test_front_matter_that_does_not_parse_is_no_tags(monkeypatch, tmp_path):
    got = card(monkeypatch, tmp_path, "---\ntags: [unclosed\n---\n# A\n")
    assert got == {"text": "# A\n", "meta": {}}
