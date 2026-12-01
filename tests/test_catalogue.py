"""The shipped catalogue, loaded: ids kept across reloads, renames followed, removals
withdrawn, references resolved or refused."""

import textwrap

import pytest

from vllm_untwisted.catalogue import SHIPPED, load_shipped
from vllm_untwisted.store import Store
from vllm_untwisted.store.ids import kind_of


@pytest.fixture
def store():
    with Store() as s:
        yield s


def write(tmp_path, text: str):
    path = tmp_path / "models.yaml"
    path.write_text(textwrap.dedent(text))
    return path


BASE = """\
    models:
    - model: 'Org/Base'
      tool_parser: qwen3_coder
      loras:
      - name: 'Fast'
        repo: 'org/fast-lora'
      sampling_configs:
      - name: 'Instruct'
        temperature: 0.7
      modes:
      - name: 'quick'
        lora: 'Fast'
        sampling_config: 'Instruct'
        default_reasoning: 'none'
    """


def test_the_shipped_seed_loads(store):
    loaded = load_shipped(store, SHIPPED)
    assert loaded.models == 3
    qwen = store.find_entry("model", "Qwen/Qwen3.8-27B")
    assert kind_of(qwen.id) == "cat"
    mode = store.find_entry("mode", "Velocity-Sharp", qwen.id)
    assert store.get_entry(mode.doc["lora"]).name == "Velocity"
    assert store.get_entry(mode.doc["chat_template"]).name == "Qwen-Sharp-Chat-Templates"


def test_references_are_ids_once_loaded(store, tmp_path):
    load_shipped(store, write(tmp_path, BASE))
    base = store.find_entry("model", "Org/Base")
    mode = store.find_entry("mode", "quick", base.id)
    assert {store.get_entry(mode.doc[k]).name for k in ("lora", "sampling")} == \
        {"Fast", "Instruct"}
    assert mode.doc["default_reasoning"] == "none"


def test_a_reload_keeps_every_id(store, tmp_path):
    path = write(tmp_path, BASE)
    load_shipped(store, path)
    before = {e.id for e in store.catalogue()}
    load_shipped(store, path)
    assert {e.id for e in store.catalogue()} == before


def test_a_rename_moves_the_entry_rather_than_replacing_it(store, tmp_path):
    load_shipped(store, write(tmp_path, BASE))
    base = store.find_entry("model", "Org/Base")
    old = store.find_entry("lora", "Fast", base.id).id
    renamed = BASE.replace("- name: 'Fast'", "- name: 'Quick'\n        renamed_from: ['Fast']")
    renamed = renamed.replace("lora: 'Fast'", "lora: 'Quick'")
    load_shipped(store, write(tmp_path, renamed))
    assert store.find_entry("lora", "Quick", base.id).id == old


def test_an_entry_gone_from_the_file_is_withdrawn_not_deleted(store, tmp_path):
    load_shipped(store, write(tmp_path, BASE))
    base = store.find_entry("model", "Org/Base")
    mode_id = store.find_entry("mode", "quick", base.id).id
    without = BASE[:BASE.index("      modes:")]
    loaded = load_shipped(store, write(tmp_path, without))
    assert loaded.withdrawn == [mode_id]
    assert store.get_entry(mode_id).withdrawn
    assert mode_id not in {e.id for e in store.catalogue()}
    # And back in the file, it is back -- with the same id.
    load_shipped(store, write(tmp_path, BASE))
    assert not store.get_entry(mode_id).withdrawn


def test_a_reference_that_does_not_resolve_fails_the_load(store, tmp_path):
    with pytest.raises(ValueError, match="does not have"):
        load_shipped(store, write(tmp_path, BASE.replace("lora: 'Fast'", "lora: 'Nope'")))


def test_a_reasoning_level_vllm_does_not_take_fails_the_load(store, tmp_path):
    with pytest.raises(ValueError, match="vLLM takes"):
        load_shipped(store, write(tmp_path, BASE.replace("'none'", "'extreme'")))
