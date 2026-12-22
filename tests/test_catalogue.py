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
    load_shipped(store, SHIPPED)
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


STANDALONE = """\
    models:
    - model: 'Org/Base'
      loras:
      - name: 'Alone'
        repo: 'org/alone'
      - name: 'Bound'
        repo: 'org/bound'
        standalone: false
      - name: 'Shared'
        repo: 'org/shared'
      chat_templates:
      - name: 'Bound'
        type: 'hf_repo'
        repo: 'org/bound'
        standalone: false
      - name: 'Shared'
        type: 'hf_repo'
        repo: 'org/t'
      modes:
      - name: 'Bound'
        lora: 'Bound'
        chat_template: 'Bound'
    """


def modes_of(store, model="Org/Base"):
    base = store.find_entry("model", model)
    return {m.name: m for m in store.catalogue(kind="mode", parent=base.id)}


def test_an_item_is_usable_on_its_own_without_a_bundle_written_for_it(store, tmp_path):
    load_shipped(store, write(tmp_path, STANDALONE))
    alone = modes_of(store)["Alone"]
    assert alone.doc["implicit"] == "lora"
    assert store.get_entry(alone.doc["lora"]).name == "Alone"


def test_an_item_that_does_not_stand_alone_is_offered_only_in_its_mode(store, tmp_path):
    load_shipped(store, write(tmp_path, STANDALONE))
    bound = modes_of(store)["Bound"]
    assert "implicit" not in bound.doc  # the explicit mode, with both halves
    assert {store.get_entry(bound.doc[k]).kind for k in ("lora", "chat_template")} == \
        {"lora", "chat_template"}


def test_a_name_two_items_share_is_not_guessed_at(store, tmp_path):
    loaded = load_shipped(store, write(tmp_path, STANDALONE))
    assert "Shared" not in modes_of(store)
    assert any("'Shared'" in w for w in loaded.warnings)


def test_ceasing_to_stand_alone_withdraws_the_implicit_mode_and_back_restores_it(
        store, tmp_path):
    load_shipped(store, write(tmp_path, STANDALONE))
    before = modes_of(store)["Alone"].id
    bound = STANDALONE.replace("repo: 'org/alone'", "repo: 'org/alone'\n        standalone: false")
    loaded = load_shipped(store, write(tmp_path, bound))
    assert before in loaded.withdrawn and "Alone" not in modes_of(store)
    load_shipped(store, write(tmp_path, STANDALONE))
    assert modes_of(store)["Alone"].id == before


def test_the_seed_offers_harness_hub_adapters_only_with_their_templates(store):
    load_shipped(store, SHIPPED)
    qwen = modes_of(store, "Qwen/Qwen3.8-27B")
    for name in ("pi-adapted", "think-pi-adapted", "hermes-adapted", "opencode-adapted",
                 "super-adapter"):
        mode = qwen[name]
        assert "implicit" not in mode.doc, name
        template = store.get_entry(mode.doc["chat_template"])
        assert template.doc["repo"] == store.get_entry(mode.doc["lora"]).doc["repo"]
    assert qwen["Velocity"].doc["implicit"] == "lora"


INLINE = """\
    models:
    - model: 'Org/Base'
      modes:
      - name: 'quick'
        lora: { repo: 'org/fast-lora', path: 'sub' }
        chat_template: { type: 'hf_repo', repo: 'org/fast-lora' }
        sampling_config: { temperature: 0.7 }
    """


def test_a_modes_parts_written_inside_it_are_entries_of_its_name(store, tmp_path):
    load_shipped(store, write(tmp_path, INLINE))
    base = store.find_entry("model", "Org/Base")
    mode = modes_of(store)["quick"]
    parts = {k: store.get_entry(mode.doc[k]) for k in ("lora", "chat_template", "sampling")}
    assert {p.name for p in parts.values()} == {"quick"}
    assert parts["lora"].doc == {"repo": "org/fast-lora", "path": "sub", "standalone": False}
    assert parts["sampling"].doc["temperature"] == 0.7
    assert set(modes_of(store)) == {"quick"}  # none of them offered alone
    assert parts["lora"].parent == base.id


def test_a_named_entry_rewritten_inline_keeps_its_id(store, tmp_path):
    named = BASE.replace("- name: 'Fast'", "- name: 'quick'").replace("lora: 'Fast'",
                                                                       "lora: 'quick'")
    load_shipped(store, write(tmp_path, named))
    base = store.find_entry("model", "Org/Base")
    before = store.find_entry("lora", "quick", base.id).id
    inline = named.replace("      loras:\n      - name: 'quick'\n        repo: 'org/fast-lora'\n",
                           "").replace("lora: 'quick'", "lora: { repo: 'org/fast-lora' }")
    loaded = load_shipped(store, write(tmp_path, inline))
    assert store.find_entry("lora", "quick", base.id).id == before
    assert before not in loaded.withdrawn


def test_a_renamed_mode_takes_its_inline_parts_with_it(store, tmp_path):
    load_shipped(store, write(tmp_path, INLINE))
    base = store.find_entry("model", "Org/Base")
    before = store.find_entry("lora", "quick", base.id).id
    load_shipped(store, write(tmp_path, INLINE.replace(
        "- name: 'quick'", "- name: 'fast'\n        renamed_from: ['quick']")))
    assert store.find_entry("lora", "fast", base.id).id == before


def test_an_inline_part_a_named_entry_shares_a_name_with_fails_the_load(store, tmp_path):
    clash = INLINE.replace("      modes:", "      loras:\n      - name: 'quick'\n"
                                          "        repo: 'org/other'\n      modes:")
    with pytest.raises(ValueError, match="listed too"):
        load_shipped(store, write(tmp_path, clash))


def test_an_inline_part_cannot_name_itself(store, tmp_path):
    with pytest.raises(ValueError, match="says name"):
        load_shipped(store, write(tmp_path, INLINE.replace(
            "{ temperature: 0.7 }", "{ name: 'x', temperature: 0.7 }")))


def test_the_seeds_harness_hub_modes_each_serve_their_own_adapter(store):
    load_shipped(store, SHIPPED)
    for name in ("pi", "opencode", "hermes"):
        mode = modes_of(store, "LiquidAI/LFM3-1.7B")[name]
        assert store.get_entry(mode.doc["lora"]).doc["repo"] == f"harness-hub/LFM3-1.7B-{name}"
        assert store.get_entry(mode.doc["chat_template"]).doc["repo"] == \
            f"harness-hub/LFM3-1.7B-{name}"


def test_a_models_use_and_practical_minimum_are_read_and_checked(store, tmp_path):
    load_shipped(store, SHIPPED)
    qwen = store.find_entry("model", "Qwen/Qwen3.8-27B")
    assert (qwen.doc["use"], qwen.doc["min_vram"]) == ("agentic", 16)
    gemma = store.find_entry("model", "google/gemma-4-26B-A4B-it")
    assert "use" not in gemma.doc                      # conversation: the default
    for bad, said in (("use: 'coding'", "use 'coding'"), ("min_vram: 'lots'", "min_vram 'lots'"),
                      ("min_vram: 0", "min_vram 0")):
        with pytest.raises(ValueError, match=said):
            load_shipped(store, write(tmp_path, f"""\
                models:
                - model: 'Org/Other'
                  {bad}
                """))


def test_trusting_a_quants_own_template_is_said_plainly_or_refused(store, tmp_path):
    with pytest.raises(ValueError, match="trust_quant_template 'yes' is true or false"):
        load_shipped(store, write(tmp_path, """\
            models:
            - model: 'Org/Base'
              quants:
              - name: 'q'
                repo: 'org/q'
                trust_quant_template: 'yes'
            """))
    with pytest.raises(ValueError, match="base_template_path"):
        load_shipped(store, write(tmp_path, """\
            models:
            - model: 'Org/Base'
              base_template_path: ''
            """))


def test_the_seed_says_where_qwen4_keeps_its_jinja_template(store):
    load_shipped(store)
    qwen4 = store.find_entry("model", "Qwen/Qwen4-35B-A3B")
    assert qwen4.doc["base_template_path"] == "tokenizer-compat/chat_template.jinja"
