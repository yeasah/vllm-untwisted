import re
import os
import json
import gzip
import hashlib
import yaml
import datetime
import glob
import time
import argparse
from pathlib import Path
from huggingface_hub import HfApi
from tqdm import tqdm

MAX_NUM_ADAPTERS = 10
#: Bumped when a repo's record gains something only a rescan can fill in.
SCAN_VERSION = 2
#: Files besides any *.jinja that may hold a base model's chat template.
BASE_TEMPLATE_FILES = ("tokenizer_config.json", "chat_template.json")

CATEGORIES = {
    "security": {
        "match": [
            "prompt-injection",
            "offensive-security",
            "cybersecurity",
            "safety-research",
            "model-organism",
            "security",
            "harmful",
            "toxic",
            "red-team",
            "ai-safety-research",
            "ai-safety"
        ],
        "priority": 10,
    },

    "nsfw": {
        "match": [
            "nsfw",
            "adult-content",
            "mature",
            "explicit"
        ],
        "priority": 9,
    },

    "uncensored": {
        "match": [
            "refusal-abliteration",
            "uncensored",
            "abliterated",
            "heretic",
            "obliteratus",
            "abliteration",
            "refusal-direction",
        ],
        "priority": 8,
    },

    "distillation": {
        "match": [
            "distillation",
        ],
        "priority": 7,        
    },

    "decision": {
        "match": [
            "decision",
            "decision-model",
            "jev",
            "typed-decisions",
            "decision-making"
        ],
        "priority": 6,
    },

    "medical": {
        "match": [
            'medical-law',
            'medical-imaging',
            'radiology',
            'medical',
            'healthcare',
            'clinical-nlp',
        ],
        "priority": 5,
    },

    # Coding and agent work, one category: harness adapters fall either side of any line
    # drawn between them, by how a card happens to position itself.
    "work": {
        "match": [
            "opencode",
            "devops",
            "code",
            "code-specialist",
            "code-review",
            "coding",
            "decompilation",
            "code-generation",
            "coding-agent",
            "agentic-coding",
            "software-engineering",
            "engineering",
            "terminal-agent",
            "agents",
            "agent",
            "agentic",
            "hermes-agent",
            "hermes",
            "harness-adapter",
            "efficient-thinking",
            "token-efficient",
            "token-efficiency",
            "efficient-reasoning",
            "concise-reasoning",
        ],
        "priority": 4.5,
    },

    "roleplay": {
        "match": [
            "roleplay",
            "character-roleplay",
            "persona",
        ],
        "priority": 3,
    },

    "story": {
        "match": [
            "storytelling",
            "story generation",
            "creative-writing",
            "novel"
        ],
        "priority": 2,
    },

    "guardrail": {
        "match": [ "guardrail" ],
        "priority": 1,
    }
}

other_tags = {}

def categorize(tags):
    cur_tag = None
    cur_prio = None
    matching_tags = None
    for n,p in CATEGORIES.items():
        if any(match in tags for match in p["match"]) and not any(match in tags for match in p.get("negative_match", [])):
            prio = p.get("priority")
            if prio and (not cur_prio or prio > cur_prio):
                cur_prio = prio
            if prio == cur_prio:
                matching_tags = list(set(p["match"]) & set(tags))
                cur_tag = n
    if not cur_tag:
        cur_tag = 'other'
        for t in tags:
            if t not in other_tags:
                other_tags[t] = 0
            other_tags[t] += 1
    return (cur_tag, matching_tags)

_ROUTED = re.compile(r"(?<!shared_)(?<!shared\.)experts", re.I)
_EMBEDDINGS = re.compile(r"lm_head|embed_tokens", re.I)

def parse_adapter_config(config, adapter):
    # `r` is the base rank; `rank_pattern` may raise it for some modules (ZelligeAI/
    # Tessera-27B-B-CJK-LoRA: r 32, one module at 96). The largest is what a server sizes.
    ranks = [config.get("r")] if isinstance(config.get("r"), int) else []
    pattern = config.get("rank_pattern") or {}
    if isinstance(pattern, dict):
        ranks += [v for v in pattern.values() if isinstance(v, int)]
    adapter["max_rank"] = max(ranks) if ranks else None
    targets = config.get("target_modules") or []
    targets = [targets] if isinstance(targets, str) else list(targets)
    targets += list(config.get("target_parameters") or [])
    adapter["routed_experts"] = any(_ROUTED.search(str(t)) for t in targets)
    adapter["embed"] = any(_EMBEDDINGS.search(str(t)) for t in targets)
    # Modules carried whole, not as deltas (an embedding saved entire): no server takes
    # them as a LoRA, whatever adapts the embedding as one.
    saved = config.get("modules_to_save") or []
    adapter["whole"] = bool([saved] if isinstance(saved, str) else list(saved))

def template_texts(path):
    """The chat templates a file holds: a .jinja is one, a tokenizer_config.json or
    chat_template.json may embed one, or a list of named ones."""
    with open(path, "r") as f:
        text = f.read()
    if path.endswith(".jinja"):
        return [text]
    try:
        ct = json.loads(text).get("chat_template")
    except (ValueError, AttributeError):
        return []
    if isinstance(ct, str):
        return [ct]
    if isinstance(ct, list):
        return [t["template"] for t in ct if isinstance(t, dict) and isinstance(t.get("template"), str)]
    return []

def template_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()

def base_templates(api, model, work_dir):
    """Every chat template the base model has ever shipped, anywhere in its repo, as
    hash -> the first commit that had it. Commits already looked at are cached, so a run
    only lists the trees of new ones, and only downloads blobs it has not hashed before."""
    cache_file = os.path.join(work_dir, "base_templates", f"{model.replace('/', '--')}.json")
    cache = {"commits": {}, "blobs": {}}
    if os.path.isfile(cache_file):
        with open(cache_file, "r") as f:
            cache = json.load(f)
    try:
        commits = api.list_repo_commits(model)
    except Exception as e:
        tqdm.write(f"{model}: can't list commits ({e}); no base templates to match")
        return {}
    dl_cache = os.path.join(work_dir, "adapter_cache")
    for c in commits:
        if c.commit_id in cache["commits"]:
            continue
        hashes = []
        for f in api.list_repo_tree(model, recursive=True, revision=c.commit_id):
            name = os.path.basename(f.path)
            if not (name.endswith(".jinja") or name in BASE_TEMPLATE_FILES) or not hasattr(f, "blob_id"):
                continue
            if f.blob_id not in cache["blobs"]:
                local = api.hf_hub_download(repo_id=model, filename=f.path, revision=c.commit_id, cache_dir=dl_cache)
                cache["blobs"][f.blob_id] = [template_hash(t) for t in template_texts(local)]
            hashes += cache["blobs"][f.blob_id]
        cache["commits"][c.commit_id] = sorted(set(hashes))
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(cache, f)
    first = {}
    for c in reversed(commits):  # oldest first
        for h in cache["commits"][c.commit_id]:
            first.setdefault(h, c.commit_id)
    return first

def scan_adapters(api, model, configs, templates, weights, work_dir, local_only):
    """The adapters worth recording, closest to the root first: only the best few are
    downloaded, since some repos hold every epoch they ever saved."""
    dl_cache = os.path.join(work_dir, "adapter_cache")
    adapters = []
    for fn in sorted(configs, key=lambda p: (len(p), p))[:MAX_NUM_ADAPTERS]:
        dirname = os.path.dirname(fn)
        # an adapter without weights is not an adapter at all
        if not dirname in weights:
            continue
        adapter = {"path": fn}
        local = api.hf_hub_download(repo_id=model.id, filename=fn, revision=model.sha, cache_dir=dl_cache)
        with open(local, "r") as f:
            parse_adapter_config(json.load(f), adapter)
        if dirname in templates:
            adapter["chat_template"] = templates[dirname]
            local = api.hf_hub_download(repo_id=model.id, filename=templates[dirname], revision=model.sha, cache_dir=dl_cache, local_files_only=local_only)
            adapter["chat_template_sha256"] = template_hash(template_texts(local)[0])
        adapters.append(adapter)
    return adapters

def record_path(model_dir, repo):
    return os.path.join(model_dir, f"{repo.replace('/', '--')}.json")

def process_model(model_dir, model_name, filter, work_dir, force_rescan, exclude=None):
    api = HfApi()
    base_tmpl = base_templates(api, model_name, work_dir)
    models = api.list_models(filter=filter, full=True, gated=False)
    out = []
    exclude = list(exclude or []) + [ "ninfer", "strata", "gr8", "mlx", "sili-vertical" ]

    prev_loras = {}
    for file in glob.glob(os.path.join(model_dir, "*.json")):
        with open(file, "r") as f:
            lora = json.load(f)
            if 'repo' in lora:
                prev_loras[lora['repo']] = lora

    cur_time = datetime.datetime.now().astimezone()
    updated = False
    seen = set()

    for model in tqdm(list(models), desc=model_name):
        if any(ex in model.tags for ex in exclude):
            continue
        prev = prev_loras.get(model.id)
        prev_valid = prev is not None and prev.get("v") == SCAN_VERSION and prev["sha"] == model.sha

        record = {
            "v": SCAN_VERSION,
            "sha": model.sha,
            "last_modified": model.last_modified.isoformat(),
            "repo": model.id,
            "created_at": model.created_at.isoformat(),
            "downloads": model.downloads,
            "likes": model.likes,
            "trending": model.trending_score,
            "tags": model.tags,
        }
        configs = []
        weights = {}
        templates = {}
        has_safetensors = False
        has_config = False
        for file in model.siblings or []:
            fn = file.rfilename
            filename = os.path.basename(fn)
            if filename.endswith(".safetensors"):
                has_safetensors = True
            if filename == 'config.json':
                has_config = True
            if filename == 'adapter_config.json':
                configs.append(fn)
            if filename in ["adapter_model.safetensors", "adapter_model.bin"]:
                weights[os.path.dirname(fn)] = fn
            if filename == 'chat_template.jinja':
                templates[os.path.dirname(fn)] = fn
        if has_safetensors and has_config:
            record["safetensors"] = True

        if prev_valid and not force_rescan:
            adapters = prev["adapters"]
        else:
            try:
                adapters = scan_adapters(api, model, configs, templates, weights, work_dir, prev_valid and force_rescan)
            except Exception as e:
                tqdm.write(f"{model.id}: {e}; keeping what was known")
                if prev is not None:
                    seen.add(model.id)
                    out.append(prev)
                continue
        # Matched every run, from the hash: the base gains templates its adapters may have
        # been made with ahead of time.
        for a in adapters:
            a.pop("chat_template_base", None)
            base = base_tmpl.get(a.get("chat_template_sha256"))
            if base:
                a["chat_template_base"] = base
        record["adapters"] = adapters

        cat, matching = categorize(model.tags)
        record["cat"] = cat
        if matching:
            record["cat_tags"] = sorted(matching)
        if prev is not None and {k: v for k, v in prev.items() if k != "updated_at"} == record:
            record["updated_at"] = prev["updated_at"]
        else:
            record["updated_at"] = cur_time.isoformat()
            with open(record_path(model_dir, model.id), "w") as f:
                json.dump(record, f)
            updated = True
        seen.add(model.id)
        out.append(record)

    for repo in prev_loras.keys() - seen:
        os.remove(record_path(model_dir, repo))
        updated = True

    return out, updated

def is_quant(tags):
    for t in tags:
        if t.startswith("base_model:quantized:"):
            return True
    return False

def day(iso):
    """A timestamp as whole days since the Unix epoch: compact, and sorts."""
    return int(datetime.datetime.fromisoformat(iso).timestamp() // 86400)

#: What the index carries of the best adapter; the rest is in the repo's own file.
INDEX_ADAPTER = ("path", "max_rank", "routed_experts", "embed", "whole", "chat_template",
                 "chat_template_base")

def index_adapter(adapter):
    """The best adapter as the index has it. A template that copies the base model's is
    left out wherever it matches, so the index says only that it is a copy; which commit it
    matched stays in the repo's own file."""
    out = {k: adapter[k] for k in INDEX_ADAPTER if k in adapter}
    if "chat_template_base" in out:
        out["chat_template_base"] = True
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--catalog', default='../vllm_untwisted/catalogue/models.yaml', type=Path)
    parser.add_argument('-w', '--work-dir', default='work', type=Path)
    parser.add_argument('--force-rescan', action='store_true')
    args = parser.parse_args()

    cat = []
    with open(args.catalog, "r") as f:
        cat = yaml.safe_load(f)

    updated = False
    index = {}

    for m in cat["models"]:
        model = m["model"]
        modeldir = os.path.join(args.work_dir, "models", model)
        os.makedirs(modeldir, exist_ok=True)
        repos, upd = process_model(modeldir, model, [ f'base_model:{model}' ], args.work_dir, args.force_rescan)
        updated = updated or upd

        model_index = {}
        for r in repos:
            if r.get("adapters"):
                best = r["adapters"][0]
                model_index[r["repo"]] = {
                    "cat": r["cat"],
                    "dl": r["downloads"],
                    "lk": r["likes"],
                    "tr": round(r["trending"], 1),
                    "c": day(r["created_at"]),
                    "m": day(r["last_modified"]),
                    "a": index_adapter(best),
                }
        index[model] = model_index

    prev_index = {}
    indexfile = os.path.join(args.work_dir, "models", "lora_index.json.gz")
    if os.path.isfile(indexfile):
        with gzip.open(indexfile, "rt") as f:
            prev_index = json.load(f)
    if prev_index != index:
        print("index changed")
        data = json.dumps(index, separators=(",", ":")).encode()
        with open(indexfile, "wb") as f:
            f.write(gzip.compress(data, mtime=0))
        updated = True

    exit(0 if updated else 1)

if __name__ == "__main__":
    main()
