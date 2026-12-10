import re
import os
import json
import yaml
import datetime
import glob
import time
import argparse
from pathlib import Path
from huggingface_hub import HfApi
from tqdm import tqdm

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

    "coding": {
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
        ],
        "priority": 4.5,
    },
    
    "work": {
        "match": [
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
        "priority": 4,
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
    adapter["max_rank"] = config.get("r")
    targets = config.get("target_modules") or []
    targets = [targets] if isinstance(targets, str) else list(targets)
    targets += list(config.get("target_parameters") or [])
    adapter["routed_experts"] = any(_ROUTED.search(str(t)) for t in targets)
    adapter["embed"] = any(_EMBEDDINGS.search(str(t)) for t in targets)

def process_model(model_dir, model_name, prev, filter, work_dir, exclude=None):
    api = HfApi()
    models = api.list_models(filter=filter, full=True, gated=False)
    out = []
    if not exclude:
        exclude = []
    exclude += [ "ninfer", "strata", "gr8", "mlx", "sili-vertical" ]

    prev_loras = {}
    for p in prev:
        prev_loras[p["sha"]] = p

    cur_time = datetime.datetime.now().astimezone()
    seen = {}
    
    for model in tqdm(list(models), desc=model_name):
        if any(ex in model.tags for ex in exclude):
            continue
        prev_valid = False
        if model.sha in prev_loras:
            last_mod = datetime.datetime.fromisoformat(prev_loras[model.sha]["last_modified"])        
            if model.last_modified and model.last_modified <= last_mod:
                prev_valid = True

        record = {
            "sha": model.sha,
            "last_modified": model.last_modified.isoformat(),
            "updated_at": cur_time.isoformat(),
            "repo": model.id,
            "created_at": model.created_at.isoformat(),
            "downloads": model.downloads,
            "likes": model.likes,
            "trending": model.trending_score,
            "tags": model.tags,
            "adapters": []
        }
        adapters = {}
        templates = {}
        has_safetensors = False
        has_config = False
        if model.siblings:
            for file in model.siblings:
                fn = file.rfilename
                filename = os.path.basename(fn)
                dirname = os.path.dirname(fn)
                if filename.endswith(".safetensors"):
                    has_safetensors = True
                if filename == 'config.json':
                    has_config = True
                if not prev_valid:
                    if filename == 'adapter_config.json':
                        adapters[dirname] = { "path": fn }
                        afile = api.hf_hub_download(repo_id=model.id, filename=filename, subfolder=dirname, cache_dir=os.path.join(work_dir, 'adapter_cache'))
                        with open(afile, "r") as ac:
                            parse_adapter_config(json.load(ac), adapters[dirname])
                    if filename == 'chat_template.jinja':
                        templates[dirname] = fn
        if has_safetensors and has_config:
            record["merged"] = True

        if prev_valid:
            record["updated_at"] = prev_loras[model.sha]["updated_at"]
            record["adapters"] = prev_loras[model.sha]["adapters"]
        else:
            for p,a in adapters.items():
                if p in templates:
                    a["chat_template"] = templates[p]
                record["adapters"].append(a)

        cat, matching = categorize(model.tags)
        record["cat"] = cat
        if matching:
            record["cat_tags"] = sorted(matching)
        out.append(record)

    return out

def is_quant(tags):
    for t in tags:
        if t.startswith("base_model:quantized:"):
            return True
    return False

def best_adapter(adapters):
    min_len = None
    best = None
    for a in adapters:
        if min_len is None or min_len > len(a["path"]):
            min_len = len(a["path"])
            best = a
    return best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--catalog', default='../vllm_untwisted/catalogue/models.yaml', type=Path)
    parser.add_argument('-w', '--work-dir', default='work', type=Path)
    args = parser.parse_args()    

    cat = []
    with open(args.catalog, "r") as f:
        cat = yaml.safe_load(f)

    updated = False
    types = [ "loras", "quants", "merged", "other" ]
    index = {}
    
    for m in cat["models"]:
        model = m["model"]
        prev = []
        prev_by_type = {}
        modeldir = os.path.join(args.work_dir, "models", model)
        os.makedirs(modeldir, exist_ok=True)
        for mtype in types:
            name = os.path.join(modeldir, f"{mtype}.json")
            if os.path.isfile(name):
                with open(name, "r") as f:
                    prev_by_type[mtype] = json.load(f).get("repos", [])
                    prev += prev_by_type[mtype]

        repos = process_model(modeldir, model, prev, [ f'base_model:{model}' ], args.work_dir)

        model_index = {}
        post_by_type = {}
        for t in types:
            post_by_type[t] = []
        for r in repos:
            if r.get("adapters"):
                if r["likes"] + r["trending"] + r["downloads"] > 0:# and r["cat"] != "other":
                    model_index[r["repo"]] = { "cat": r["cat"], "dl": r["downloads"], "lk": r["likes"], "tr": f"{r["trending"]:.1f}", "a": best_adapter(r["adapters"]) }
                post_by_type["loras"].append(r)
            elif is_quant(r.get("tags")):
                post_by_type["quants"].append(r)
            elif r.get("merged"):
                post_by_type["merged"].append(r)
            else:
                post_by_type["other"].append(r)

        for t in types:
            r = post_by_type[t]
            if t in prev_by_type and r == prev_by_type[t]:
                continue
            with open(os.path.join(modeldir, f"{t}.json"), "w") as f:
                json.dump({ "model": model, "repos": r, "updated_at": datetime.datetime.now().isoformat() }, f)
            print(f"{model} {t} updated")
            updated = True
        index[model] = model_index

    prev_index = {}
    indexfile = os.path.join(args.work_dir, "models", "lora_index.json")
    if os.path.isfile(indexfile):
        with open(indexfile, "r") as f:
            prev_index = json.load(f)
    if prev_index != index:
        print("index changed")
        with open(indexfile, "w") as f:
            json.dump(index, f)
            updated = True

    exit(0 if updated else 1)

if __name__ == "__main__":
    main()
