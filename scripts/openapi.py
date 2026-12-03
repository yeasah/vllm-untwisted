#!/usr/bin/env python3
"""Print the manager API's OpenAPI schema, which the UI's types are generated from
(`frontend`: `npm run api`). The UI is held to the same contract the CLI is."""

import json
import sys

from vllm_untwisted.api import create_app
from vllm_untwisted.manager import Manager
from vllm_untwisted.store import Store

store = Store(":memory:")
app = create_app(store, Manager(store, fingerprint={}, reap_orphans=False, gpus=[]))
json.dump(app.openapi(), sys.stdout, indent=1)
