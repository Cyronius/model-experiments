# Dump torch outputs for a few dataset examples so the JS runtime can be checked against them. 2026-12-01
import json
import sys

import torch

sys.path.insert(0, ".")
from model import build
from train import batchify

weights, data, out = sys.argv[1:4]
meta = json.load(open(weights + ".json"))
model = build(next(k for k, v in __import__("model").CONFIGS.items() if v == meta["config"]))
blob = torch.from_numpy(__import__("numpy").fromfile(weights + ".bin", dtype="<f4"))
model.load_state_dict({k: blob[t["offset"]: t["offset"] + __import__("math").prod(t["shape"])].view(*t["shape"]) for k, t in meta["tensors"].items()})
model.eval()
items = json.load(open(data, encoding="utf8"))["splits"]["val"][:4]
result = []
for item in items:
    inputs, _ = batchify([item])
    with torch.no_grad():
        result.append(dict(id=item["id"], outputs=model(**inputs)[0].tolist()))
json.dump(result, open(out, "w"))
