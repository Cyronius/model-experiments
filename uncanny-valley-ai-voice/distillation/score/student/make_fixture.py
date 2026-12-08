# Build a tiny seeded student and its torch outputs for one example; the JS runtime must reproduce them. 2026-12-01
import json
import sys

import torch

sys.path.insert(0, ".")
from model import Student
from train import batchify, export

torch.manual_seed(3)
model = Student(d=8, layers=1, heads=2, ff=16, buckets=1024, dir_dim=4).eval()
data = json.load(open("../data/ds-bootstrap.json", encoding="utf8"))["splits"]["val"]
item = min((x for x in data if x["directionClass"] == "emphatic"), key=lambda x: len(x["phone"]))
inputs, _ = batchify([item])
with torch.no_grad():
    outputs = model(**inputs)[0].tolist()
export(model, "../fixtures/tiny-student")
keys = ["phone", "stress", "punct", "wordFirst", "wordLast", "clauseFinal", "sentenceFinal", "prior", "dirTokens", "text", "direction"]
json.dump(dict(example={k: item[k] for k in keys}, outputs=outputs), open("../fixtures/tiny-student.expected.json", "w"))
print(item["text"], len(item["phone"]))
