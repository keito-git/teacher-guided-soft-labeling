"""s25: crowd-enVent reader set (2026-12-23, external review 3). Texts of the validation study (5 readers each) that are
not in any small training set (train_low contains r25 and r50) and not in dev. Keeps the writer (prompted) label, the
reader vote distribution, and the reader plurality label (ties flagged).
Writes data/envent_reader/reader.csv (text, writer, reader, tie, v_<label>)."""
import os

import numpy as np
import pandas as pd

v = pd.read_csv("data/raw_envent/crowd-enVent_validation.tsv", sep="\t")
g = pd.read_csv("data/raw_envent/crowd-enVent_generation.tsv", sep="\t")
labels = sorted(pd.read_csv("data/envent/train_r25.csv").label.unique())
excl = set(pd.read_csv("data/envent/train_low.csv").text) | set(pd.read_csv("data/envent/dev.csv").text)
txt = g.drop_duplicates("text_id").set_index("text_id").generated_text
rows = []
for tid, d in v.groupby("text_id"):
    t = txt.get(tid)
    if not isinstance(t, str) or t in excl:
        continue
    c = d.emotion.value_counts().reindex(labels).fillna(0).to_numpy()
    top = np.flatnonzero(c == c.max())
    r = {"text": t, "writer": d.original_emotion.iloc[0], "reader": labels[top[0]], "tie": int(len(top) > 1)}
    r.update({f"v_{l}": c[i] / c.sum() for i, l in enumerate(labels)})
    rows.append(r)
o = pd.DataFrame(rows)
assert set(o.writer) <= set(labels)
os.makedirs("data/envent_reader", exist_ok=True)
o.to_csv("data/envent_reader/reader.csv", index=False)
print("reader set", len(o), "ties", int(o.tie.sum()), "reader==writer", round(float((o.reader == o.writer).mean()), 3),
      "in test", int(o.text.isin(set(pd.read_csv("data/envent/test.csv").text)).sum()))
