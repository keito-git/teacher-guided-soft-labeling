"""Stage 3 labels: zero-shot label distribution from Qwen2.5-7B-Instruct for generated texts.

The prompt lists the label set and asks for one label; the distribution is the softmax over the
next-token logits of each label's first token (labels must start with distinct tokens).
Output: the input CSV plus p_<label> columns (same format as s1_label.py soft).
Usage: python code/s3_llm_label.py --data data/<name> --gen gen.csv --out gen_llm.csv [--share]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from train_clf import wait_for_gpu  # noqa: E402

GEN = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = ("Which emotion does the writer of this text feel most? Choose one of: {labels}.\n\n"
          "Text: {text}\n\nAnswer with the emotion word only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("done already", a.out); return
    labels = sorted(pd.read_csv(f"{a.data}/train_full.csv").label.unique())
    g = pd.read_csv(a.gen)
    tok = AutoTokenizer.from_pretrained(GEN, padding_side="left")
    first = [tok.encode(l, add_special_tokens=False)[0] for l in labels]
    assert len(set(first)) == len(labels), "labels share a first token"
    wait_for_gpu(a.share)
    model = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.bfloat16).cuda().eval()
    P = []
    for i in range(0, len(g), a.bs):
        msgs = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(labels=", ".join(labels), text=t)}],
                                        tokenize=False, add_generation_prompt=True) for t in g.text[i:i + a.bs]]
        enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        P.append(torch.softmax(logits[:, first], -1).cpu().numpy())
        print(f"{i + a.bs}/{len(g)}", flush=True)
    P = np.concatenate(P)
    for k, l in enumerate(labels):
        g[f"p_{l}"] = P[:, k]
    g.to_csv(a.out, index=False)
    print("saved", a.out, len(g), "llm argmax = target:",
          round(float((np.array(labels)[P.argmax(1)] == g.target).mean()), 3))


if __name__ == "__main__":
    main()
