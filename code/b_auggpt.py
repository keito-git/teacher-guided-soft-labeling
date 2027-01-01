"""Baseline (E2, 2026-12-27, KBS): AugGPT-style paraphrasing of the real training rows with Qwen2.5-7B-Instruct
(the same LLM as one generator of the pool, so no extra model is needed). Each real row is rephrased n_aug times in
one prompt (sampling, temperature 0.9), and every paraphrase keeps the gold label of its source row.
Usage: python code/b_auggpt.py --data data/<name> --regime r25 --n_aug 6 --out ag.csv [--share]
"""
import argparse
import os
import re
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from train_clf import wait_for_gpu  # noqa: E402

GEN = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = """Rephrase the following text in {n} different ways.
Keep its meaning and the emotion it expresses, and vary the wording and sentence structure.
Output one rephrased text per line, numbered 1 to {n}, and nothing else.

Text: {text}"""


def parse(out: str, n: int):
    lines = [re.sub(r"^\s*(\d{1,2}[.):]|\d)\s+", "", l).strip().strip('"') for l in out.splitlines()]
    return [l for l in lines if len(l.split()) >= 3][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="r25")
    ap.add_argument("--n_aug", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("done already", a.out); return
    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    tok = AutoTokenizer.from_pretrained(GEN, padding_side="left")
    wait_for_gpu(a.share, need_gb=24)
    model = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.bfloat16).cuda().eval()
    torch.manual_seed(a.seed)
    texts, labels = list(tr.text), list(tr.label)
    rows = []
    for i in range(0, len(texts), a.bs):
        msgs = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(n=a.n_aug, text=t)}],
                                        tokenize=False, add_generation_prompt=True) for t in texts[i:i + a.bs]]
        enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=60 * a.n_aug, do_sample=True, temperature=0.9, top_p=0.95,
                               pad_token_id=tok.eos_token_id)
        for k, r in enumerate(g):
            for t in parse(tok.decode(r[enc.input_ids.shape[1]:], skip_special_tokens=True), a.n_aug):
                rows.append({"text": t, "label": labels[i + k]})
        print(f"{min(i + a.bs, len(texts))}/{len(texts)} rows, {len(rows)} paraphrases", flush=True)
    df = pd.DataFrame(rows)
    df = df[~df.text.isin(set(tr.text))].drop_duplicates("text")  # no copies of real data
    df.to_csv(a.out, index=False)
    print("saved", a.out, len(df))


if __name__ == "__main__":
    main()
