"""Stage 1: generate texts with Qwen2.5-7B-Instruct.

Modes
  boundary : for each confused pair (a, b) and each direction, write texts whose main emotion is a
             but which share surface features with b; the cue for a is stated directly (P10).
  uniform  : for each class, write texts expressing that class (ZeroGen/AugGPT-style control).
Each prompt shows few-shot real training examples drawn from the chosen regime only.
Output CSV columns: text, target, other, mode, prompt_id.
Usage: python code/s1_generate.py --data data/<name> --regime low --mode boundary --pairs pairs.json
       --per_prompt 5 --n_prompts 40 --out gen.csv [--share] [--gen <HF id>]
"""
import argparse
import os
import random
import re
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from train_clf import wait_for_gpu  # noqa: E402

GEN = "Qwen/Qwen2.5-7B-Instruct"

BOUNDARY = """Here are real examples of short texts labeled "{a}":
{ex_a}
Here are real examples of short texts labeled "{b}":
{ex_b}
Write {n} new, different texts in the same style and length as the examples.
Each text must have "{a}" as its main emotion, but it should share topic or wording with the "{b}" examples, so that the two emotions are easy to confuse.
State the cue that makes the emotion "{a}" directly in the text. Do not use the word "{a}" or "{b}".
Output one text per line, numbered 1 to {n}, and nothing else."""

UNIFORM = """Here are real examples of short texts labeled "{a}":
{ex_a}
Write {n} new, different texts in the same style and length as the examples, each with "{a}" as its main emotion.
Do not use the word "{a}".
Output one text per line, numbered 1 to {n}, and nothing else."""


def fmt(rows):
    return "\n".join(f"- {t}" for t in rows)


def parse(out: str, n: int):
    lines = [re.sub(r"^\s*(\d{1,2}[.):]|\d)\s+", "", l).strip().strip('"') for l in out.splitlines()]
    return [l for l in lines if len(l.split()) >= 3][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="low")
    ap.add_argument("--mode", choices=["boundary", "uniform"], default="boundary")
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--per_prompt", type=int, default=5)
    ap.add_argument("--n_prompts", type=int, default=40, help="prompts per direction (boundary) or class")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--gen", default=GEN, help="HF id of the generator LLM")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("done already", a.out); return
    rng = random.Random(a.seed)
    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    pool = {l: list(g.text) for l, g in tr.groupby("label")}

    jobs = []  # (prompt, target, other)
    if a.mode == "boundary":
        import json
        for p in json.load(open(a.pairs)):
            for x, y in ((p["a"], p["b"]), (p["b"], p["a"])):
                for _ in range(a.n_prompts):
                    jobs.append((BOUNDARY.format(a=x, b=y, n=a.per_prompt,
                                                 ex_a=fmt(rng.sample(pool[x], a.shots)),
                                                 ex_b=fmt(rng.sample(pool[y], a.shots))), x, y))
    else:
        for x in pool:
            for _ in range(a.n_prompts):
                jobs.append((UNIFORM.format(a=x, n=a.per_prompt, ex_a=fmt(rng.sample(pool[x], a.shots))), x, ""))

    tok = AutoTokenizer.from_pretrained(a.gen, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    wait_for_gpu(a.share, need_gb=24)
    model = AutoModelForCausalLM.from_pretrained(a.gen, torch_dtype=torch.bfloat16).cuda().eval()
    torch.manual_seed(a.seed)
    rows = []
    for i in range(0, len(jobs), a.bs):
        batch = jobs[i:i + a.bs]
        msgs = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True) for p, _, _ in batch]
        enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60 * a.per_prompt, do_sample=True,
                                 temperature=a.temperature, top_p=0.95, pad_token_id=tok.eos_token_id)
        for k, (p, x, y) in enumerate(batch):
            txt = tok.decode(out[k, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for t in parse(txt, a.per_prompt):
                rows.append({"text": t, "target": x, "other": y, "mode": a.mode, "prompt_id": i + k})
        print(f"{i + len(batch)}/{len(jobs)} prompts, {len(rows)} texts", flush=True)
    df = pd.DataFrame(rows)
    df = df[~df.text.isin(set(tr.text))].drop_duplicates("text")  # no copies of real data
    df.to_csv(a.out, index=False)
    print("saved", a.out, len(df))


if __name__ == "__main__":
    main()
