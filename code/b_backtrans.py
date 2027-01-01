"""Baseline: back-translation (English -> German -> English) of the real training rows with
Qwen2.5-7B-Instruct (the same LLM as the generator, so no extra model download is needed).
Each real row gets n_aug paraphrases (sampling, temperature 0.7) that keep its gold label.
Usage: python code/b_backtrans.py --data data/<name> --regime low --n_aug 3 --out bt.csv [--share]
"""
import argparse
import os
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from train_clf import wait_for_gpu  # noqa: E402

GEN = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = "Translate the following text into {lang}. Output only the translation.\n\n{text}"


def translate(model, tok, texts, lang, bs, sample):
    out = []
    for i in range(0, len(texts), bs):
        msgs = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(lang=lang, text=t)}],
                                        tokenize=False, add_generation_prompt=True) for t in texts[i:i + bs]]
        enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=160, do_sample=sample, temperature=0.7 if sample else None,
                               top_p=0.95 if sample else None, pad_token_id=tok.eos_token_id)
        out += [tok.decode(r[enc.input_ids.shape[1]:], skip_special_tokens=True).strip() for r in g]
        print(f"{lang}: {i + bs}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="low")
    ap.add_argument("--n_aug", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("done already", a.out); return
    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    tok = AutoTokenizer.from_pretrained(GEN, padding_side="left")
    wait_for_gpu(a.share)
    model = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.bfloat16).cuda().eval()
    torch.manual_seed(a.seed)
    src = list(tr.text) * a.n_aug
    lab = list(tr.label) * a.n_aug
    de = translate(model, tok, src, "German", a.bs, sample=True)
    en = translate(model, tok, de, "English", a.bs, sample=False)
    df = pd.DataFrame({"text": en, "label": lab})
    df = df[df.text.str.split().str.len() >= 3]
    df = df[~df.text.isin(set(tr.text))].drop_duplicates("text")
    df.to_csv(a.out, index=False)
    print("saved", a.out, len(df))


if __name__ == "__main__":
    main()
