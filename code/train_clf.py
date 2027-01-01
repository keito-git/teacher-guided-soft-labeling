"""Shared classifier trainer for P11.

Trains a sequence classifier on real data plus optional added data. Added rows may carry soft targets
(columns p_<label>) or a hard label. The checkpoint with the best dev macro-F1 is used for test.
Yields the GPU: before each epoch it waits while other processes run and free memory is below MIN_FREE_GB.

Usage:
  python code/train_clf.py --data data/<name> --regime full|low --seed 0 --out results/<run>
         [--add added.csv] [--model FacebookAI/roberta-base] [--epochs 4] [--soft_real teacher_probs.npy]
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def other_gpu_procs() -> int:
    """Number of GPU compute processes that are not this process."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return sum(1 for p in out if p.strip() and int(p) != os.getpid())


MIN_FREE_GB = float(os.environ.get("P11_MIN_FREE_GB", 24))  # PI 2026-12-02: 24 GB; PI 2026-12-23: 12 GB via env


def free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return float(out[0]) / 1024


def wait_for_gpu(share: bool, need_gb: float = 0.0) -> None:
    """Wait until, after this job adds need_gb, at least MIN_FREE_GB stays free for other projects
    (PI 2026-12-12: do not disturb other projects or cause OOM). need_gb = 0 for re-checks of a loaded job."""
    while not share and other_gpu_procs() > 0 and free_gb() < MIN_FREE_GB + need_gb:
        print("other GPU jobs present and free memory < %d GB; waiting" % (MIN_FREE_GB + need_gb), flush=True)
        time.sleep(300)


def encode(tok, texts, max_len):
    return tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")


@torch.no_grad()
def predict(model, tok, texts, max_len, bs=128):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = encode(tok, texts[i:i + bs], max_len).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--add", default=None)
    ap.add_argument("--soft_real", default=None, help="npy of teacher probs for real train rows")
    ap.add_argument("--model", default="FacebookAI/roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--share", action="store_true", help="do not wait for other GPU jobs")
    ap.add_argument("--save_probs", action="store_true")
    ap.add_argument("--predict_csv", default=None, help="extra CSV (column text) to score with the best checkpoint")
    ap.add_argument("--add_weight", type=float, default=1.0, help="loss weight of added rows (real rows = 1)")
    ap.add_argument("--mix", choices=["none", "smote", "mixup"], default="none",
                    help="hidden-state augmentation baseline (RoBERTa only): smote = same-class interpolation "
                         "of the <s> representation; mixup = any pair, targets mixed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/result.json"):
        print("done already", a.out); return

    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    dev = pd.read_csv(f"{a.data}/dev.csv")
    te = pd.read_csv(f"{a.data}/test.csv")
    labels = sorted(pd.read_csv(f"{a.data}/train_full.csv").label.unique())
    L = len(labels)
    idx = {l: i for i, l in enumerate(labels)}

    texts = list(tr.text)
    targets = np.eye(L, dtype=np.float32)[[idx[l] for l in tr.label]]
    if a.soft_real:
        targets = np.load(a.soft_real).astype(np.float32)
    if a.add:
        ad = pd.read_csv(a.add)
        pcols = [f"p_{l}" for l in labels]
        if all(c in ad for c in pcols):
            at = ad[pcols].to_numpy(np.float32)
            at = at / at.sum(1, keepdims=True)
        else:
            at = np.eye(L, dtype=np.float32)[[idx[l] for l in ad.label]]
        texts += list(ad.text)
        targets = np.concatenate([targets, at])
    wts = np.ones(len(texts), np.float32)
    if a.add:
        wts[len(tr):] = a.add_weight

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    wait_for_gpu(a.share, need_gb=6)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=L).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(texts) / a.bs))
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    y_dev = np.array([idx[l] for l in dev.label])
    best, hist = (-1.0, None), []
    T = torch.tensor(targets)
    W = torch.tensor(wts)
    for ep in range(a.epochs):
        wait_for_gpu(a.share)
        model.train()
        perm = np.random.permutation(len(texts))
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            b = encode(tok, [texts[k] for k in j], a.max_len).to("cuda")
            t = T[j].cuda()
            if a.mix == "none":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**b).logits.float()
                w = W[j].cuda()
                loss = (-(t * F.log_softmax(logits, -1)).sum(-1) * w).sum() / w.sum()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model.roberta(**b).last_hidden_state
                    logits = model.classifier(h).float()
                    n = len(j)
                    if a.mix == "smote":  # partner of the same (argmax) class, uniform lambda
                        c = t.argmax(1)
                        partner = torch.arange(n, device="cuda")
                        for k in range(n):
                            same = (c == c[k]).nonzero().flatten()
                            partner[k] = same[torch.randint(len(same), (1,)).item()]
                        lam = torch.rand(n, device="cuda")
                    else:  # mixup with Beta(0.4, 0.4)
                        partner = torch.randperm(n, device="cuda")
                        lam = torch.distributions.Beta(0.4, 0.4).sample((n,)).cuda()
                    hm = lam[:, None, None] * h + (1 - lam[:, None, None]) * h[partner]
                    logits_m = model.classifier(hm).float()
                tm = lam[:, None] * t + (1 - lam[:, None]) * t[partner]
                loss = -(t * F.log_softmax(logits, -1)).sum(-1).mean() \
                       - (tm * F.log_softmax(logits_m, -1)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        pd_dev = predict(model, tok, list(dev.text), a.max_len)
        f1 = f1_score(y_dev, pd_dev.argmax(1), average="macro")
        hist.append({"epoch": ep, "dev_macro_f1": f1})
        print(json.dumps(hist[-1]), flush=True)
        if f1 > best[0]:
            best = (f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, pd_dev)
    model.load_state_dict(best[1])
    p_te = predict(model, tok, list(te.text), a.max_len)
    y_te = np.array([idx[l] for l in te.label])
    res = {"args": vars(a), "labels": labels, "n_train": len(texts), "dev_macro_f1": best[0],
           "test_macro_f1": f1_score(y_te, p_te.argmax(1), average="macro"),
           "test_acc": accuracy_score(y_te, p_te.argmax(1)), "history": hist}
    np.save(f"{a.out}/p_dev.npy", best[2]); np.save(f"{a.out}/p_test.npy", p_te)
    if a.save_probs:  # probabilities on the real training rows, for teacher building
        np.save(f"{a.out}/p_train.npy", predict(model, tok, list(tr.text), a.max_len))
    if a.predict_csv:  # used to give soft teacher labels to generated texts
        ex = pd.read_csv(a.predict_csv)
        np.save(f"{a.out}/p_extra.npy", predict(model, tok, list(ex.text.astype(str)), a.max_len))
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
    print("RESULT", a.out, round(res["dev_macro_f1"], 4), round(res["test_macro_f1"], 4))


if __name__ == "__main__":
    main()
