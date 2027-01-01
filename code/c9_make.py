"""C9 labels: Qwen-only subset of the pool labeled by matched-update teachers (rows of s24 tsteps_mix0.75 whose text is in the one-generator set)."""
import os, sys
import pandas as pd
ds, reg = sys.argv[1:3]
one = f"results/s1/{ds}/gen/uniform_mix0.75.csv" if reg == "low" else f"results/s10/{ds}/{reg}/gen/uniform_mix0.75.csv"
a = pd.read_csv(one); b = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_mix0.75.csv").drop_duplicates("text").set_index("text")
assert a.text.isin(b.index).all(), "missing texts"
out = b.loc[a.text].reset_index()
assert (out.target.values == a.target.values).all()
os.makedirs(f"results/c9/{ds}/{reg}/gen", exist_ok=True)
out.to_csv(f"results/c9/{ds}/{reg}/gen/onegen_tsteps_mix0.75.csv", index=False)
print(ds, reg, len(out))
