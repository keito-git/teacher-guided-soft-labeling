# Teacher-Guided Soft Labeling for Synthetic Emotion Data (SLATE)

Code, generated texts with their SLATE labels, and run-level scores for the paper
"Teacher-Guided Soft Labeling for Reliable Synthetic Data Augmentation in Emotion Classification".

SLATE labels each generated text with `q = 0.25 * e_y + 0.75 * p_T(x)`, where `e_y` is the one-hot intended label
and `p_T` is the mean distribution of three RoBERTa-base teachers trained on the small real set for as many
parameter updates as the student.

## Contents

| Path | Content |
|---|---|
| `code/` | Data preparation, generation, teacher and student training, and the job scripts of all runs |
| `analysis/` | Scripts that compute the paired comparisons reported in the paper |
| `generated/original/<dataset>/<size>/slate.csv` | Generated pool of the original draw with SLATE labels (about 6,000 texts per cell) |
| `generated/redraw/d<1,2>/<dataset>/<size>/slate.csv` | Generated pools and SLATE labels for the two other draws of the small real set |
| `results/all_runs.csv` | Development and test macro-F1 of every run, one row per run directory |
| `results/*.txt` | Outputs of the analyses for the other draws, the label variants, and the class-level recovery |

Datasets are `isear`, `envent` (crowd-enVent), and `goemo_ekman` (GoEmotions mapped to Ekman categories).
Sizes are `r25`, `r50`, and `low` for 25, 50, and 100 real texts per class.
Each label file has the columns `text`, `target` (intended label), and one column `p_<label>` per label.

## Real data

The real corpora are not redistributed. Obtain them from their original sources and place them under `data/raw`
(or set `P11_RAW`):

- GoEmotions: https://github.com/google-research/google-research/tree/master/goemotions (`goemotions_{1,2,3}.csv`)
- crowd-enVent: the release of Troiano et al. (2023) (`crowd-enVent_generation.tsv`)
- ISEAR: a CSV with the columns `text` and `label`

Then run `python code/s0_prepare_data.py data` for the original splits and `python code/e5_split.py 1 2` for the other draws.

## Environment

Python 3.10, PyTorch, and Hugging Face Transformers. Generators are Qwen2.5-7B-Instruct, OLMo-2-1124-7B-Instruct,
and Granite-3.3-8B-Instruct at the revisions given in the Supplementary Material. Job scripts use `P11_ROOT`
(default: the current directory) and analysis scripts use `P11_RUNS` for the run directories.

## License

The code is released under the MIT License. The generated texts follow the licenses of the generators that wrote them.
