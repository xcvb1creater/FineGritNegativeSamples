# FineGrit-4Neg

A 1,000-image / 5,000-text test set for probing whether CLIP does **fine-grained**
image–text matching, built from the COCO 5k test split in `../coco5k_test`.

Every image comes with exactly five texts: one human positive caption and one
negative from each of four construction strategies, so an error can be attributed
to the *kind* of mismatch instead of being averaged away.

## Layout

```
images/                 1,000 jpg (COCO val2014 originals, file names preserved)
dataset.jsonl           5,000 rows: 1 positive + 4 negatives per image
dataset.csv             same rows, comma separated, Excel friendly
positives.jsonl         1,000 rows (label = 1)
negatives.jsonl         4,000 rows (label = 0)
audit_sample.csv        200 rows (50 per negative class) with an empty `is_valid` column
stats.json              score distributions per class
config.json             seed, model, every threshold used
REPORT.md               generated report incl. the CLIP self-check numbers
eval_results.json       CLIP accuracies (5-way, per-class 2AFC, R@K)
artifacts/              cached CLIP embeddings + pool index (re-use on re-runs)
```

## The four negative classes

For image `i` with positive caption `p_i`:

| `neg_type` | How it was built | What it probes |
|---|---|---|
| `random` | a caption from a random other image, content-word Jaccard < 0.20 with `p_i` | basic matching ability (control) |
| `nn_image` | `p` of the **CLIP-nearest image** `j` (image–image cosine in `[0.60, 0.95)`), taking the caption of `j` that scores highest against `i` | your original hypothesis: "use image2's caption as image1's hard negative" |
| `score_hard` | the single highest-scoring caption among all 25,010 pool captions from other images that passes every filter | worst case within CLIP's own scoring space |
| `min_edit` | one-attribute template edit of `p_i` (colour / count / verb / adjective / concrete object / spatial relation), where the new word never appears in the image's other captions | attribution: which kind of edit CLIP is blind to |

Filters applied to every negative before it is accepted:

1. not from the same image;
2. source image not a near duplicate (image cosine ≥ 0.95) of the target image;
3. not a paraphrase of any of the target image's captions (text cosine < 0.92);
4. content-word Jaccard < 0.85 with the positive;
5. **false-negative guard**: `s(own image, caption) - s(i, caption) >= 0.01` — the
   caption must fit its own source image clearly better than the target image.

Rows that could only be filled after relaxing a rule carry `flags` values
(`weak`, `risk_fn`, `fallback`) so they can be excluded in a sensitivity analysis.
96 of the 4,000 negatives are `risk_fn` (2.4%), 134 are `weak`.

## Fields (`dataset.jsonl`)

| field | meaning |
|---|---|
| `sample_id` | `{cocoid}_{neg_type}` |
| `image_id` | COCO image id |
| `image_path` | path relative to this folder |
| `text` | caption text |
| `label` | 1 = positive, 0 = negative |
| `neg_type` | `positive` / `random` / `nn_image` / `score_hard` / `min_edit` |
| `source_cocoid` | image the caption originally describes |
| `source_sentid` | original Karpathy sentence id |
| `s_img_text` | CLIP image–text cosine |
| `delta_pos` | positive score − this score (larger = easier) |
| `rank_i2t` | this caption's rank among all 25,010 pool captions for this image |
| `jaccard_pos` | content-word Jaccard with the positive |
| `s_img_img` | only `nn_image`: cosine between the two *images* |
| `fn_margin` | `s(own image, caption) - s(this image, caption)`; larger = safer negative, empty for positives and `min_edit` |
| `flags` | `weak`, `risk_fn`, or the edit rule (`object:cat->horse`) |

## Building it

```bash
# one-time: ftfy into the GPU venv
D:\Develop\pycharm\pyNewProject01\.venv\Scripts\python.exe -m pip install --no-cache-dir ftfy -i https://pypi.tuna.tsinghua.edu.cn/simple

python scripts/build_negatives.py --num-images 1000 --out finegrit_neg --force
python scripts/evaluate_negatives.py --out finegrit_neg
python scripts/verify_negatives.py --out finegrit_neg
```

CLIP weights live in `../CLIP-main/weights/ViT-B-32.pt` (E: drive, ~338 MB,
downloaded once from the official Azure CDN). The build is deterministic:
`seed=42` reproduces `dataset.jsonl` byte for byte.

## Reading it

```python
import json, pandas as pd

df = pd.DataFrame([json.loads(l) for l in open("finegrit_neg/dataset.jsonl", encoding="utf-8")])
by_image = df.groupby("image_id")

# 5-way accuracy: does the positive beat all four negatives?
pos = df[df.label == 1].set_index("image_id")["s_img_text"]
neg_max = df[df.label == 0].groupby("image_id")["s_img_text"].max()
acc5 = (pos > neg_max).mean()

# per-class 2AFC
for c in ["random", "nn_image", "score_hard", "min_edit"]:
    neg = df[df.neg_type == c].set_index("image_id")["s_img_text"]
    print(c, (pos > neg).mean())
```

## What CLIP ViT-B/32 does on it

| metric | value | chance |
|---|---|---|
| 5-way (positive beats all four) | 31.00% | 20% |
| positive vs `random` (2AFC) | 99.80% | 50% |
| positive vs `nn_image` (2AFC) | 65.70% | 50% |
| positive vs `score_hard` (2AFC) | 34.40% | 50% |
| positive vs `min_edit` (2AFC) | 91.10% | 50% |
| i2t R@1 over all 25,010 captions | 7.90% | - |

Random negatives are almost free, the nearest-image caption and the hardest
caption are not. With all four present CLIP picks the positive only 31% of the
time, and on `score_hard` it prefers the wrong caption 66% of the time — the
fine-grained error is systematic, not one unlucky caption style.

## Known limitations

- **Mined, not human-verified.** There is no multimodal judge on this machine
  (no VLM weights, HuggingFace unreachable), so false negatives are controlled by
  the lexical + score guard above, not by reading the image. `audit_sample.csv`
  exists for that: fill `is_valid` and drop the rows marked invalid.
- **Self-adversarial selection.** `score_hard` and `nn_image` are mined with the
  same ViT-B/32 that is later evaluated, so they are hardest for this model.
  Evaluating a different backbone (B/16, L/14, SigLIP) is the honest comparison.
- **`nn_image` still leaks near-scenes.** Two photos of the same person/scene can
  sit just below the 0.95 duplicate threshold, so the other caption may describe
  both images. The 0.01 margin filter removes the obvious cases, but the residual
  risk is why `audit_sample.csv` matters: e.g. image 129706 (a person in a black
  top hat and tie) pairs with "a young person wearing a black hat, black shirt and
  a garish tie", which is arguably a valid caption for both photos. Read the audit
  sheet before publishing a failure rate.
- **`min_edit` fallback.** 76 / 1,000 min_edit rows had no applicable template and
  fell back to the second-hardest caption from another image (`flags` contains
  `fallback`). Exclude them for a strict attribution analysis. Object swaps can
  also produce grammatical but semantically odd sentences ("a passenger horse
  stopped at a station").
- **`nn_image` vs `score_hard`** never picked the same caption (0.0% overlap), which
  means image-space and text-space "hardest" are genuinely different notions.
- **CLIP may have seen COCO during pretraining**; these numbers are descriptive,
  not a contamination-free zero-shot claim.
- COCO images keep their original Flickr licences — redistribute ids and
  annotations, not the images.
