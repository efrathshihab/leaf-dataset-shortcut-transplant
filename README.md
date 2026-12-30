# When Merging Datasets Misleads

Code, image lists and model predictions for the paper *When Merging Datasets Misleads: Revealing and Reducing Shortcut Learning in Multi-Crop Leaf Disease Classification with Cross-Dataset Feature Transplant*.

The original images are **not** included. Get them from the sources listed under [Datasets](#datasets).

| Folder | Content |
|---|---|
| `code/` | 18 Jupyter notebooks, in the order they were run |
| `image_lists/` | every leaf image used, with its split, class and duplicate group |
| `predictions/` | predictions of the models for each image |

## Code

The notebooks were run on Kaggle (T4 GPU or CPU). Their inputs are Kaggle datasets made by the earlier notebooks; the first cell of each notebook lists them. Saved outputs were removed because they show images of the original datasets. Where a notebook needs a Hugging Face token (DINOv3 weights are gated), it reads it from a Kaggle secret named `HF_TOKEN`.

| Notebook | What it does | Paper section |
|---|---|---|
| NB01 | Data audit, removal of copies, class map, first split | 3.2, 3.3 |
| NB02 | Grouping of similar photos, 512 x 512 images | 3.3 |
| NB03 | Leaf masks (Grounding DINO, SAM 2.1) | 3.3 |
| NB04 | Frozen features | 3.5, 3.8 |
| NB05 | Label errors, near-duplicate groups, final split | 3.3 |
| NB06, NB06b | Seven baselines, five seeds; statistics | 3.4, 4.1 |
| NB07, NB07b | Dataset shortcuts: source probe, masked input, background swap, attribution maps | 3.5, 4.2 |
| NB08 | Hidden-cell test and transplant, 13 classes; PACS and Office-Home | 3.6, 3.7, 4.3 |
| NB08b | Rice: two-class test and few-shot test | 3.9, 4.6 |
| NB08c | Picture sheets of the rice symptoms in A1 and A2 | 3.2, 4.6 |
| NB08d | Separate rice labels for A1 and A2 (15 classes) | 3.2, 4.4 |
| NB09 | Label mismatch; white outline in A5 | 3.9, 4.7 |
| NB10 | Comparison of the methods; control without the outline | 3.8, 4.4, 4.5, 4.7 |
| NB11c | TC-LEACE; fine-tuned backbone | 3.8, 3.9, 4.7 |
| NB12 | External evaluation, run once | 3.10, 4.8 |
| NB13 | Ablation, sensitivity, cost, calibration, figures | 3.9, 4.9 |

Working names in the code: `nc2` = transplant, `nc2prior` = transplant + prior, `erm` = plain training, `prior` = prior correction, `gdro` = GroupDRO, `tcleace` = TC-LEACE. "LINC" was the working name of the project.

The success criteria of NB10, NB11c and NB12 were written into the code before each experiment. They were not registered publicly.

## Image lists

`train.csv` (5,650), `val.csv` (1,222), `test_internal.csv` (1,220) and `external_test.csv` (7,623) hold one row per image.

| Column | Meaning |
|---|---|
| `dataset_code`, `path_in_original_dataset`, `md5` | how to find the image in the original dataset |
| `label13`, `label15` | class in the 13-class and 15-class version (`label15` is empty for external images) |
| `near_duplicate_group` | similar photos share a group; no group is in two splits |
| `copy_group` | links to the removed copies in `removed_images_with_reason.csv` |
| `excluded_from_training_and_validation` | `True` for the 96 label suspects that were not used in the main experiments |
| `label_suspect` | flagged by the label check (the 15 in the internal test set were kept) |

`removed_images_with_reason.csv` lists the 17,972 files that were not used: augmented copies, near-duplicates, conflicting labels, classes outside the study, or no label. `class_index.csv` gives the class numbers used in the predictions.

PACS and Office-Home come from `flwrlabs/pacs` and `flwrlabs/office-home` on Hugging Face. Their splits are drawn with a fixed seed in the code (see NB10).

## Predictions

Leaf images are identified by the `md5` of the image lists. In the `.npz` files, arrays have one row per training seed.

| File | Content |
|---|---|
| `baselines_internal/*.csv` | seven baselines, validation and internal test, class probabilities `p_0` to `p_12` |
| `baselines_external_logits.npz` | seven baselines on B1 to B5, 13 logits, one array per model and seed |
| `baselines_masked_input.csv`, `baselines_background_swap.csv` | predictions of NB07 |
| `NB08d_...npz`, `NB10_...npz`, `NB11c_...npz` | hidden-cell tests, predicted class |
| `NB12_external_main_test/*.npz` | eleven methods on B1 to B5, log-probabilities of 15 classes, one file per hidden cell |
| `NB12_external_other_settings.npz` | other settings (such as SigLIP 2 features and 13 classes) on B1 to B5, predicted class |
| `NB12_internal_test_nothing_hidden.npz` | models trained without a hidden cell on the internal test, log-probabilities |
| `NB13_ablation_and_sensitivity.npz` | ablation and sensitivity, predicted class |

In the hidden-cell files, keys end in `hid` or `hidden` (hidden images), `va` (validation images) or `other` (the other tomato class). The matching `rows|...` entry gives the positions in the `md5` array. For PACS and Office-Home (`gen|...`) it gives the row in the feature file made by NB04.

```python
import numpy as np
z = np.load('predictions/NB10_method_comparison.npz')
cell = 'tomato_diseased|A5_tomato_AgriVision'
images = z['md5'][z[f'rows|{cell}|hid']]
pred = z[f'leaf15|dinov3l_letterbox|{cell}|nc2|hid']     # seeds x images
print((pred == 11).mean())                               # 11 = tomato_diseased
```

Not included: per-image predictions of NB07b, NB08 and NB08b. NB09 saved scores only, not predictions for each image.

## Datasets

| Code | Dataset | Reference |
|---|---|---|
| A1 | BanglaRiceLeaf | [10.1016/j.dib.2026.113050](https://doi.org/10.1016/j.dib.2026.113050) |
| A2 | Dhan-Shomadhan | Hossain et al., 2023 |
| A3 | Betel leaf disease dataset | [10.1016/j.dib.2025.111564](https://doi.org/10.1016/j.dib.2025.111564) |
| A4 | Tomato leaf dataset | [10.1016/j.dib.2025.111520](https://doi.org/10.1016/j.dib.2025.111520) |
| A5 | Agri-Vision Bangladesh, version 3 | [10.17632/8t6k37ztxc.3](https://doi.org/10.17632/8t6k37ztxc.3) |
| B1 | Rice leaf bacterial and fungal disease dataset | [10.17632/hx6f852hw4.2](https://doi.org/10.17632/hx6f852hw4.2) |
| B2 | RiceLeafBD | [10.17632/kx9rx8p2mz.1](https://doi.org/10.17632/kx9rx8p2mz.1) |
| B3 | PriBeL | [10.1016/j.dib.2025.111674](https://doi.org/10.1016/j.dib.2025.111674) |
| B4 | Tomato leaf images, Brahmanbaria | [10.1016/j.dib.2025.111327](https://doi.org/10.1016/j.dib.2025.111327) |
| B5 | Leaf freshness and disease dataset | [10.1016/j.dib.2024.110775](https://doi.org/10.1016/j.dib.2024.110775) |

A1 to A5 were used for training, validation and the internal test. B1 to B5 were used only for external testing.
