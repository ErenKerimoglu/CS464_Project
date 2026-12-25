# ruff: noqa: E402, E501
"""Assemble the final report PDF from report/sections/ and report/final/*_contribution.md.

The section files are the source of the text. This script puts them in the course's outline, replaces file references
by numbered tables, figures and sections, and prints the result with headless Chrome in the layout of the progress
report. Every text replacement must match exactly once, so an edited section fails loudly instead of being garbled.

Usage:  pip install markdown pypdf pillow ; python report/final_report/build_report.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import markdown
from PIL import Image
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
sys.path.insert(0, str(REPORT / "progress_report"))
import build_pdf as bp  # noqa: E402

OUT = REPORT / "final" / "CS464_Group10_Final_Report.pdf"
FIG = "../../results/figures"


def edit(text: str, *pairs: tuple[str, str]) -> str:
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"expected exactly one match, found {text.count(old)}: {old[:90]!r}")
        text = text.replace(old, new)
    return text


def load(name: str, *pairs: tuple[str, str], folder: str = "sections") -> dict[str, str]:
    """Return {'': intro, heading: text} of a section file, without comments, repo links and issue numbers."""
    text = (REPORT / folder / f"{name}.md").read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->\s*", "", text, flags=re.S)
    text = re.sub(r"[ \n]*(?:·\s*)?!?\[[^\]]+\]\((?:\.\./|CS464_)[^)]*\)(?:\s*·)?", "", text)
    text = re.sub(r"\s*\((?:#\d+(?:, )?)+\)", "", text)
    text = edit(text, *pairs)
    parts = re.split(r"^##+ (.+)\n", text, flags=re.M)
    out = {"": re.sub(r"^# .+\n", "", parts[0], flags=re.M).strip()}
    out.update({h.strip(): b.strip() for h, b in zip(parts[1::2], parts[2::2], strict=True)})
    return out


def sub(section: dict[str, str], *headings: str) -> str:
    """Join subsections as unnumbered #### blocks."""
    return "\n\n".join(f"#### {h}\n\n{section[h]}" for h in headings)


# ---------------------------------------------------------------- sections, with file references turned into numbers
abstract = load("abstract", ("ConvNeXt-Tiny", "ConvNeXt-T"))[""]
intro = load("introduction", ("(Section 1.1)", "(<<related>>)"), ("Section 1.1 reviews", "<<related>> reviews"),
             ("ConvNeXt-Tiny and ViT-S/16) and", "ConvNeXt-T and ViT-S/16) and"))[""]
related = load("related_work", ("(Section 2)", "(<<dataset>>)"))
data = load(
    "dataset",
    (" (`results/figures/eda/samples_grid.png`)", " (<<samples>>)"),
    (" (`results/figures/eda/class_counts.png`)", ""),
    ("(Table 1)", "(<<classes>>)"),
    ("*Table 1: Classes, original counts, and the frozen split `split_v1` after deduplication.*",
     "@T classes | Classes, original counts, and the frozen split after deduplication."),
    ("but the labels differ. These are", "but the labels differ (<<dup>>). These are"),
    ("\n(`results/figures/eda/samples_grid_crop180.png`, `crop_worst_cases.png`)", " (<<samples>>)"),
    (" (see the classical\nsection for their features)", " (<<classical>>)"),
    ("see the E1 section", "<<e1>>"),
    ("For the data-efficiency experiment (E3), each", "For the data-efficiency experiment, each"),
    ("same `rotate_batch` function implements", "same function implements"),
    (" (`docs/RUNS.md`)", ""), (" (`docs/KAGGLE_DATASET.md`)", ""), (" (`data/splits/removed_v1.csv`)", ""),
    (" (`data/splits/band_stats_v1.json`)", ""),
)
SAMPLES = (f"@F samples | {FIG}/eda/samples_grid_crop180.png | Example galaxies of each class (rows), shown as the central "
           "180 × 180 pixel crop that every model receives. Class abbreviations are listed in <<classes>>. | 72")
def duplicate_figure() -> None:
    """Rearrange the four pairs of the EDA figure as 2 x 2 and drop its title."""
    im = Image.open(HERE / FIG / "eda/duplicate_pairs.png").convert("RGB")
    top, step = 52, (im.height - 52) // 4
    out = Image.new("RGB", (2 * im.width, 2 * step), "white")
    for i in range(4):
        out.paste(im.crop((0, top + i * step, im.width, top + (i + 1) * step)), ((i % 2) * im.width, (i // 2) * step))
    (HERE / "figures").mkdir(exist_ok=True)
    out.save(HERE / "figures/duplicate_pairs_2x2.png")


duplicate_figure()
DUP = ("@F dup | figures/duplicate_pairs_2x2.png | Four of the 59 duplicate pairs: identical images with different "
       "labels. | 62")
data["Data"] = data["Data"].replace("@T classes", SAMPLES + "\n\n@T classes")
data["Deduplication"] += "\n\n" + DUP

env = load("coding_environment", ("| purpose | libraries |", "@T software | Software used in the project.\n\n| purpose | libraries |"),
           ("| work | hardware |", "@T hardware | Hardware used for each part of the work.\n\n| work | hardware |"),
           ("escnn 1.0.11", "escnn 1.0.11 (Cesa et al. 2022)"),
           ("timm for the", "timm (Wightman 2019) for the"),
           ("scikit-learn (PCA,", "scikit-learn (Pedregosa et al. 2011; PCA,"),
           ("PyTorch (≥ 2.1)", "PyTorch (≥ 2.1; Paszke et al. 2019)"))
classical = load(
    "classical",
    ("The classical baselines are Logistic Regression, RBF SVM, and XGBoost using HOG, color, and morphology features. This\n"
     "study evaluates the tuned configurations from #14. For the rotation sweep, each",
     "The rotation sweep and the data-efficiency study use the tuned configurations of <<classical>>. For the rotation sweep, each"),
    ("| model | hyperparameter |", "@T hp_classical | Tuned hyperparameters of the classical models and what they control.\n\n| model | hyperparameter |"),
    ("| features | validation macro-F1 |", "@T ablation | XGBoost by feature group (mean ± standard deviation over three seeds).\n\n| features | validation macro-F1 |"),
    ("Values are mean ± standard deviation over three seeds from `results/tables/baselines_classical_feature_ablation.csv`.\n", ""),
    ("| training fraction |", "@T dataeff | Test macro-F1 of the classical models by share of the training set.\n\n| training fraction |"),
    (" Values come from\n`results/tables/classical_data_efficiency.csv`.",
     f"\n\n@F learning | {FIG}/classical/learning_curves.png | Test macro-F1 of XGBoost and the RBF SVM against the share of the training set. The band is ±1 standard deviation over three seeds. | 58"),
    (" The underlying per-angle metrics are in\n`results/tables/classical_orientation.csv`; the accuracy plot is in `results/figures/classical/orientation_accuracy_vs_angle.png`.",
     " The accuracies and the comparison with the deep models are in <<e1b_classical>> and <<sweep>>."),
)
orient = classical["Orientation robustness"]
# The per-angle table is repeated, with sensitivities, in the E1 section: keep the text and point to that table.
classical["Orientation robustness"] = re.sub(r"(?:^\|.*\n)+\n?", "", orient, flags=re.M)

family = load(
    "model_family",
    ("We compare five deep models, and the classical baselines, on the frozen `split_v1` (12,332 train / 2,643 val / 2,643 test images, 10 classes), all\n"
     "with the same input geometry (rotate in 256 px, centre-crop 180 px, resize) and the `rotflip` augmentation policy:",
     "We compare five deep models (<<deep>>). All use the same input geometry and, by default, the `rotflip` augmentation policy (<<dataset>>).\n\n@T deep | The deep models."),
    ("see the equivariance section", "<<escnn>>"),
    ("""The first four
models share one recipe: AdamW with 1 warm-up epoch and cosine decay, mixed precision, gradient clipping at 1.0, batch size
64, early stopping on validation macro-F1 with patience 8, at most 30 epochs (60 for SmallCNN). The checkpoint with the
best **validation** macro-F1 is evaluated once on the test set. The test set was never used for any choice. The equivariant
CNN has its own recipe and tuning (equivariance section), and the classical baselines (HOG, colour and morphology
features with logistic regression, RBF SVM and XGBoost) are described in the classical section.""",
     "The training recipe and the tuning are described in <<setup>>."),
    ("| model | default val macro-F1 |", "@T tuned | Validation macro-F1 of the default and the tuned configuration in the tuning studies (8 epochs, half of the training set).\n\n| model | default val macro-F1 |"),
    ("| hyperparameter | what it does |", "@T hp_deep | Main hyperparameters of the first four deep models.\n\n| hyperparameter | what it does |"),
    ("Table 1 (`results/tables/main_table.md`) reports", "<<main>> reports"),
    ("by validation macro-F1, the selection metric.", "by validation macro-F1, the selection metric.\n\n@T main | Main comparison of all models. Deep models use rot/flip augmentation and no TTA."),
    ("Figure 1 (`results/figures/model_family/curves.png`) shows validation macro-F1 per epoch for the first four models.",
     f"<<curves>> shows validation macro-F1 per epoch for the first four models.\n\n@F curves | {FIG}/model_family/curves.png | Validation macro-F1 per epoch (mean ± standard deviation over three seeds). | 66"),
    ("| comparison | Δ test macro-F1 |", "@T ties | Paired comparisons of the three pretrained models on the test set.\n\n| comparison | Δ test macro-F1 |"),
    ("and below every deep model in Table 1.", "and below every deep model in <<main>>."),
    ("so the minutes in Table 1 are", "so the minutes in <<main>> are"),
    ("The equivariant CNN is described in the equivariance section.", "The equivariant CNN is described in <<escnn>>."),
)
setup_text, tuning_text = family["Setup"].split("**Tuning.** ")
escnn = load("escnn", ("paired comparison below.", "paired comparison of <<e1>>."))
esc_how = escnn["How the model works"].split("On the full frozen split, across seeds")[0]  # results: see E1
esc_how = edit(esc_how, ("Both architectures are trained from scratch.", "The D4 and C8 variants are trained from scratch."))

setup = load(
    "experimental_setup",
    ("The goal of each experiment is:", "<<goals>> gives the goal of each experiment.\n\n@T goals | The experiments and their goals."),
    ("All deep models are trained with AdamW and", "All deep models are trained with AdamW (Loshchilov & Hutter 2019) and"),
    ("with Optuna's TPE sampler.", "with the TPE sampler of Optuna (Akiba et al. 2019)."),
    ("| model | initial weights |", "@T recipe | Final training settings of the deep models.\n\n| model | initial weights |"),
    ("| models | trials per model |", "@T tuning | Hyperparameter searches.\n\n| models | trials per model |"),
    ("(Δ is the difference in test macro-F1):", "(<<perseed>>).\n\n@T perseed | Main comparisons for each seed. Δ is the difference in test macro-F1."),
    ("The\ntable gives the training time of the final runs, including validation after each epoch.",
     "<<compute>>\ngives the training time of the final runs, including validation after each epoch.\n\n@T compute | Training runs and GPU time."),
)
e1 = load(
    "e1_orientation",
    ("3. **Architecture:** a rotation-equivariant CNN (escnn, D4/C8; #13).", "3. **Architecture:** a rotation-equivariant CNN (<<escnn>>)."),
    (" (`results/tables/e1_table.md`)", " (<<tta>>)"),
    ("| model | rot/flip | rot/flip + TTA-8 | Δ macro-F1", "@T tta | Effect of TTA-8 on the test macro-F1 of models trained with rot/flip augmentation.\n\n| model | rot/flip | rot/flip + TTA-8 | Δ macro-F1"),
    (" (2,000 resamples, seeds averaged) and McNemar on correct/incorrect\n(`aggregate_results.py --compare model_family/<m> model_family/<m> --eval test_tta8 --eval-b test`).",
     " (2,000 resamples, seeds averaged) and McNemar on correct/incorrect."),
    ("see the model-family section", "<<family>>"),
    ("almost eight points for the ViT:", "almost eight points for the ViT (<<aug>>).\n\n@T aug | Effect of rotation/flip augmentation and TTA-8 on test macro-F1."),
    ("(`aggregate_results.py --compare model_family/<m> e1_orientation/<m>_none`.) TTA-8 also", "TTA-8 also"),
    ("`resnet50_d4` trains only on", "The D4 variant of ResNet-50 trains only on"),
    ("\n(table: `results/tables/e1_rotation.md`):", " (<<sweep_aug>>).\n\n@T sweep_aug | Test accuracy under rotation, models trained with rot/flip augmentation. Orientation sensitivity is the standard deviation over the angles."),
    ("their mean and worst-case values come from this coarser grid.", "their mean and worst-case values come from this coarser grid (<<e1b_classical>>).\n\n@T e1b_classical | Test accuracy under rotation, classical models."),
    ("**Without augmentation the models do become orientation-dependent, but only mildly.**", "**Without augmentation the models do become orientation-dependent, but only mildly** (<<sweep_none>>).\n\n@T sweep_none | Test accuracy under rotation, models trained without augmentation."),
    ("The decisive check is `resnet50_d4`, trained on rotated images that are *never* interpolated:", "The decisive check is ResNet-50 with D4 augmentation, trained on rotated images that are *never* interpolated (<<interp>>).\n\n@T interp | ResNet-50 at exact and interpolated test angles, by training policy."),
    ("see the\nescnn section", "<<escnn>>"),
    ("Effects on test macro-F1 (unrotated test set, 3 seeds; significance from paired bootstrap + McNemar):",
     "<<effects>> collects the effect of each factor.\n\n@T effects | Effect of each factor on test macro-F1 (unrotated test set, three seeds; significance from paired bootstrap and McNemar)."),
    ("(E2 section)", "(<<e2>>)"),
    ("escnn D4 (similar size", "equivariant CNN (similar size"), ("escnn D4 (1.4 M", "equivariant CNN (1.4 M"),
    ("flip augmentation, escnn D4", "flip augmentation, equivariant CNN"), ("TTA-8 on escnn D4", "TTA-8 on the equivariant CNN"),
)
m = re.search(r"\*Figure \(`results/figures/e1/accuracy_vs_angle.pdf`\): (.+?)\*\n", e1["E1b: accuracy under test-time rotation"], re.S)
caption = " ".join(m.group(1).split())
caption = caption[0].upper() + caption[1:]
e1["E1b: accuracy under test-time rotation"] = e1["E1b: accuracy under test-time rotation"].replace(
    m.group(0), f"<<sweep>> shows the accuracy of every model under rotation.\n\n@F sweep | {FIG}/e1/accuracy_vs_angle.png | {caption} | 100\n")

e1["Synthesis: what matters most?"] = re.sub(r"^\| \([a-e]′?\) (\w)", lambda m: "| " + m.group(1).upper(), e1["Synthesis: what matters most?"], flags=re.M)

e2 = load(
    "e2_transfer",
    (" (the stored configs of all arms agree on these keys, which `tests/test_e2_configs.py` checks)", ""),
    ("on the same `split_v1`,", "on the same split,"),
    ("These are the tuned model-family runs of #19.", "These are the tuned runs of <<family>>."),
    ("Test macro-F1 and accuracy, mean ± std over three seeds (`results/tables/e2_transfer_summary.md`,\n`results/figures/e2_transfer/transfer_modes.png`):",
     f"<<transfer>> and <<transferfig>> give the results.\n\n@F transferfig | {FIG}/e2_transfer/transfer_modes.png | Test macro-F1 by training mode. Error bars are ±1 standard deviation over three seeds. | 64\n\n"
     "@T transfer | Transfer learning: mean ± standard deviation over three seeds."),
    ("see the model-family section", "<<family>>"),
)
e4 = load("e4_imbalance")[""].split("The evaluation files were regenerated")[0].strip()
e4 = edit(e4, ("We compare three interventions", "E4 compares three interventions"),
          ("lies\nbelow zero" if "lies\nbelow zero" in e4 else "lies below zero", "lies below zero"))
E4_TABLE = """@T imbalance | Class-imbalance methods on ResNet-50 (three seeds). Recall is given for the three rarest classes.

| method | test macro-F1 | Δ macro-F1 (95 % CI) | Disturbed | Cigar | Edge-on, no bulge |
|---|---:|---:|---:|---:|---:|
"""
import csv  # noqa: E402

for row in csv.DictReader((REPORT.parent / "results/tables/e4_imbalance_summary.csv").open(encoding="utf-8")):
    v = {k: float(x) for k, x in row.items() if k != "method" and x}
    delta = "–"
    if "delta_macro_f1" in v:
        delta = f"{v['delta_macro_f1']:+.3f} ({v['ci_low']:+.3f} to {v['ci_high']:+.3f})".replace("-", "−")
    E4_TABLE += (f"| {row['method']} | {v['macro_f1']:.3f} ± {v['macro_f1_std']:.3f} | {delta} | "
                 f"{v['recall_Dist']:.1%} | {v['recall_Cigar']:.1%} | {v['recall_EdgeNoB']:.1%} |\n")
e4_setup, e4_results = e4.split("The plain cross-entropy baseline has", 1)
e4 = f"{e4_setup.strip()}\n\n{E4_TABLE}\nThe plain cross-entropy baseline has{e4_results}"
e6 = load("e6_error_analysis")[""].split("The proposal planned Grad-CAM")[0].strip()
e6 = edit(e6, ("Disturbed is the lowest-recall class for all three deep models shown.",
               "Disturbed is the lowest-recall class for all three deep models shown (<<confusion>>)."),
          ("In a separate visual audit,",
           f"@F confusion | {FIG}/e6/test_confusion.png | Row-normalised test confusion matrices. Off-diagonal values below 8 % are not printed. | 88\n\n"
           "In a separate visual audit,"),
          ("scoring central crops. Twelve", "scoring central crops (<<errors>>). Twelve"))
e6 += (f"\n\n@F errors | {FIG}/e6/confident_errors.png | The 20 most confident errors of ResNet-50 (seed 0): rank, confidence, "
       "and true class → predicted class. | 82")
concl = load("conclusion", ("discussed in Section 7.1", "discussed in <<limits>>"))[""]
limits = load("limitations", (" (`sdss.md`)", " (<<sdss>>)"), (" The\n  configurations for 10, 25 and 50 % of the data are in `configs/experiments/e3_data_eff/`.", ""))
SDSS_URL = "https://astronn.readthedocs.io/en/latest/galaxy10sdss.html"
sdss = load("sdss", (f"[SDSS documentation]({SDSS_URL}) ·\n[DECaLS documentation](https://astronn.readthedocs.io/en/stable/galaxy10.html)",
                     f"Both releases are documented by astroNN (Leung & Bovy; {SDSS_URL})."),
            ("release.\nThe mapping retains", "release (record 10844811).\nThe mapping retains"),
            ("\n[SDSS archive](https://zenodo.org/records/10844811)", ""),
            (" [DECaLS dataset construction](https://astronn.readthedocs.io/en/stable/galaxy10.html)", ""),
            ("| SDSS class | Archive count |", "@T sdssmap | Mapping of the Galaxy10 SDSS classes to Galaxy10 DECaLS.\n\n| SDSS class | Archive count |"),
            ("Comparing that result to E5 downsampling requires the same retained classes\nand metrics. E5 changes spatial resolution within DECaLS. The SDSS comparison\nalso changes the third passband, survey imaging and label selection.",
             "The SDSS comparison would change the resolution, the third passband,\nthe survey imaging and the label selection at the same time."),
            ("\n\nReproduce the archive audit with `python -m galaxy.data.sdss`.", ""))
MEMBERS = [("eren", "Eren Kerimoğlu"), ("ege", "Ege Ural"), ("yunus", "Yunus Dildar Çelik"), ("berkay", "Berkay Ataman"),
           ("eftelya", "Eftelya Çoban")]
work = "\n\n".join(f"#### {name}\n\n" + load(f"{key}_contribution", folder="final")[""] for key, name in MEMBERS)
work = edit(work, (" included in the.", " included in the final presentation."))

EXTRA_REFS = """
* Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
* Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
* Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
* Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
* Wightman, R. (2019). PyTorch Image Models (timm). GitHub repository, https://github.com/huggingface/pytorch-image-models.
"""
refs = [" ".join(r.split()) for r in re.split(r"^\* ", related["References"] + EXTRA_REFS, flags=re.M) if r.strip()]
refs = "\n\n".join(sorted(refs, key=str.lower))

BODY = f"""
## - Abstract {{#abstract}}

{abstract}

## Introduction {{#intro .pb}}

{intro}

### Related work {{#related}}

{related['']}

## Dataset {{#dataset}}

### Dataset analysis {{#data}}

{data['Data']}

### Preprocessing {{#prep}}

{sub(data, 'Deduplication', 'Split', 'Geometry protocol', 'Reproducibility')}

## Coding environment {{#env}}

### Software {{#sw}}

{env['Software']}

### Hardware {{#hw}}

{env['Hardware']}

### Repository and workflow {{#repo}}

{env['Repository and workflow']}

## Details of the trained models {{#models}}

We train three classical models on hand-crafted features and five deep models on the images.

### Classical models {{#classical}}

{sub(classical, 'Features', 'How the models work', 'What the hyperparameters do')}

### Deep model families {{#families}}

{setup_text}

{sub(family, 'How the models work', 'What the hyperparameters do')}

### Rotation-equivariant CNN {{#escnn}}

{escnn['']}

{esc_how}

## Experimental setup {{#setup}}

{setup['']}

### Training recipe {{#recipe_s}}

{setup['Training recipe']}

### Hyperparameter tuning {{#tuning_s}}

{setup['Hyperparameter tuning']}

<<tuned>> shows what tuning gained for the first four deep models. {tuning_text}

### Seeds and model selection {{#seeds}}

{setup['Seeds and model selection']}

### Metrics {{#metrics}}

{setup['Metrics']}

### Statistical significance {{#stats}}

{setup['Statistical significance']}

### Compute and reproducibility {{#compute_s}}

{setup['Compute and reproducibility']}

## Results and discussion {{#results}}

### Comparison of the model families {{#family}}

{family['Results']}

{sub(family, 'Discussion: CNN versus ViT inductive bias', 'Limitations of this comparison')}

### Orientation (E1) {{#e1}}

{sub(e1, 'Question and design', 'E1a: augmentation and TTA', 'E1b: accuracy under test-time rotation', 'Equivariant architecture')}

{sub(e1, 'Synthesis: what matters most?')}

### Classical models: features, data and rotation {{#classical_r}}

{sub(classical, 'Method', 'Feature-group baseline', 'Data efficiency', 'Orientation robustness')}

### Transfer learning (E2) {{#e2}}

{sub(e2, 'Setup', 'Results', 'Limitations')}

### Class imbalance (E4) {{#e4}}

{e4}

### Error analysis (E6) {{#e6}}

{e6}

## Conclusions {{#conclusion}}

{concl}

### Limitations {{#limits}}

{limits['Limitations']}

### Future work {{#future}}

{limits['Future work']}

## Workload distribution {{#work}}

{work}

## References {{#refs}}

<div class="reflist" markdown="1">

{refs}

</div>

## A Appendix: feasibility of a test on Galaxy10 SDSS {{#sdss}}

{sdss['']}

{sub(sdss, 'Label mapping', 'Evaluation status')}

## B Appendix: how to reproduce the results {{#repro}}

The commands below are run from the root of the repository. Every experiment has a configuration file in
`configs/experiments/`, and the run registry `docs/RUNS.md` records where each run was trained.

```
python scripts/prepare_data.py                              # download, deduplicate, split, band statistics
python scripts/tune.py --help                               # Optuna studies
python scripts/train.py --config <config.yaml> --seed <0|1|2> --set data.in_memory=true
python scripts/run_rotation_sweep.py --help                 # TTA-8 and rotation sweeps
python scripts/extract_features.py --help                   # classical features
python scripts/train_classical.py --model <logreg|svm_rbf|xgboost> --tune
python scripts/aggregate_results.py                         # all result tables and the main figures
python scripts/aggregate_results.py --compare <run_a> <run_b>   # paired bootstrap and McNemar's test
```
"""


# ---------------------------------------------------------------- numbering and conversion
def number(text: str) -> tuple[str, dict[str, str]]:
    labels, h2, h3, letter = {}, 0, 0, ""
    lines = []
    for line in text.split("\n"):
        m = re.match(r"^(##|###) (.+?) \{#(\w+)( \.pb)?\}$", line)
        if m:
            level, title, hid, brk = m.groups()
            if level == "##":
                h3 = 0
                if title.startswith("- ") or hid == "refs":
                    num, title = "", title.removeprefix("- ")
                elif re.match(r"[A-Z] Appendix", title):
                    num, title = title[0], title[2:]
                else:
                    h2 += 1
                    num = str(h2)
                letter = num
            else:
                h3 += 1
                num = f"{letter}.{h3}"
            if num:
                labels[hid] = f"Appendix {num}" if num.isalpha() else f"Section {num}"
            tag = "h2" if level == "##" else "h3"
            span = f'<span class="num">{num}</span>' if num else ""
            cls = ' class="pb"' if brk else ""
            line = f'\n<{tag} id="{hid}"{cls}>{span}{title}</{tag}>\n'
        lines.append(line)
    text = "\n".join(lines)
    for kind, word in (("T", "Table"), ("F", "Figure")):
        for i, m in enumerate(re.finditer(rf"^@{kind} (\w+) \|", text, re.M), 1):
            assert m.group(1) not in labels, m.group(1)
            labels[m.group(1)] = f"{word} {i}"
    return text, labels


def to_html(text: str) -> str:
    text, labels = number(text)
    used = set(re.findall(r"<<(\w+)>>", text))
    if used - labels.keys():
        raise SystemExit(f"undefined references: {used - labels.keys()}")
    text = re.sub(r"<<(\w+)>>", lambda m: labels[m.group(1)].replace(" ", "\u00a0"), text)
    text = re.sub(r"^(\|.*\|)\n(?!\|)(?=\S)", r"\1\n\n", text, flags=re.M)
    text = re.sub(r"^([^|\n].*)\n(\|.*\|)$", r"\1\n\n\2", text, flags=re.M)
    text = re.sub(r"(?m)^(?![*\d\s|#<@`-])(.+)\n([*] |1\. )", r"\1\n\n\2", text)
    text = re.sub(r"^@T (\w+) \| (.+)$", lambda m: f'<div class="tcap" id="t-{m.group(1)}">{labels[m.group(1)]}: {m.group(2)}</div>', text, flags=re.M)

    def figure(m: re.Match) -> str:
        fid, path, cap, width = (x.strip() for x in m.groups())
        if not (HERE / path).is_file():
            raise SystemExit(f"missing figure {path}")
        return (f'<figure id="f-{fid}"><img src="{path}" style="width:{width}%" alt="">'
                f'<figcaption><span class="ct">{labels[fid]}: {cap}</span></figcaption></figure>\n')
    text = re.sub(r"^@F (\w+) \| (.+?) \| (.+) \| (\d+)$", figure, text, flags=re.M)
    text = re.sub(r"(?<=\d) (?=(?:px|pt|M|%|k)\b|%)", "\u00a0", text)
    text = re.sub(r" (±|×) (?=\d)", "\u00a0\\1\u00a0", text)
    text = text.replace("(https://github.com/ErenKerimoglu/", "(https://github.com/<wbr>ErenKerimoglu/<wbr>")
    out = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html", "sane_lists", "smarty"],
                            extension_configs={"smarty": {"smart_dashes": False, "smart_ellipses": False}})
    out = re.sub(r' style="text-align: right;"', ' class="n"', out)
    out = re.sub(r'(<div class="tcap"[^>]*>.*?</div>)\s*(<table>.*?</table>)', r'<div class="tbl">\1\2</div>', out, flags=re.S)

    def keep_first_column(m: re.Match) -> str:
        cells = re.findall(r"<tr>\s*<td[^>]*>(.*?)</td>", m.group(0), re.S)
        return m.group(0).replace("<table>", '<table class="nw1">', 1) if max(map(len, cells)) <= 24 else m.group(0)
    out = re.sub(r"<table>.*?</table>", keep_first_column, out, flags=re.S)
    if "@T" in out or "@F" in out or re.search(r"results/(tables|figures)/(?!.*<img)", re.sub(r"<img[^>]*>", "", out)):
        raise SystemExit("a table/figure marker or a repository file path is left in the text")
    leftovers = re.findall(r".{30}#\d+.{10}", re.sub(r"<[^>]*>", "", out))
    if leftovers:
        raise SystemExit(f"issue numbers left in the text: {leftovers}")
    return out


STYLE = """
  .tbl table { font-size: 9.3pt; } td.n, th.n { text-align: right; } th.n { white-space: normal; }
  .tbl th, .tbl td { padding-left: 5pt; padding-right: 5pt; }
  pre { font: 8pt/1.4 Consolas, monospace; margin: 4pt 0 10pt; white-space: pre-wrap; break-inside: avoid; }
  .reflist p { padding-left: 18pt; text-indent: -18pt; text-align: left; margin-bottom: 4pt; font-size: 10.5pt; overflow-wrap: anywhere; }
  figcaption .ct { text-align: justify; text-align-last: auto; }
  .toc .l1 { margin-top: 7pt; } .toc .l2 { margin-top: 2pt; }
"""


def main() -> None:
    src = bp.SRC.read_text(encoding="utf-8")
    head, parts, _ = bp.split(src)
    head = head.replace("Progress Report", "Final Report").replace("</style>", STYLE + "</style>")
    title = parts["title"].replace("Project Progress Report", "Final Report").replace("November 2026", "25 December 2026")
    title = re.sub(r"<br>\s*All numbers in this report.*?\)\.</div>", "</div>", title, flags=re.S)
    if "commits" in title:
        raise SystemExit("title page still names old commits")
    body = to_html(BODY)
    headings = [(int(m.group(1)), m.group(2), (m.group(3) or "").strip(), m.group(4)) for m in bp.HEAD_RE.finditer(body)]
    bp.HERE = HERE
    tail = "</body></html>"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        body_pdf = bp.render(head, body, tail, "body", out)
        pages = bp.find_pages(body_pdf, headings)
        toc = f'<div class="tocpage"><h2>Contents</h2><div class="toc">{bp.toc_html(headings, pages)}</div></div>'
        title_pdf = bp.render(head, title, tail, "title", out)
        toc_pdf = bp.render(head, toc, tail, "toc", out)
        writer = PdfWriter()
        for f in (title_pdf, toc_pdf, body_pdf):
            writer.append(str(f))
        offset = len(PdfReader(title_pdf).pages) + len(PdfReader(toc_pdf).pages)
        parent = None
        for (level, _, num, text), page in zip(headings, pages, strict=True):
            item = writer.add_outline_item(title=f"{num} {bp.norm_title(text)}".strip(), page_number=offset + page - 1,
                                           parent=parent if level == 3 else None)
            parent = item if level == 2 else parent
        writer.add_metadata({"/Title": "Does Orientation Matter? CS464 Group 10 Final Report", "/Author": "CS464 Group 10"})
        for page in writer.pages:
            page.compress_content_streams()
        with OUT.open("wb") as fh:
            writer.write(fh)
    print(f"wrote {OUT.name}: {len(PdfReader(OUT).pages)} pages, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
