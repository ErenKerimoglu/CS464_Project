# report/

Final report and presentation (#27).

## Deadlines

| Date | What |
|------|------|
| Tue 22 Dec, 23:59 | Results freeze. Only results merged on `main` by then go into the slides and the report. |
| Wed 23 Dec, night | Presentation slides uploaded. |
| Thu 24 Dec | Presentation in class. |
| Thu 24 Dec, 12:00 | Final versions of all report sections on `main`. |
| Fri 25 Dec, 23:59 | Final submission (see *Submission* below). |

## Required outline

The course suggests the outline below, and a well-organised report is one of the grading criteria. The table maps
each part to our section drafts in `sections/` and to their owners (issue #27). Eren assembles the final document.

| # | Report section (course outline) | Our files | Owner |
|---|---|---|---|
| – | Abstract | `abstract.md` | Eren |
| 1 | **Introduction**: objectives and the problem. Related work is a subsection. | `introduction.md`, `related_work.md` | Eren |
| 2 | **Dataset**: 2.1 dataset analysis (structure, image size, classes, class balance); 2.2 preprocessing (split, preprocessing steps, key insights) | `dataset.md` | Eren |
| 3 | **Coding environment**: tools, libraries, repositories, hardware | `coding_environment.md` | Ege |
| 4 | **Details of the trained models**: how each model works, why it suits the data, effect of its hyperparameters | classical: `classical.md` (method part); deep families: `model_family.md` (setup part); equivariant CNN: `escnn.md` | Yunus, Berkay, Eftelya |
| 5 | **Experimental setup**: training setups and the goal of each experiment | `experimental_setup.md` (#73) | Ege |
| 6 | **Results & discussion** | main table: `model_family.md` (results part); E1 orientation: `e1_orientation.md`; classical results: `classical.md`; E2: `e2_transfer.md`; E4: `e4_imbalance.md`; E6: `e6_error_analysis.md` | Berkay, Eren, Yunus, Berkay, Eftelya, Eftelya |
| 7 | **Conclusions**: the answer to the research question, what we learned about the methods, future directions | `conclusion.md`; limitations and future work (Section 7.1): `limitations.md` | Eren; Berkay |
| 8 | **Workload distribution**: each member's contributions | `final/<name>_contribution.md`, one per member | everyone |
| 9 | Appendix (optional): extra results and method details, e.g. per-seed tables, tuning details, the SDSS audit | `sdss.md` and extracts from the sections | Eren (assembly) |
| 10 | **References**: one merged list | collected from the sections | Eren (assembly) |

`python report/final_report/build_report.py` assembles the sections into
[`final/CS464_Group10_Final_Report.pdf`](final/CS464_Group10_Final_Report.pdf).

Rules for every section:

* Every number in the text comes from `results/tables/` (regenerate with `python scripts/aggregate_results.py`) or
  from a committed file. No hand-typed results.
* Do not copy figures here by hand. Reference `results/figures/` or copy them with a script.
* Plain academic style: numbered sections, tables with the caption above, figures with the caption below.

## Presentation

Each owner makes the slides for their own sections and commits them to `final/` (for example
`final/CS464_Eftelya_Sections.pptx`). Berkay and Ege assemble one deck and run the rehearsal, before the upload on
Wed 23 Dec.

## Submission

One zip file named **`10_project_final.zip`**, uploaded by **one** member. It contains:

* the final report (PDF),
* the presentation slides,
* the source code: this repository without large files.

Do **not** include model checkpoints, the dataset (`Galaxy10_DECals.h5`, processed arrays) or Kaggle output
archives. None of these are tracked in git, so a zip built from git contains only tracked files. With the report PDF
and the slides committed to `report/final/`, build it from `main` with:

```
git archive --format=zip --prefix=10_project_final/ -o 10_project_final.zip main
```

Before uploading, open the zip and check that the report and the slides are inside.
