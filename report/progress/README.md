# Progress presentation (week of 23 Nov 2026)

[`CS464_Group10_Progress.pptx`](CS464_Group10_Progress.pptx): 7 slides, 16:9, with speaker notes on every slide.
Tested in Keynote; also opens in PowerPoint and Google Slides.

This is a face-to-face feedback session with the TA: we present progress, discuss problems and talk about next
steps. Slides are optional, and every member has to attend. The talk takes about 7 minutes; check the slot length on
Moodle and leave the rest for the TA's feedback.

## Talk track
1. **Title** · Eren · ~20 s. Introduce the team and the title. This is a status update: the shared code base and the
   data protocol are finished, the training runs start this week.
2. **One question, six experiments** · Eren · ~45 s. One-breath recap of the proposal: invariance vs. model family.
   The class imbalance is why we report macro-F1 and run E4.
3. **Data: what we found and fixed** · Eren · ~1 min. All 59 duplicates are label conflicts, mostly Disturbed or
   Merging vs. Unbarred Loose Spiral. Our numbers are on 17,618 images, so they are not directly comparable to papers
   that use all 17,736. 180 px is the largest crop that stays artefact-free under any rotation, which E1 needs.
4. **How every model is trained and evaluated** · Ege, Berkay (models), Eftelya (equivariant CNN) · ~1.5 min.
   Walk through the five steps left to right, then the galaxy example: rotating creates empty corners, but they never
   reach the 180 px crop. Model sizes if asked: SmallCNN 1.2 M, ResNet-50 23.5 M, ConvNeXt-T 27.8 M, ViT-S/16 21.7 M
   parameters.
5. **Where we are** · Ege or Eren · ~1 min. Milestone M0 (foundations) is complete and M1 is under way. Say clearly
   that there are no model results yet: we built the shared foundation first, so every run uses identical code.
6. **Problems so far** · Eren (1, 2), Ege (3, 4), Eftelya (5) · ~1.5 min. Real problems and the decision taken for
   each. Problem 4, the GPU budget, is the main risk for the rest of the project.
7. **Next steps** · Eren · ~1 min. Four phases until the final report. The tuned models from M2 feed every later
   experiment, so M1 and M2 are the critical path. The dates follow our project plan and may shift with the official
   deadlines.

## Notes
* The numbers come from the repo: `results/figures/eda/eda_summary.json`, `data/splits/`, `docs/RUNS.md`
  (throughput) and the model registry (parameter counts). There are **no model results yet**, and the slides say so.
* Before presenting, move the statmorph and classical-model items on slide 5 to *Completed* if PRs #35 / #36 have
  been merged.
* Write the TA's feedback into issue #27 and use it in the progress report (due **29 Nov, 23:59**, Moodle).
* The proposal this builds on: [`docs/proposal/CS464_Galaxy_Proposal_Group10.pdf`](../../docs/proposal/CS464_Galaxy_Proposal_Group10.pdf).
