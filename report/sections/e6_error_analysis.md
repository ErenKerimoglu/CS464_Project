# Error analysis

We compare tuned ResNet-50, the validation-selected non-equivariant model,
with SmallCNN, the D4 equivariant CNN, and the best classical model,
XGBoost with HOG, color and morphology features. [Model-family comparison](../../results/tables/main_table.md) ·
[Classical comparison](../../results/tables/baselines_classical.md)

We normalize each confusion-matrix row by the number of test examples of
that class, then average across seeds. The diagonal shows per-class recall.
All panels average three seeds.

![Row-normalized test confusion matrices](../../results/figures/e6/test_confusion.png)

Disturbed is the lowest-recall class for all three deep models shown. ResNet-50
predicts Unbarred Loose Spiral for 15.0% of the Disturbed examples and 12.6%
of the Unbarred Tight Spiral examples. It also confuses loose spirals with
tight spirals in the reverse direction (9.3%). SmallCNN shares the
Disturbed-to-loose error pattern, with weaker recall on Cigar Shaped Smooth.
D4 recalls 45% of Disturbed examples. Its most frequent errors include
Disturbed predicted as Unbarred Loose Spiral (15.4%) or Barred Spiral (10.5%),
and Unbarred Tight Spiral predicted as Unbarred Loose Spiral (12.1%).
XGBoost's recall is particularly low for Disturbed (0.17) and Cigar Shaped
Smooth (0.34). It assigns 30.4% of the Disturbed examples to Unbarred Loose
Spiral and 27.3% of the Cigar Shaped Smooth examples to Edge-on with Bulge. In the separate E4 experiment, focal loss improves
Disturbed recall for ResNet-50, while mean test macro-F1 stays below the
plain cross-entropy baseline. [E4 summary table](../../results/tables/e4_imbalance_summary.csv)

[Deep-model recall and top pairs](../../results/tables/model_family.md) ·
[Classical recall and top pairs](../../results/tables/baselines_classical.md)

In a separate visual audit, we ranked the misclassified test galaxies from
ResNet-50 seed 0 by predicted-class confidence and inspected the 20 highest
scoring central crops. Twelve showed ambiguous morphology, six had a
salient nearby source, and one each showed possible image contamination and
possible label disagreement, with the categories applied once per image.
These visual tags describe plausible explanations. Model attention and
possible label errors would require independent verification.
[Ranked examples](../../results/tables/e6_confident_errors.csv) ·
[Review annotations](../../results/tables/e6_confident_error_review.csv) ·
[Image grid](../../results/figures/e6/confident_errors.png)

The proposal planned Grad-CAM and t-SNE, which the team made optional under
the [agreed scope](../../docs/TA_FEEDBACK.md), so this analysis uses confusion
matrices and the manually reviewed errors.

Regenerate the figure with `python scripts/plot_error_analysis.py --columns 2`.
