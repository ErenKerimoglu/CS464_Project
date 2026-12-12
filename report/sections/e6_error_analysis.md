# Error analysis

We compare the tuned ResNet-50 selected by validation macro-F1 with SmallCNN
and the strongest available classical baseline, XGBoost with HOG and color
features. [Model-family comparison](../../results/tables/main_table.md) ·
[Classical comparison](../../results/tables/baselines_classical.md)

We normalize each confusion-matrix row by the number of test examples of
that class, then average across seeds. The diagonal shows per-class recall.
The deep-model panels use three seeds each. The classical panel uses its one
available seed.

![Row-normalized test confusion matrices](../../results/figures/e6/test_confusion.png)

Disturbed is the lowest-recall class for both deep models shown. ResNet-50
predicts Unbarred Loose Spiral for 15.0% of the Disturbed examples and 12.6%
of the Unbarred Tight Spiral examples. It also confuses loose spirals with
tight spirals in the reverse direction (9.3%). SmallCNN shares the
Disturbed-to-loose error pattern, with weaker recall on Cigar Shaped Smooth.
XGBoost's recall is particularly low for Disturbed and Cigar Shaped Smooth
(0.14 for both). The pattern identifies which classes to inspect when the
class-imbalance experiments are complete.

[Deep-model recall and top pairs](../../results/tables/model_family.md) ·
[Classical recall and top pairs](../../results/tables/baselines_classical.md)

Regenerate the figure with `python scripts/plot_error_analysis.py`. The
equivariant model can be added through `--runs` once its test evaluations
are available.
