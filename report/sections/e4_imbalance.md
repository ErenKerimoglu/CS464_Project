# Class imbalance

We compare three interventions against the tuned ResNet-50 trained with
cross-entropy. Weighted cross-entropy scales class weights inversely with
training-set frequency and normalizes their mean to one. Weighted focal loss
uses the same class weights and downweights well-classified examples with a
focusing exponent of two. Oversampling draws individual training examples with
replacement in inverse proportion to their class frequency, keeping the
number of draws per epoch equal to the original training-set size. The focal
arm uses no label smoothing. The cross-entropy arms use the tuned smoothing
value of 0.1, so the focal comparison also captures this recipe difference.

All variants use the frozen split and the rotation/flip policy. Checkpoints
are selected by validation macro-F1. The test comparison uses mean accuracy,
macro-F1, balanced accuracy and recall for the three classes with the fewest
training examples. The macro-F1 comparison uses paired bootstrap intervals
over test galaxies with the training seed pairs held fixed.

The plain cross-entropy baseline has test accuracy 0.869, macro-F1 0.857 and
balanced accuracy 0.860 averaged across three seeds. Weighted cross-entropy,
weighted focal loss and oversampling achieve mean macro-F1 of 0.850, 0.855
and 0.853, respectively. The paired 95% interval for weighted cross-entropy
lies below zero (−1.36 to −0.07 percentage points). The intervals for focal
loss and oversampling include zero. [E4 summary table](../../results/tables/e4_imbalance_summary.csv)

Focal loss raises Disturbed recall from 55.7% to 59.9% and oversampling
raises it to 58.2%. Both also improve recall for Edge-on without Bulge.
All three interventions reduce mean Cigar Shaped Smooth recall. The recall
gains are class-specific, and none of the interventions improves mean test
macro-F1 or accuracy. [Per-class recall heatmap](../../results/figures/e4/per_class_recall.png)

The evaluation files were regenerated from the original trained checkpoints.
The recovered test accuracies and macro-F1 scores match all nine original
training logs at their reported precision. [Training notebook](https://www.kaggle.com/code/eftelyaa/cs464-e4-imbalance) ·
[Recovery notebook](https://www.kaggle.com/code/eftelyaa/cs464-e4-recovery)
