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
balanced accuracy 0.860 averaged across three seeds
([model-family table](../../results/tables/model_family.md)).

<!-- Add the intervention results and interpret any rare-class recall gains
     once all nine runs are available and scripts/report_imbalance.py has
     generated the table and heatmap. -->
