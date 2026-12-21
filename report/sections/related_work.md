<!-- Draft (#27, owner: Eren). References use the team's list from the proposal and progress report, plus a few
     standard works on rotation invariance and galaxy morphology. -->

# Related work

**Galaxy morphology from images.** Galaxy Zoo (Lintott et al. 2008) showed that volunteers can classify the
morphology of hundreds of thousands of galaxies, and its later campaigns, including Galaxy Zoo DECaLS (Walmsley et al.
2022), provide the labels behind Galaxy10 DECaLS. Before deep learning, morphology was measured with non-parametric
statistics such as concentration, asymmetry and smoothness (CAS; Conselice 2003) and the Gini coefficient with the
second-order moment of the brightest pixels (Gini–M20; Lotz et al. 2004). `statmorph` (Rodriguez-Gomez et al. 2019)
computes these statistics and is the source of our morphology features. Generic image descriptors such as histograms
of oriented gradients (HOG; Dalal & Triggs 2005) are a second classical baseline. Unlike the morphology statistics,
they are not rotation-invariant.

**Deep learning and orientation.** Dieleman et al. (2015) won the Galaxy Zoo challenge on Kaggle with a CNN that
exploits the rotation symmetry explicitly: it processes several rotated and flipped crops of each image with shared
weights and combines the results. Two more general ways to build in the symmetry are now standard. First, data
augmentation with random rotations and flips during training, sometimes combined with averaging predictions over
transformed copies at test time (test-time augmentation). Krizhevsky et al. (2012) already averaged over crops and
reflections. Second, group-equivariant networks (Cohen & Welling 2016) and steerable CNNs for the Euclidean group
E(2) (Weiler & Cesa 2019) make the convolution layers equivariant to rotations and reflections by construction. The
`escnn` library (Cesa et al. 2022) implements them, and we use it for our equivariant model. On the pixel grid, these
networks are exactly equivariant only to rotations by multiples of 90°. Other angles require interpolation, so
invariance to them is approximate.

**Galaxy10 DECaLS.** The dataset is distributed by astroNN (Leung & Bovy). Inception and residual CNNs reach about
90 % test accuracy on it (Lagman et al. 2026), and the best published results are around 95 % (Dagli 2023; Pandya et
al. 2023). Pandya et al. (2023) apply E(2)-equivariant networks to Galaxy10 DECaLS and report gains in accuracy and in
robustness over non-equivariant baselines, which motivated our equivariant model. These numbers are not directly
comparable with ours: published work uses all 17,736 images with different splits and training budgets, whereas we
remove 59 pairs of duplicate images with conflicting labels before splitting (Section 2), and we report the mean of
three seeds on one frozen split.

**Architectures and transfer learning.** Our deep models cover three design families: residual CNNs (ResNet-50; He et
al. 2016), a modernised CNN (ConvNeXt; Liu et al. 2022) and a vision transformer (ViT; Dosovitskiy et al. 2021). Vision
transformers lack the translation prior of convolutions and depend strongly on augmentation and regularization when
data are limited (Steiner et al. 2022), which our E1 and E2 results confirm on galaxy images. Transfer learning from
ImageNet is common for galaxy morphology, and models transferred between surveys need little new labelled data
(Domínguez Sánchez et al. 2019). Galaxy Zoo DECaLS itself uses deep models trained on the volunteer votes (Walmsley
et al. 2022).

**Class imbalance.** The usual remedies are re-weighting the loss by inverse class frequency, oversampling the rare
classes, and the focal loss (Lin et al. 2017), which down-weights well-classified examples. E4 compares all three.

**Our contribution.** Earlier work typically studies one way of handling orientation, for one model. We compare
augmentation, test-time augmentation and an equivariant architecture against the effects of the model family and of
pretraining, under one protocol: a deduplicated frozen split, the same image geometry for every model, three seeds,
and paired significance tests. We also separate two effects that rotation sweeps usually mix: sensitivity to
orientation and sensitivity to interpolation.

## References

* Cesa, G., Lang, L., & Weiler, M. (2022). A program to build E(N)-equivariant steerable CNNs. *ICLR*.
* Cohen, T., & Welling, M. (2016). Group equivariant convolutional networks. *ICML*.
* Conselice, C. J. (2003). The relationship between stellar light distributions of galaxies and their formation
  histories. *The Astrophysical Journal Supplement Series*, 147, 1–28.
* Dagli, R. (2023). Astroformer: More data might not be all you need for classification. arXiv:2304.05350.
* Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
* Dey, A., et al. (2019). Overview of the DESI Legacy Imaging Surveys. *The Astronomical Journal*, 157, 168.
* Dieleman, S., Willett, K. W., & Dambre, J. (2015). Rotation-invariant convolutional neural networks for galaxy
  morphology prediction. *Monthly Notices of the Royal Astronomical Society*, 450, 1441–1459.
* Domínguez Sánchez, H., et al. (2019). Transfer learning for galaxy morphology from one survey to another. *Monthly
  Notices of the Royal Astronomical Society*, 484, 93–100.
* Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*.
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
* Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural
  networks. *NeurIPS*.
* Lagman, L. A. A., Naval Jr., P. C., & Reyes, R. C. (2026). Classifying galaxies in the Galaxy10 DECals dataset using
  Inception and residual CNNs. arXiv:2606.08826.
* Leung, H. W., & Bovy, J. Galaxy10 DECaLS dataset. astroNN documentation,
  https://astronn.readthedocs.io/en/latest/galaxy10.html.
* Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV*.
* Lintott, C. J., et al. (2008). Galaxy Zoo: Morphologies derived from visual inspection of galaxies from the Sloan
  Digital Sky Survey. *Monthly Notices of the Royal Astronomical Society*, 389, 1179–1189.
* Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *CVPR*.
* Lotz, J. M., Primack, J., & Madau, P. (2004). A new nonparametric approach to galaxy morphological classification.
  *The Astronomical Journal*, 128, 163–182.
* Pandya, S., Patel, P., O, F., & Blazek, J. (2023). E(2) equivariant neural networks for robust galaxy morphology
  classification. arXiv:2311.01500.
* Rodriguez-Gomez, V., et al. (2019). The optical morphologies of galaxies in the IllustrisTNG simulation: a
  comparison to Pan-STARRS observations. *Monthly Notices of the Royal Astronomical Society*, 483, 4140–4159.
* Steiner, A., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J., & Beyer, L. (2022). How to train your ViT?
  Data, augmentation, and regularization in vision transformers. *TMLR*.
* Walmsley, M., et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep
  learning for 314,000 galaxies. *Monthly Notices of the Royal Astronomical Society*, 509, 3966–3988.
* Weiler, M., & Cesa, G. (2019). General E(2)-equivariant steerable CNNs. *NeurIPS*.
