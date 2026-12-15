# SDSS generalization feasibility

Galaxy10 SDSS contains 69×69 images using g/r/i bands. Galaxy10 DECaLS
contains 256×256 images using g/r/z bands. The DECaLS release also changes
the class definitions. [SDSS documentation](https://astronn.readthedocs.io/en/latest/galaxy10sdss.html) ·
[DECaLS documentation](https://astronn.readthedocs.io/en/stable/galaxy10.html)

## Label mapping

The counts below come from the checksum-verified Zenodo SDSS release.
The mapping retains directly comparable morphology labels and includes
the SDSS rounded-bulge class as a subset of the broader DECaLS bulge class.
[SDSS archive](https://zenodo.org/records/10844811)

| SDSS class | Archive count | DECaLS class |
|---|---:|---|
| 0 · Face-on disk without spiral | 3,461 | Excluded. No matching disk class. |
| 1 · Completely round smooth | 6,997 | 2 · Round smooth |
| 2 · In-between round smooth | 6,292 | 3 · In-between round smooth |
| 3 · Cigar-shaped smooth | 349 | 4 · Cigar-shaped smooth |
| 4 · Edge-on with rounded bulge | 1,534 | 9 · Edge-on with bulge. The SDSS label is more specific. |
| 5 · Edge-on with boxy bulge | 17 | Excluded. The DECaLS release dropped this class. |
| 6 · Edge-on without bulge | 589 | 8 · Edge-on without bulge |
| 7 · Face-on tight spiral | 1,121 | Excluded. The SDSS label leaves bar status unspecified. |
| 8 · Face-on medium spiral | 906 | Excluded. No matching arm-pitch class. |
| 9 · Face-on loose spiral | 519 | Excluded. The SDSS label leaves bar status unspecified. |

DECaLS Disturbed, Merging, and Barred Spiral have no matched SDSS class in
this mapping. The five retained classes account for 15,761 candidate rows
before any cross-survey overlap filtering.

## Evaluation status

The public SDSS HDF5 archive has two fields, `ans` and `images`. Checking
whether a candidate galaxy appears in the DECaLS training split requires
an SDSS row-to-object-ID or row-to-coordinate crosswalk. The datasets draw
in part on the same Galaxy Zoo release, so an independent instrument view
can still depict a galaxy seen during training. Accuracy and macro-F1 on an
independent SDSS sample remain undetermined. [DECaLS dataset construction](https://astronn.readthedocs.io/en/stable/galaxy10.html)

For an overlap-filtered evaluation, the intended image path is bicubic
upsampling to 256 pixels followed by the frozen DECaLS preprocessing.
Comparing that result to E5 downsampling requires the same retained classes
and metrics. E5 changes spatial resolution within DECaLS. The SDSS comparison
also changes the third passband, survey imaging and label selection.

Reproduce the archive audit with `python -m galaxy.data.sdss`.
