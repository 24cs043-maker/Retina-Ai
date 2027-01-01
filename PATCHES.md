# Ensemble and Patch | Grading and lesion comparison

**Balanced correctly graded 3,610 of 5,242 images, up by 33.** Exact five-grade accuracy rose from 68.24% to 68.87%. The 90% goal would require at least 4,718 correct grades, another 1,108. No result here establishes clinical readiness.

## Which mode to use for research

- **Balanced** found more mild grades and reduced moderate cases graded normal. It also mislabeled more normal images as mild. Its pooled gain came mainly from DDR.
- **Mild review** found the most grade 1 cases among the four displayed options. Of 335 mild images, it recognized 78 and graded 186 as normal. Its mild precision was 24.84%. This mode costs some overall accuracy.
- **Patch check** suppressed many extra marks and missed more tiny regions. **Tiny review** retained the older candidates and added new ones. These are separate layers for error analysis. Neither is a confirmation of a lesion.

## Matched grading results

The Ensemble application used the Ensemble and Mild review models unchanged. This comparison reran them on exactly the images scored by Patch. All images count, including uncertain predictions, before the app's quality gate. The historical 70.59% used 7,962 images, including the full EyePACS test set. This run used three of fourteen EyePACS shards, so the 7,962-image number is not directly comparable.

| Method | Exact grade | Balanced accuracy | Mild correct | Mild precision | Normal called mild | Moderate called normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ensemble | 68.24% | 45.86% | 24 / 335 | 61.54% | 5 | 867 |
| Patch · Balanced | 68.87% | 48.02% | 39 / 335 | 41.94% | 28 | 757 |
| Ensemble · Mild review | 67.86% | 47.04% | 51 / 335 | 32.28% | 46 | 844 |
| Patch · Mild review | 67.30% | 49.33% | 78 / 335 | 24.84% | 99 | 759 |

Balanced accuracy is the mean recall across the five grades. For the separate binary referral test, the sum of grades 2–4 was compared with 0.50. Sensitivity rose from 56.57% to 60.86% and specificity fell from 94.91% to 93.69% for Ensemble versus Balanced. These are different measures from exact grade agreement.

### Exact accuracy by source

| Cohort | Photos | Ensemble | Balanced | Ensemble Mild | Patch Mild |
| --- | ---: | ---: | ---: | ---: | ---: |
| All internal images | 5,242 | 68.24% | 68.87% | 67.86% | 67.30% |
| APTOS | 328 | 79.27% | 79.27% | 78.35% | 77.44% |
| RetinaMNIST+ | 400 | 61.75% | 62.50% | 62.50% | 62.25% |
| IDRiD | 102 | 55.88% | 52.94% | 48.04% | 49.02% |
| EyePACS · three shards | 722 | 75.35% | 72.02% | 73.96% | 69.53% |
| DDR | 3,690 | 66.91% | 68.46% | 66.86% | 67.02% |
| FDR26 · separate external protocol | 2,999 | 26.04% | 27.84% | 27.41% | 29.51% |

FDR26 uses a different grading protocol. Its 2,999 matched photos are reported separately. Low external agreement and the declines on EyePACS and IDRiD remain material limitations.

### Did adding lesion information help?

The validation procedure chose the variant with red-spot features for both new modes. In the internal test, Balanced with the features had lower exact accuracy than the separately trained version without those cues (68.87% versus 69.06%), higher balanced accuracy (48.02% versus 45.49%) and three additional correct mild grades. On FDR26 the respective exact scores were 27.84% and 26.78%. These are comparisons of entire fitted variants. They cannot isolate the effect of a single feature. The high-resolution maps are separate visual evidence and do not change the selected grade.

## Tiny lesion results

A tiny reference region covers 1–6 pixels on a 512 × 512 evaluation mask. One overlapping prediction can match one reference region. False marks are unmatched predicted regions of all sizes. The seven tiny IDRiD haemorrhages are a particularly small sample.

| Cohort | Region | Method | Tiny hits | All hits | Extra marks | Precision | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IDRiD (27) | Microaneurysms | Ensemble baseline | 145 / 276 | 682 | 629 | 52.02% | 57.94% |
| IDRiD (27) | Microaneurysms | Patch check | 121 / 276 | 620 | 365 | 62.94% | 61.14% |
| IDRiD (27) | Microaneurysms | Patch Tiny review | 166 / 276 | 738 | 988 | 42.76% | 53.30% |
| IDRiD (27) | Haemorrhages | Ensemble baseline | 0 / 7 | 357 | 602 | 37.23% | 48.34% |
| IDRiD (27) | Haemorrhages | Patch check | 0 / 7 | 328 | 460 | 41.62% | 50.23% |
| IDRiD (27) | Haemorrhages | Patch Tiny review | 0 / 7 | 362 | 697 | 34.18% | 45.91% |
| DDR (30) | Microaneurysms | Ensemble baseline | 63 / 128 | 139 | 477 | 22.56% | 32.25% |
| DDR (30) | Microaneurysms | Patch check | 59 / 128 | 129 | 306 | 29.66% | 37.89% |
| DDR (30) | Microaneurysms | Patch Tiny review | 71 / 128 | 151 | 719 | 17.36% | 27.06% |
| DDR (30) | Haemorrhages | Ensemble baseline | 9 / 221 | 162 | 176 | 47.93% | 30.34% |
| DDR (30) | Haemorrhages | Patch check | 3 / 221 | 122 | 146 | 45.52% | 24.45% |
| DDR (30) | Haemorrhages | Patch Tiny review | 14 / 221 | 181 | 235 | 43.51% | 31.59% |
| Additional DDR (30) | Microaneurysms | Ensemble baseline | 57 / 85 | 118 | 570 | 17.15% | 27.67% |
| Additional DDR (30) | Microaneurysms | Patch check | 50 / 85 | 106 | 420 | 20.15% | 30.68% |
| Additional DDR (30) | Microaneurysms | Patch Tiny review | 62 / 85 | 123 | 833 | 12.87% | 21.94% |
| Additional DDR (30) | Haemorrhages | Ensemble baseline | 5 / 322 | 167 | 113 | 59.64% | 28.02% |
| Additional DDR (30) | Haemorrhages | Patch check | 2 / 322 | 146 | 73 | 66.67% | 25.82% |
| Additional DDR (30) | Haemorrhages | Patch Tiny review | 16 / 322 | 193 | 165 | 53.91% | 30.39% |

Across 87 photos, Tiny review found 299 of 489 tiny microaneurysms and 30 of 550 tiny haemorrhages. The older detector found 265 and 14, respectively. The combined number of extra marks rose from 2,567 to 3,637. Patch check reduced extra marks to 1,770 and found 230 and 5, respectively. Mark totals count regions, not independent patients.

## Interpretation and limits

Training and threshold selection used designated training and development rows. Previously inspected benchmarks informed the decision to add a higher-sensitivity option and a haemorrhage specialist. The additional 30 DDR images were excluded from fitting and used for follow-up testing within the same dataset. These experiments are exploratory. They are not a prospective clinical study. Some original sources do not expose patient IDs. The app keeps its original default and all previous modes for comparison.

See [grading CSV](Grading_trials.csv), [lesion CSV](Lesion_trials.csv), [validation](PATCH-CHECKS.md) and [reproduction](PATCH-TRAINING.md). Full confusion matrices and validation-selected settings are under model/studies/v30.
