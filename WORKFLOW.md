# RetinaAI V1.0 | Workflow checks

This local research release focuses on the difference between a model estimate, a clinician's review and an active appointment. All original trained model files and grade thresholds are preserved. You can use it without Colab.

## Five fixes

| Workflow | Original behavior | Corrected behavior |
| --- | --- | --- |
| Patient copy | A corrected eye could still show only the AI grade. | The approved grade appears first for each captured eye. The AI estimate and uncertainty appear separately. A blank grade, an ungradable eye and a missing image have distinct labels. |
| Visits on reports | A completed follow-up could return through the original review date. A closed referral could appear active. | Both copies use the earliest pending follow-up and active referrals. The patient copy shows the next active referral and indicates any others. Clinical copies include up to three active referrals and indicate any others. The archive preserves the full history. |
| Encrypted consultation | A previously prepared file could remain available after consent changed. | Download and folder release check current account access, both consents, case, packet and a 20-minute expiry. Withdrawing either consent invalidates that grant even after consent is restored. |
| Age-only registration | Matching name and age could bypass the duplicate warning. | Matching names ignore repeated spaces and case. A matching age prompts a check if at least one birth date is missing. Staff can override after checking identity. The form retains input on warning and resets after saving. |
| Clinical evidence | The PDF omitted newer overlays and region counts. | An evidence page for each applicable eye shows stored counts, tiny subsets and up to six selected maps. Unavailable counts are distinct from zero. All saved layers remain in the app. |

## Other improvements

- **New screening** shows both Ensemble and Mild review estimates when using a local Specialist, Ordinal or Ensemble grader. Disagreement prompts independent review. These modes share underlying models. The selected score stays unchanged. Older records retain the evidence captured at the time.
- **Validation** shows exact five-grade accuracy, mild misses, normal images called mild, and per-grade recall and precision. The JSON export includes these fields for eligible sites. A missing denominator appears as a dash or JSON null.
- **Reports** reads the latest saved review and appointments on download, even from an older tab. A previously issued PDF remains a historical snapshot. An exact receipt confirms its bytes only.
- **Referrals** saves provider details and status in one transaction. Calendar export rechecks pending status and reminder permission at download.
- **Consultations** checks the new comparison grades and count ranges when opening an encrypted file. A blocked download in an old tab can show Streamlit's generic file-generation error. Reopen Consultations and check consent. Reconfirm permission before preparing a new file. Already downloaded or sent files cannot be recalled.

## Model comparison

These CPU checks replayed 830 previously evaluated images from RetinaMNIST, APTOS and IDRiD. They cover a subset of the older benchmark. Every five-by-five confusion matrix matched Ensemble exactly.

| Mode | Reference correct | Replay correct | Exact accuracy | Mild correct out of 89 |
| --- | ---: | ---: | ---: | ---: |
| Mild specialist | 552 | 552 | 66.51% | 27 |
| Ordinal Hierarchical | 555 | 555 | 66.87% | 28 |
| Ensemble | 564 | 564 | 67.95% | 24 |
| Ensemble Mild review | 556 | 556 | 66.99% | 45 |

On this subset, switching from Ensemble to Mild review increased normal images called mild from 4 to 27. Mild images called normal fell from 34 to 23. These trade-offs are why the two results are shown separately.

On the same 27 IDRiD lesion test photographs, the Region detector reproduced the stored counts and metrics. A tiny reference region covers one to six pixels on the evaluation mask.

| Lesion | Matched | Extra marks | Missed | Tiny regions matched | Region F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Microaneurysms | 682 | 629 | 361 | 145 / 276 | 57.94% |
| Haemorrhages | 357 | 602 | 161 | 0 / 7 | 48.34% |

The historical [full comparison](COMPARISON.md) reported 70.59% exact accuracy for Ensemble on 7,962 images, including 24 of 533 mild cases. It scored 26.04% on external FDR26. Those full cohorts were not rerun for Ensemble. The 830-image subset has a different composition. Comparing 67.95% with 70.59% would mix different test sets.

**90% accuracy remains unachieved.** No new training, clinical validation or improvement in small-lesion detection is claimed. Use only for research with authorized, de-identified data. See [validation details](WORKFLOW-CHECKS.md) and [replayed counts](test_replay29.json).
