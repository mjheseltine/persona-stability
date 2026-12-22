# Persona Stability report

Model: fictional-demo-v1

Recorded 312 / 312; valid 312.

| Diagnostic | Stability (%) | Changed (%) | Matched pairs | Accuracy change (pp) |
|---|---:|---:|---:|---:|
| shuffle | 26.67 | 73.33 | 60 | -13.33 |
| reversal | 41.67 | 58.33 | 12 | -8.33 |
| leave_one_out | 29.17 | 70.83 | 48 | 4.17 |
| repeat | 100.00 | 0.00 | 24 | 0.00 |
| removal | 26.39 | 73.61 | 144 | 2.78 |
| remove_1 | 29.17 | 70.83 | 48 | 4.17 |
| remove_2 | 27.08 | 72.92 | 48 | 6.25 |
| remove_3 | 22.92 | 77.08 | 48 | -2.08 |

Rates use matched valid predictions. Dimension estimates equally weight perturbations with valid pairs; pooled estimates and coverage are in CSV files. Accuracy change is alternative minus full. NA means unavailable. No universal stability threshold is implied.
