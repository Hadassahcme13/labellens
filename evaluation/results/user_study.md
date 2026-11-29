| | Manual | AI-assisted (matched) | AI-assisted (all) |
|---|---|---|---|
| Images | 5 | 5 | 11 |
| Insects (ground truth) | 117 | 104 | 498 |
| Active time (min) | 15.0 | 7.0 | 22.4 |
| Seconds per insect | 7.68 | 4.03 | 2.70 |
| Boxes drawn by hand / insect | 98% | 1% | 5% |
| Precision | 0.917 | 0.900 | 0.942 |
| Recall | 0.855 | 0.865 | 0.876 |
| F1 | 0.885 | 0.882 | 0.907 |
| Species correct (matched boxes) | 98.0% | 100.0% | 100.0% |

Speed-up per insect: 1.91x (matched), 2.85x (all). Matching at IoU >= 0.3. Time model: draw 7.8 s, review 2.3 s.