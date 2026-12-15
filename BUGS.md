
# Bugs Fixed – Task 4

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold() | Probability equal to threshold was classified as 0. | Used > instead of >=. | Changed > to >=. | Starter test failed for probability 0.5. |
| 2 | encode_labels() | Uppercase answers and extra spaces caused KeyError. | Original code did not normalise input strings. | Used strip() and lower() before dictionary lookup. | Test with "Yes", " no ", "YES" and "No". |
| 3 | split_and_scale() | Test data influenced the scaling process. | Scaler was fitted before splitting the dataset. | Split first and fit scaler only on training data. | Training data mean test failed. |
| 4 | confusion_counts() | False positive and false negative counts were incorrect. | Incorrect conditions incremented the wrong counters. | Corrected the FP and FN assignments. | Expected (3, 1, 2, 2), but received (3, 2, 1, 2). |
| 5 | precision_recall() | Division by zero caused an error. | No checks for zero denominators. | Return 0.0 when the denominator is zero. | Zero-division test raised ZeroDivisionError. |
| 6 | f1() | F1-score returned an incorrect value. | Used arithmetic mean instead of harmonic mean. | Applied the correct harmonic mean formula. | Test expected 0.667 but received 0.75. |
