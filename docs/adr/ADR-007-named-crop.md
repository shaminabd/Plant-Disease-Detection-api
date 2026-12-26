# ADR-007: The user may name the crop before the scan
Status: accepted for the midterm
Context: on field photos the model often mixes up diseases of different crops, but the grower usually knows the plant. The PA2 plan already named "ask the user to choose the crop" as the answer to low field accuracy (milestone M2).
Decision: the choice is optional. The model is not changed. If a crop is named, only its classes are compared and their probabilities are scaled to a sum of 1.
1. "No plant on the photo" is checked first, on all classes.
2. If the named crop has less than M = 1% of the probability, the answer is "does not look like the chosen plant" and there is no diagnosis.
3. Otherwise the threshold of ADR-006 (T = 0.55) is used.

M was chosen by a rule written before the test photos were looked at: the highest of seven values that refuses at most 5% of field validation photos (1% refuses 3.4%, 2% refuses 5.6%). Script: `ml/training/crop_choice.py`, one seed.

| | Field test (2,052) | PlantDoc (2,447) |
|---|---|---|
| First answer right, crop not named | 72.1% | 58.0% |
| First answer right, crop named | **85.8%** | **71.2%** |
| Answered / correct among them, not named | 77.1% / 81.3% | 71.5% / 68.0% |
| Answered / correct among them, named | 91.7% / 89.0% | 87.3% / 75.7% |
| A wrong crop named: still gets a diagnosis | 9.5% | 9.9% |

22 of the 23 crops can be chosen. Raspberry has only one class, so there is nothing to compare; its photos are left out here, which is why the first line differs slightly from ADR-003.
Alternatives: always ask for the crop (one more step for everyone, and some users do not know it); one model per crop (22 models to train and keep).
Consequences: the improvement is measured with the right crop named for every photo, so it is the best case. A user who names the wrong crop gets a wrong diagnosis in about 1 of 10 cases. The shown confidence is only a comparison inside the crop. For a crop with two classes the result has two options instead of three.
