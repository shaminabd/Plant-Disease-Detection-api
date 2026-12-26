# ADR-006: Reject instead of guessing
Status: accepted for the midterm; updated for the second model (ADR-003); limits to be checked on real bad photos (DR-09)
Context: about 4 of 10 PlantDoc photos get a wrong first answer, so a wrong confident answer is the main danger (FR-08 to FR-10).
Decision, in this order:
1. Dark: mean brightness below 35 of 255. Blurred: variance of the Laplacian below 25 at 256 px.
2. "No plant on the photo" is an extra output of the model (decision D-5, option b), trained on ordinary photos. In the code it is still called `not_a_leaf`. Fruits and ears are accepted.
3. Confidence below T = 0.55, after temperature scaling. T is the lowest value with at least 80% correct answers among the answered field validation photos.

| 200 photos of each kind | Rejected |
|---|---|
| Good lab photos | 4.5% |
| Kinds of objects not seen in training | 98.5% (3 of 200 got a diagnosis) |
| Blurred (made from good photos) | 100% |
| Dark (made from good photos) | 100% |
| Field test photos | 24% |
| PlantDoc photos | 34% |

| The confidence rule on all photos | Answered | Correct among the answered |
|---|---|---|
| Field test (2,072) | 77.3% | 81.4% |
| PlantDoc (2,566) | 72.2% | 69.1% |
| PlantDoc, first model with T = 0.95 | 21.7% | 57.6% |

History: the rule was changed twice. "At least 90% correct on laboratory validation photos" chose T = 0.30 and rejected almost nothing. "Highest T that answers 95% of laboratory validation photos" gave 0.95 and rejected most field photos. The present rule was written down before the first training on field photos and uses only field validation photos.
Alternatives: a separate plant detector (one more model); a higher T (T = 0.75 gives 86% correct on validation, but answers only 60%).
Consequences: on PlantDoc 3 of 10 answers are still wrong, so the 80% goal does not carry over to every kind of photo. The interface says "may be wrong" and shows three options. The artificial dark and blurred photos are strong cases; slightly blurred real photos are not tested.
