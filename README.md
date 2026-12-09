# COMP 3106 Final Project: 911 Call Screening (Group 180)

Group members: Ariz Kazani, Rayhaan Farooq, Nicolas Cunderlik.

Given a caller's description of an incident, the system returns `URGENT`, `NON_URGENT`, or
`ESCALATE` when it isn't confident enough so a human operator can review the call. Missing a real
emergency is the worst mistake.

```bash
cd project
pip install -r requirements.txt
python -m pytest            # 11 tests
python run_experiments.py   # writes results/ (about 10 s)
python predict.py           # interactive demo; add --cost-esc 0.2 to turn the escalation band on, --top-k 8 for more terms
```

| File | Purpose |
|---|---|
| `project/triage.py` | Data loading, metrics, screening models, and 5-fold CV |
| `project/run_experiments.py` | Runs all experiments and writes `results/summary.md`, CSVs, and `cost_sweep.png` |
| `project/predict.py` | Interactive CLI demo showing the decision, `p(urgent)`, top words, and nearest labelled calls |
| `project/prepare_data.py` | Downloads the Hugging Face transcripts for labelling, or prints the dataset breakdown |
| `project/data/incidents.csv` | 516 real calls ([`spikecodes/911-call-transcripts`](https://huggingface.co/datasets/spikecodes/911-call-transcripts), caller turns only, labelled under `docs/urgency_labeling_guidelines.md`) + 120 synthetic rows |

## Method

- **Systems:** `always_urgent` (baseline); `knn3_similarity` (our earlier 3-NN cosine baseline);
  `logreg` (TF-IDF 1-2 grams + logistic regression); `logreg_balanced` (class-weighted);
  `logreg_cost_reject` (two thresholds on `p(urgent)` tuned to minimize expected cost, escalating
  calls in between).
- **Costs:** missing an emergency costs 10, a false dispatch costs 1, and escalating to a human
  costs 0.5.
- **Validation:** stratified 5-fold CV on label × source, so every call is scored out-of-fold.
  Synthetic rows are **training only**; all metrics are computed on the 516 real calls (486 urgent,
  30 non-urgent). Thresholds are tuned with inner CV on the training folds, and non-urgent recall is
  reported with 95% Wilson intervals so a model that never predicts `NON_URGENT` stands out.

## Results (real calls, out-of-fold; full tables in `project/results/summary.md`)

| System | Unsafe FNR | Non-urgent recall | Escalation | Cost / call | AUC |
|---|---|---|---|---|---|
| always_urgent | 0.0% | 0.0% [0.0, 11.4] | 0.0% | 0.058 | n/a |
| knn3_similarity | 0.4% | 3.3% [0.6, 16.7] | 13.8% | 0.146 | n/a |
| logreg | 0.0% | 0.0% [0.0, 11.4] | 0.0% | 0.058 | 0.896 |
| logreg_balanced | 1.0% | 13.3% [5.3, 29.7] | 0.0% | 0.147 | 0.901 |
| logreg_cost_reject | 0.0% | 0.0% [0.0, 11.4] | 0.0% | 0.058 | 0.901 |

1. **Nothing beats "always urgent" at the default costs.** Because 94.2% of real calls are urgent,
   the lowest-cost policy at `esc = 0.5` is to never auto-dismiss. The earlier 3-NN system's low
   unsafe FNR came mostly from escalating or predicting urgent almost everywhere.
2. **The reject band helps once operator review is cheaper.** At `esc = 0.2`, `logreg_cost_reject`
   escalates 7.2% of real calls, catches 14 of the 30 non-urgent calls, and misses 0 emergencies
   (cost 0.045 vs 0.058). At `0.1`, it escalates 20.0% and catches 24 of 30 (`results/cost_sweep.png`).
3. **The synthetic rows do not help.** Synthetic rows are short (22-51 words vs ~200 for real calls)
   and 80% non-urgent, so a 60-word length rule alone gets 87.9% accuracy overall. Training
   `logreg_balanced` without synthetic rows keeps similar AUC (0.906 vs 0.901) at half the cost
   (0.074 vs 0.147).

## Changes from the proposal

| Proposal | Final | Why |
|---|---|---|
| LR vs cost-sensitive LR | `logreg`, `logreg_balanced`, `logreg_cost_reject` | Matches the comparison in the proposal |
| Hand-set confidence threshold | Thresholds tuned from stated costs | Escalation band follows directly from the cost matrix |
| Train/test split | Stratified 5-fold CV, real calls only | More reliable evaluation with only 30 real non-urgent calls |
| Precision, F1, accuracy | Unsafe FNR, non-urgent recall, cost/call, AUC | With 94.2% urgent calls, `always_urgent` gets 94.2% accuracy and 0.970 F1, which hides failures on non-urgent calls |
| `uncertain` label | Dropped as a label; `ESCALATE` is a model output | Mixing ambiguous calls with model uncertainty left too few examples |

## Limitations

There are only 30 real non-urgent calls, so the recall intervals are wide. Each call was labelled by
one person without measuring inter-annotator agreement. Also, scikit-learn's default TF-IDF token
pattern splits on apostrophes and drops single-character tokens, so contractions like `"can't"` lose
their negation (`"can't breathe"` becomes `"breathe"`) even though `"not"` and `"cannot"` are kept.
Because the transcripts are real 911 calls, the demo masks phone numbers and we omit raw transcripts
from the README.
