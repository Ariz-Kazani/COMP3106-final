# Urgency Labeling Guidelines

Quick rules so all three of us label `data/incidents.csv` the same way.

## Allowed labels

Only use `urgent` or `non_urgent`. Do not put `ESCALATE` or `uncertain` in the CSV. Escalation is an output of the model (the reject option in `triage.py`), not a class label.

## When to label `urgent`

Use `urgent` if someone is in immediate danger, hurt, or needs emergency dispatch right away:
- active violence, weapons, shootings, stabbings, assaults, domestic fights in progress, or threats to kill someone
- medical emergencies like not breathing, unconscious, choking, chest pain, seizure, overdose, heavy bleeding, labor/birth, head injury, or suicide attempt
- fires, explosions, gas leaks, bad car crashes, drowning, trapped people, plane or train crashes
- break-ins, robberies, or kidnappings happening right now, or a missing young child
- finding a dead body or severe injury

If a call starts out calm and turns serious halfway through (like a dispute where shots get fired later), mark it `urgent`.

## When to label `non_urgent`

Use `non_urgent` when nobody is hurt or in immediate danger:
- store/restaurant order complaints or civil disputes with no violence
- wrong numbers, pocket dials with no distress, or general questions
- minor past property issues (stolen bike from last week, recovered purse, locked keys in car, road debris)
- traffic delays, noise complaints, parking issues, or nuisance calls
- someone calmly turning themselves in for an older offense with no weapon or threat

## Empty transcripts

If a row has basically no info (for example just `"Hello, 911."`), leave `label` empty so `load_data` in `triage.py` drops it.

## Borderline cases

- When unsure, lean toward `urgent` if there is any mention of injury, a weapon, someone crying for help, or a missing child. Missing a real emergency is way worse than an extra dispatch.
- Keep negation words (`not`, `no`, `can't`) untouched in the text since "not breathing" vs "no injuries" changes the whole call.
- Missing kids are `urgent`. An adult who hasn't checked in yet where the caller is just asking how long to wait before filing a report (with no sign of foul play) is `non_urgent`.
- If the HF dataset includes random non-call audio like a legislative hearing or an answering machine loop, label it `non_urgent`.

## Synthetic examples

Since almost all HF calls are emergencies, we add synthetic rows straight into `data/incidents.csv` for normal non-emergencies, vague calls, and some extra urgent phrasings:
- use `source = synthetic`, `is_synthetic = 1`, and IDs like `synth_0000`, `synth_0001`, etc.
- write every row from scratch (no copy-pasted templates or near-duplicates) so train and test don't leak similar examples
- keep `source` and `is_synthetic` in the CSV so `run_experiments.py` can score real HF calls on their own (synthetic rows are never used as test data)

