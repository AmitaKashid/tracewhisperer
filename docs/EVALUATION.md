# Evaluation

The demo benchmark contains 60 replayed synthetic runs across six failure families:

- cost spike
- retrieval error
- hallucination
- latency regression
- tool failure
- evaluation mismatch

Each benchmark case contains:

- `run_id`
- natural-language question
- expected failure category
- required evidence event sequences

Metrics:

- router accuracy: selected category matches expected category
- citation recall: required evidence sequences are retrieved
- grounded answer rate: answer includes cited evidence lines

Run:

```bash
make demo
python scripts/evaluate_demo.py
```
