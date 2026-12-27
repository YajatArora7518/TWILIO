# Remaining Model Failures Classification (`06bc095`: 10 / 200)

All **10** remaining failures out of **200** on the frozen Stage B benchmark are classified below (valid-format wrong answers are strictly separated from format/repetition failures).

## 1. Genuine Model Reasoning Errors (`8 / 10` — Format Valid `fmt=True`)

| ID | Category | Expected | Extracted | Latency (ms) | Notes |
|---|---|---|---|---:|---|
| `AUD-FC-24` | `multi_constraint_flight` | `D` | `A` | 6,816.8 | Model arithmetic/comparison error (valid format) |
| `AUD-OP-02` | `optimization_scheduling` | `B` | `C` | 1,543.5 | Shortest-path / ordering error |
| `AUD-OP-03` | `optimization_scheduling` | `D` | `B` | 1,968.8 | DAG ordering error |
| `AUD-OP-06` | `optimization_scheduling` | `D` | `B` | 1,506.9 | Shortest-path / ordering error |
| `AUD-OP-14` | `optimization_scheduling` | `C` | `B` | 1,676.7 | Shortest-path / ordering error |
| `AUD-OP-15` | `optimization_scheduling` | `A` | `C` | 789.9 | DAG ordering error |
| `AUD-OP-23` | `optimization_scheduling` | `D` | `B` | 2,119.4 | DAG ordering error |
| `AUD-OP-24` | `optimization_scheduling` | `C` | `D` | 1,725.8 | Shortest-path / ordering error |

*In normal production routing, `multi_constraint_flight` and structured optimization are solved deterministically by `app/reasoning.py` (100/100 on Stage C).*

## 2. Repetition Detection Aborts (`2 / 10` — Format Invalid `fmt=False`)

| ID | Category | Expected | Latency (ms) | Notes |
|---|---|---|---|---|
| `AUD-FC-02` | `multi_constraint_flight` | `A` | 10,054.1 | `ffk=repetition_loop` |
| `AUD-FC-15` | `multi_constraint_flight` | `D` | 8,175.8 | `ffk=repetition_loop` |

## 3. Zero Failures Observed In

- **Timeouts / provider errors:** `0`
- **Answer extraction errors:** `0`
- **Context overload / truncation:** `0`
- **Recovery errors:** `0`
- **Exceptions:** `0`
