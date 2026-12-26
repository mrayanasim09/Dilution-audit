# Hand trace of a small MDP (gate G4)

**Result: passed.** The six sums, the six decisions, the six final costs and the average on paper are the same as those of the package.

Six events with three updates (CDMs) each. H is a bin with a high Pc, L one with a low Pc. "Burn" is the cost of a burn at that update, "Never" the cost if no burn ever happens.

| Event | Weight | Bin at CDM 1, 2, 3 | Burn at CDM 1, 2, 3 | Never |
|---|---|---|---|---|
| A | 1 | H H H | 4, 5, 8 | 10 |
| B | 1 | H H L | 4, 6, 3 | 1 |
| C | 1 | H L L | 5, 3, 3 | 0 |
| D | 2 | L L H | 3, 4, 6 | 9 |
| E | 1 | L H H | 3, 4, 7 | 8 |
| F | 1 | L L L | 5, 2, 2 | 0 |

The policy is found backwards, from CDM 3 to CDM 1. A bin burns if the sum of weight × (burn − cost of going on) over its events is below 0.

| | H | L |
|---|---|---|
| CDM 3 | −9, burn | +7, wait |
| CDM 2 | −1, burn | +1, wait |
| CDM 1 | +2, wait | −2, burn |

Final costs: A 5, B 6, C 0, D 3, E 3, F 5. The weighted sum is 25, and 25 / 6 events is 4.17.

Traced on paper by the author on 2026-12-26 ([page 1](g4_hand_trace_1.jpg), [page 2](g4_hand_trace_2.jpg)). The code and its test already existed then. `test_g4_three_epoch_example` in [`tests/test_mdp.py`](../tests/test_mdp.py) checks the same table on every push, and `test_g4_two_epoch_closed_form` checks a case with a known formula.
