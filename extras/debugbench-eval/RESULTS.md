# EMO and OLMoE repair results

Both are base models, run greedy with one sample on 225 held-out DebugBench Python tasks. The reference baseline passes 100%, the unchanged buggy code 0%. Runs finished 18 Oct 2026.

| Run | EMO | OLMoE |
|---|---|---|
| fixer, with demo | 8.89% (20/225), 56% unchanged | 10.67% (24/225), 44% unchanged |
| reviewer then fixer, with demo | 7.56% (17), 54% unchanged | 8.89% (20), 47% unchanged |
| oracle review then fixer | 14.67% (33), 49% unchanged | 14.67% (33), 40% unchanged |
| fixer, no demo | 8.89% (20), 52% unchanged | 10.67% (24), 48% unchanged |
| reviewer then fixer, no demo | 9.78% (22), 52% unchanged | 11.11% (25), 45% unchanged |

The models pass different tasks: with-demo fixer runs share 9 passes, oracle-review runs 19 of 33. Easy bugs are fixed more often than hard ones (no-demo fixer: EMO 13% vs 5%, OLMoE 17% vs 9%). Logic errors stay near zero without the dataset's bug explanation, which lifts EMO from 0% to 21% on them.

## The Reviewer

With the worked example, reviews copy it and do not help: EMO gains 0 passes and loses 3, OLMoE gains 4 and loses 8. Without it, reviewer-then-fixer rises about 2 points, but half the programs still come back unchanged. The oracle rows show the Fixer can use a review that is true.

## Expert activations

Logged on no-demo prompts, over each layer's 16 most-used experts (EMO has 128, OLMoE 64).

| | EMO | OLMoE |
|---|---|---|
| Reviewer vs Fixer, mean per-layer Jaccard | 0.86 | 0.75 |
| Reviewer vs Fixer, union of those experts | 0.95 | 0.99 |
| Reviewer stability across tasks | 0.82 | 0.75 |
| Fixer stability across tasks | 0.79 | 0.69 |

Both roles land on nearly the same experts. EMO's routing is stable across tasks but does not separate the roles.

These runs are the full-expert baseline, not a test of role-restricted experts. A Reviewer that is another completion of the same prompt does not specialize. Next: a review that changes Fixer outcomes, with lower Reviewer-Fixer expert overlap on those tasks.
