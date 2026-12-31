# Analysis plan

Written on 1 January 2027, before any run below was started. Seeds 0-2 of the `ssl` and `sup` arms on split 0
were already analyzed (report of December 2026); everything else is new.

## Runs

| Stage | Arms | Seeds, data splits |
|---|---|---|
| 1 | `block0`: clients 1-9 discard class 0 pseudo-labels | seeds 0-2, split 0 |
| 2 | `ssl`, `sup`, `block0` | seeds 3-4, split 0 |
| 3 | `ssl`, `sup`, `block0` | splits 1, 2, 3 with one seed each (0, 1, 2) |
| 4 | `block1` (placebo): clients 1-9 discard class 1 pseudo-labels | seeds 0-2, split 0 |

Within a seed and split, arms share initial weights, client schedule, data split and random draws.
Every arm has its own retrain, trained under the same rule without client 0.

## Outcomes

- **Forget gap:** class 0 test accuracy minus that of the arm's own retrain.
- **Primary 1, training:** mean gap over the ten evaluations from round 150 (less noisy than one round).
- **Primary 2, after unlearning:** gap of the final model after PGA with the original model as labeler.
- Secondary: pseudo-label counts, persistence after client 0's last round, test accuracy, final-round gap,
  gap averaged over the recovery rounds.

## Hypotheses and what would refute them

1. **Propagation causes the excess.** gap(`ssl`) > gap(`block0`) on both primaries.
   Refuted if `block0` keeps at least 75% of the `ssl` gap on primary 1. Between 25% and 75%: partial cause.
2. **It is specific to the forgotten class.** The placebo `block1` keeps at least 75% of the `ssl` gap on primary 1.
3. **Semi-supervised training makes a client harder to forget.** gap(`ssl`) > gap(`sup`) on both primaries.
4. **The labeler re-injects the class.** After PGA on `ssl`: gap(original) > gap(filtered), where "filtered" is the
   original model as labeler with its class 0 pseudo-labels dropped during recovery.
5. **Filtering is a better fix than dropping unlabeled data.** gap(filtered) is no larger than gap(none) + 0.05, with
   higher test accuracy.

## Statistics

Paired differences with 95% t intervals: n = 5 seeds on split 0, and separately n = 4 splits (split 0 enters as the
mean of its seeds). Holm correction over the primary tests of hypotheses 1, 3 and 4. All seeds and splits are
reported. No run is dropped or repeated unless it crashed or a bug is found, and any such case is stated.
