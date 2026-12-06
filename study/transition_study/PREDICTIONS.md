# Written before any model call in this study (2026-12-02)

Thesis: research-agent memory must be scored on its edits and its counterfactual futures, not only on current answers.

- P1 (dissociation). Ranking memory designs by history recall differs from ranking them by transition fidelity.
- P2 (latent state error). Among cells whose CURRENT status is reported correctly, a non-trivial share is answered
  wrongly after one hypothetical retraction or correction, and this share differs across designs.
- P3 (decision reversal). A verdict-only memory is close to a typed ledger on current status but falls behind on
  counterfactual updates.
- P4 (edits predict futures). Given a correct current status, a correct support set predicts a correct counterfactual answer.
- P5 (update vs stability). Error is two-sided: some designs miss warranted edits, others make unwarranted ones
  (pushback, search churn, duplicate reports).

Falsifiers. The thesis is weakened if
- F1: recall or current-status accuracy ranks designs identically to counterfactual accuracy;
- F2: the verdict-only design is within noise of the ledger on counterfactuals;
- F3: a correct support set adds nothing to predicting counterfactual correctness beyond current-status correctness.

Every outcome is reported, whichever way it falls. Failed or unparseable calls count as errors, not as missing data.

Pilot note (2026-12-02): a 10-session pilot on seeds 1000-1001 (two models) hit ceiling for a strong model, so difficulty was raised
(20 sessions, 4 claims) and the main study uses disjoint seeds 2000-2011. Predictions above are unchanged; pilot episodes are not pooled.
