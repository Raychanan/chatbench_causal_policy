# Reproduction Notes

This document records the sample construction, estimation equations, uncertainty calculations, and output schemas for this independent secondary analysis of the [ChatBench experiment](https://aclanthology.org/2025.acl-long.1262/) by Serina Chang, Ashton Anderson, and Jake M. Hofman (ACL 2025). The analysis asks which interface to assign for an entire AI-assisted session while holding the assigned LLM fixed. It does not route across LLMs, switch interfaces between questions within a session, or evaluate response time.

## Run from the Repository Root

```bash
Rscript -e 'renv::restore(prompt = FALSE)'
Rscript run.R
Rscript check_splits.R
```

Tested with R 4.4.2. The third command runs the split-sensitivity and rule-stability checks. R packages and versions are pinned in `renv.lock`. On macOS, source builds of `policytree` require the Xcode Command Line Tools. If `clang` reports a missing `cmath` header with the macOS 15 SDK, prefix the restore command with `SDKROOT="$(xcrun --show-sdk-path)" CPLUS_INCLUDE_PATH="$(xcrun --show-sdk-path)/usr/include/c++/v1"`.

The first run downloads the authors' [filtered participant answers and AI-only scores](https://huggingface.co/datasets/microsoft/ChatBench/tree/ad14137b4904b4a54d0caf86479ff28e68d27be9) into the Git-ignored `data/` directory under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [`R/design.R`](R/design.R) verifies the `SHA-256` checksums, aggregates trials to the participant level, and constructs the analysis features. No model calls, credentials, or dialogue transcripts are needed.

## Estimation

The [original preregistration](https://aspredicted.org/n84n-sn3f.pdf) describes the randomized assignments. Chang, Anderson, and Hofman (2025) reported how the gap between `GPT-4o` and `Llama-3.1-8B` varied by interface. The offline policy-learning evaluation here is an exploratory secondary analysis rather than part of that preregistration, and observed arm means were known before the policy classes were specified.

- **Unit.** Of 643 participants with records in the filtered release, 630 contributed Phase 2 AI-assisted answers. Each participant's outcome is their mean accuracy across available Phase 2 AI-assisted answers, excluding the unaided initial guesses unique to the `answer-first` arm. A complete-session check restricts to the 620 participants with all nine Phase 2 answers. In `results/sample.csv`, accuracy, prior warm-up accuracy, and confidence range from zero to one.
- **Target.** Give each LLM half the total weight and weight each participant equally within their assigned LLM. The unweighted participant mean difference, the answer-weighted difference, and the equal-model-share difference appear in `results/weighting.csv`. `results/effects.csv` reports participant-level linear contrasts in percentage points with HC2 standard errors, where the interaction equals the `answer-first` effect under `Llama-3.1-8B` minus the effect under `GPT-4o`. Adjusted estimates control for question block, Phase 1 unaided accuracy, and mean confidence.
- **Inputs.** The simple model rule sees only the assigned LLM. Policy trees observe the assigned LLM, task subject, accuracy across three unaided Phase 1 warm-up questions, and mean confidence across those three questions (mapping confidence ratings to `0`, `0.5`, and `1`, averaging non-missing ratings). A separate retrospective diagnostic adds the assigned LLM's standalone benchmark accuracy across the nine scheduled Phase 2 items, which requires graded reference answers and is excluded from live deployment candidates.
- **Splits.** Shuffle question blocks within each subject (`seed = 20261225`) and assign blocks across five folds. Each of the 33 blocks contains 12 distinct MMLU questions, and each participant belongs to a single block, so neither participants nor questions cross fold boundaries (`results/folds.csv`). A secondary person-level split permutes participants directly while allowing shared questions across folds.
- **Learning.** Compare `always-direct` and `always-first` against learned rules. The model rule selects the interface with higher observed training-fold mean accuracy within each LLM, breaking exact ties toward direct access. The unrestricted personalized tree optimizes out-of-bag doubly robust rewards from honest regression and causal forests (`2,000` trees each, known randomization propensity `0.5`), weighted to balance the two LLMs, with maximum depth `2` and at least `50` training participants per leaf.
- **Model-first check.** Inspecting the unrestricted trees showed that three of five training folds never split on model identity. As a follow-up diagnostic, I added a structured tree that fixes the root split by LLM and allows at most one depth-1 split within each model branch under the same doubly robust training rewards and `50`-participant minimum leaf size. Model weights are constant within each branch. See [`R/policy.R`](R/policy.R) and [`results/trees.txt`](results/trees.txt) for all fitted rules.
- **Scoring.** On each held-out fold, let `m` denote the forest-predicted marginal accuracy and `t` the predicted `answer-first` treatment effect, giving fitted arm outcomes `m - t/2` (direct) and `m + t/2` (answer first). For a policy's recommended action `a`, the cross-fitted augmented inverse propensity weighting (AIPW) score equals its fitted outcome plus twice the observed residual when the participant's randomized arm matches `a`, and the fitted outcome alone otherwise. All five policies are scored against the same held-out nuisance predictions. Individual AIPW scores can fall outside `[0, 1]`.

## Paired Uncertainty

Each policy's value and each pairwise policy contrast is aggregated across all five held-out test folds at an equal `50:50` model mix, using within-participant score differences for paired contrasts (`personalized` minus `by_model` as primary).

- **Participant intervals (`se`, `lower`, `upper`).** Because randomization occurred at the participant level, divide the sample variance of held-out scores (or paired score differences) within each LLM by that LLM's participant count. The standard error is half the square root of the sum of the two within-LLM variances, matching HC2 for the equally weighted mean of the two LLM averages, with a `t` reference on `628` degrees of freedom.
- **Block-clustered sensitivity intervals (`batch_se`, `batch_lower`, `batch_upper`).** Center each score within LLM, weight by `0.5` divided by that LLM's participant count, sum within each of the `33` question blocks, and compute the cluster-robust standard error across the `33` blocks (`33/32` finite-cluster adjustment, `t` reference on `32` degrees of freedom).

Both intervals quantify variation in held-out scores across the released study rather than re-learning variance across hypothetical new experiments.

## Output Map

- [`results/values.csv`](results/values.csv) reports estimated held-out accuracy in percent and the share of participants assigned `answer-first` within each LLM (`batch` primary, with `person` and `retrospective` sensitivity rows). [`results/decisions.csv`](results/decisions.csv) counts participants for whom a tree recommends a different interface than the simple model rule.
- [`results/contrasts.csv`](results/contrasts.csv) reports paired differences (policy minus comparator) in percentage points from unrounded estimates. In Figure 2, the two uniform policies are displayed relative to the model rule, reversing both signs and interval endpoints.
- [`results/fold_gains.csv`](results/fold_gains.csv) compares training-fold out-of-bag doubly robust objective gains against held-out test-fold AIPW gains relative to the model rule in each fold.
- [`results/split_sensitivity.csv`](results/split_sensitivity.csv) reports held-out policy values across the primary batch partition and nine additional five-fold block partitions with forest seeds held fixed.
- [`results/rule_stability.csv`](results/rule_stability.csv) evaluates the simple model rule across `10,000` person partitions and `10,000` block partitions (`seed = 8675309`), counting how often all five training folds select direct access for `GPT-4o` and `answer-first` for `Llama-3.1-8B` (using exact `1/2520` rational arithmetic so tie handling matches `learn_fold`).
- [`figures/01_interface_effects.png`](figures/01_interface_effects.png) and [`figures/02_policy_values.png`](figures/02_policy_values.png) (plus matching `.pdf` vector files) display the randomized arm contrasts and held-out policy comparisons.
