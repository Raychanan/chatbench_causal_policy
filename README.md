# Personalizing When Users Consult AI: A ChatBench Reanalysis

Should users be required to try answering a question on their own before consulting a large language model (LLM)? Once a system knows which LLM they will use, can it improve final accuracy by tailoring the interface to the task subject and to their accuracy and confidence on a short warm-up quiz?

Using data from the randomized [ChatBench experiment](https://aclanthology.org/2025.acl-long.1262/) by Serina Chang, Ashton Anderson, and Jake M. Hofman (ACL 2025), I evaluated whether personalization could improve interface assignment. Personalized policy trees outperformed a simple rule based solely on the assigned LLM on the training objective in all five folds. Yet when tested on new users and new questions, they lost to the simple rule in all ten data splits.

## A Near-Zero Average Masks Opposite Effects Across Models

![Interface effects across models](figures/01_interface_effects.png)

In the experiment, 630 participants with Phase 2 AI-assisted responses (5,619 assisted final answers across math, moral reasoning, and physics) were randomly assigned at the session level to one of two LLMs (`GPT-4o` or `Llama-3.1-8B`) and one of two interfaces: asking the AI directly (`direct-to-AI`) or submitting an unaided initial answer before consulting the AI (`answer-first`). To compare final assisted performance on equal footing, the analysis evaluates only Phase 2 AI-assisted answers and weights both models equally.

With equal weight given to each LLM, requiring users to answer first improved average accuracy by just 0.36 percentage points, yet the effect went in opposite directions across models. Assisted accuracy fell by 2.40 percentage points with `GPT-4o` and rose by 3.11 points with `Llama-3.1-8B`, a difference of 5.51 percentage points in treatment effects (participant-level HC2 95% interval +0.01 to +11.02). That divergence persisted after adjusting for question block, warm-up accuracy, and confidence (+5.71 points) and among the 620 participants who completed all nine items (+5.15 points). Should the interface depend only on the underlying LLM, or should it also adapt to individual users?

## Offline Policy Learning: When Personalization Overfits

![Held-out policy values across five assignment rules](figures/02_policy_values.png)

To test whether learned assignment rules generalize to new users and new items, I ran five-fold cross-validation grouped by the experiment's 33 disjoint subject-by-batch question blocks so neither participants nor MMLU questions crossed fold boundaries. Beyond the assigned LLM, personalized policies could use task subject alongside a participant's accuracy and mean confidence across three unaided Phase 1 warm-up questions. I learned assignment rules on each training fold with causal forests (`grf`) and shallow policy trees (`policytree`), then scored all candidate policies on held-out folds via cross-fitted augmented inverse propensity weighting (AIPW).

Personalized policy trees outperformed the simple LLM rule in every training fold, yet consistently underperformed it on held-out data. In all five primary folds, the simple rule learned the same assignment: direct access for `GPT-4o` and answering first for `Llama-3.1-8B`. That exact assignment emerged across all five folds in 99.92% of [10,000 random block partitions](results/rule_stability.csv).

The unrestricted trees improved the training objective by 1.12 percentage points on average, yet inspecting the [fitted trees](results/trees.txt) reveals a clear pattern. Even with LLM identity available alongside user and subject features, all five trees split on users' self-reported warm-up confidence, whereas only two split on the underlying LLM. Those trees recommended a different interface from the simple rule for 40.5% of participants (255 of 630), lowered estimated held-out accuracy by 1.26 percentage points in the primary split (75.02% vs. 76.28%), and trailed the simple rule across [all ten block partitions](results/split_sensitivity.csv).

Forcing the policy tree to split on the underlying LLM first (`Model-first tree`) recovered most of that out-of-sample loss. Fixing the root split by LLM while still allowing each model branch to split on user or subject features raised primary held-out estimated accuracy from 75.02% to 75.94%, closing 73% of the gap to the simple LLM rule and outperforming the unrestricted tree in all ten block partitions. Nine of the ten model-specific branches split further, and all nine used warm-up confidence in the same way: users with lower confidence were asked to answer first.

In this experiment, knowing which LLM powers the session carried more value for interface assignment than personalizing on short warm-up measures of user skill or confidence. Matching the interface to the LLM achieved the highest held-out estimated accuracy (76.28%), above assigning everyone to direct AI access (74.85%) or everyone to answer first (75.18%, paired intervals in Figure 2). Although both tree designs repeatedly selected user confidence, using it to personalize the interface did not consistently improve accuracy beyond the model-specific default.

## Quick Start

Run the three commands below from the repository root to reproduce all tables and figures from scratch (verified under `R 4.4.2`):

```bash
Rscript -e 'renv::restore(prompt = FALSE)'
Rscript run.R
Rscript check_splits.R
```

On first run, `run.R` automatically downloads the pinned CC BY 4.0 participant response file and AI-alone benchmark scores from Hugging Face and verifies their `SHA-256` checksums. No API keys or external credentials are required. `check_splits.R` runs the ten-partition block sensitivity check and the 10,000-partition rule stability check.

## Repository Structure

- [`run.R`](run.R) executes data verification, randomized arm contrasts, five-fold block policy learning, cross-fitted AIPW evaluation, and figure rendering.
- [`check_splits.R`](check_splits.R) repeats five-fold policy learning across ten block partitions with fixed forest seeds and tests simple-rule stability across 10,000 person and block resplits.
- [`R/design.R`](R/design.R) downloads the pinned public inputs, checks `SHA-256` hashes, aggregates session-level warm-up covariates and Phase 2 assisted accuracy, and constructs leak-free block folds.
- [`R/policy.R`](R/policy.R) implements causal-forest doubly robust reward estimation, unrestricted depth-2 policy trees, `Model-first` structured trees, and paired participant-level and batch-clustered AIPW intervals.
- [`R/figures.R`](R/figures.R) renders both vector PDF and 200-DPI PNG figures ([`figures/01_interface_effects.png`](figures/01_interface_effects.png) and [`figures/02_policy_values.png`](figures/02_policy_values.png)).
- [`results/trees.txt`](results/trees.txt) and [`results/split_sensitivity.csv`](results/split_sensitivity.csv) record the exact fitted tree splits across folds and held-out policy values across all ten block partitions (with full tables in [`results/`](results/)).
- [`REPRODUCE.md`](REPRODUCE.md) documents sample construction, equal-model target weighting, AIPW scoring formulas, paired uncertainty derivations, and macOS build notes.

## Data Source and Citation

This repository is an independent secondary analysis of public experimental data released under CC BY 4.0 by:

- Serina Chang, Ashton Anderson, and Jake M. Hofman. 2025. "[ChatBench: From Static Benchmarks to Human-AI Evaluation](https://aclanthology.org/2025.acl-long.1262/)." *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 26009-26038.
