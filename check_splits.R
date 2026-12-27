#!/usr/bin/env Rscript
# Check dependence on the initial partition, keeping the models and RNG for fitting fixed.
# 1. Repeat the original grouped analysis and nine secondary splits.
# 2. Retain every split, not a selected maximum or an artificial larger sample.
# 3. Check the simple rule on 10,000 partitions of each kind without fitting forests.
source("R/design.R")
source("R/policy.R")
s <- build_sessions()$people

one_split <- function(seed) {
  message("Batch split ", seed)
  s$fold <- batch_folds(s, seed)
  fit <- evaluate(s, "batch")
  v <- setNames(fit$values$estimate, fit$values$policy)
  data.frame(seed, t(v), personalized_vs_model = unname(v["personalized"] - v["by_model"]),
             model_first_vs_model = unname(v["model_first"] - v["by_model"]),
             model_first_vs_personalized = unname(v["model_first"] - v["personalized"]),
             model_vs_first = unname(v["by_model"] - v["first"]),
             model_vs_direct = unname(v["by_model"] - v["direct"]),
             gpt_first_folds = sum(fit$allocation$gpt_first),
             llama_first_folds = sum(fit$allocation$llama_first))
}

check <- do.call(rbind, lapply(c(20261225, 41001:41009), one_split))
primary <- subset(read.csv("results/values.csv"), validation == "batch")
stopifnot(max(abs(unlist(check[1, primary$policy]) - primary$estimate)) < 1e-8)
write.csv(check, "results/split_sensitivity.csv", row.names = FALSE)
print(check, digits = 4, row.names = FALSE)

# Subtract each held-out fold's sums and counts from the whole sample.
# The four cells are GPT direct, GPT first, Llama direct, Llama first.
cell <- 2L * s$llama + s$answer_first
# Each accuracy is an integer divided by 1 to 9. The common denominator 2520
# keeps subtraction exact so a tie still selects direct access, as in learn_fold.
stats <- cbind(total = round(2520 * s$accuracy), people = 1)
totals <- rowsum(stats, cell)[rep(1:4, each = 5), ]
departures <- function(fold) {
  train <- totals - rowsum(stats, cell * 5L + fold)
  means <- matrix(train[, "total"] / train[, "people"], nrow = 5)
  c(gpt_first = sum(means[, 2] > means[, 1]), llama_direct = sum(means[, 4] <= means[, 3]))
}

summarize_splits <- function(split, counts) {
  same <- sum(colSums(counts) == 0)
  data.frame(split, partitions = ncol(counts), matching_all_five = same,
             matching_pct = 100 * same / ncol(counts), folds = 5L * ncol(counts),
             gpt_first_folds = sum(counts["gpt_first", ]),
             llama_direct_folds = sum(counts["llama_direct", ]))
}

# Reproduce the exploratory draw order, including first appearance within subject.
blocks <- unique(s[c("subject", "block")])
by_subject <- split(blocks$block, blocks$subject)
set.seed(8675309)
person <- replicate(10000, departures(sample(rep(1:5, length.out = nrow(s)))))
batch <- replicate(10000, departures(shuffle_batches(s$block, by_subject)))
stability <- rbind(summarize_splits("person", person), summarize_splits("batch", batch))
write.csv(stability, "results/rule_stability.csv", row.names = FALSE)
print(stability, row.names = FALSE)
