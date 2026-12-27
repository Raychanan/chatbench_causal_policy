#!/usr/bin/env Rscript
# Compare immediate assistance with an independent attempt before AI assistance.
# 1. Verify ChatBench and summarize the randomized arms.
# 2. Fit one session-level policy per training fold and score the held-out users.
# 3. Save aggregate estimates, fold checks and figures. Run from the repository root.
source("R/design.R")
source("R/policy.R")

for (path in c("data", "results", "figures")) dir.create(path, showWarnings = FALSE)
save_table <- function(table, name) {
  write.csv(table, file.path("results", paste0(name, ".csv")), row.names = FALSE)
}

sample_data <- build_sessions()
s <- sample_data$people
flow <- sample_data$flow
arms <- aggregate(cbind(accuracy, prior, confidence) ~ model + condition, data = s, mean)
save_table(merge(flow, arms, by = c("model", "condition")), "sample")
save_table(sample_data$folds, "folds")
effects <- observed_effects(s)
save_table(effects, "effects")
by_arm <- function(d) c(person = mean(d$accuracy), assisted_answer = weighted.mean(d$accuracy, d$n),
                         balanced_models = mean(tapply(d$accuracy, d$model, mean)))
rates <- 100 * sapply(split(s, s$condition), by_arm)
save_table(data.frame(unit = rownames(rates), first = rates[, "answer-first"],
                      direct = rates[, "direct-to-AI"],
                      difference_pp = rates[, "answer-first"] - rates[, "direct-to-AI"]), "weighting")

runs <- lapply(c("batch", "person", "retrospective"), function(v) evaluate(s, v))
combine <- function(name) do.call(rbind, lapply(runs, "[[", name))
results <- combine("values")
contrasts <- combine("contrasts")
save_table(results, "values")
save_table(contrasts, "contrasts")
save_table(combine("allocation"), "decisions")
save_table(combine("gains"), "fold_gains")
writeLines(c("1 = direct to AI, 2 = answer first. Left branches use <= the split value.",
             "llama: 0 = GPT-4o, 1 = Llama-3.1-8B. Retrospective scores are diagnostics only.", "",
             head(unlist(lapply(runs, "[[", "rules")), -1)), "results/trees.txt")
print(subset(results, validation == "batch"), digits = 4, row.names = FALSE)
print(subset(contrasts, validation == "batch"), digits = 4, row.names = FALSE)
source("R/figures.R")
draw_figures(arms, effects, results, contrasts)
