# Learn one interface decision per person while keeping the assigned model fixed.
# 1. Estimate training rewards out of bag and fit the policies.
# 2. Use external predictions to score all rules on the same held-out users.
# 3. Compare rules with paired scores at a 50:50 model mix, including a model-first check.

# Columns are immediate AI (0) and answer first (1). The propensity is known.
action_scores <- function(y, w, marginal, tau) {
  mu <- cbind(direct = marginal - tau / 2, first = marginal + tau / 2)
  mu + 2 * cbind(1 - w, w) * (y - mu)
}

learn_fold <- function(s, X, test, seed, trees = 2000) {
  train <- !test
  x <- X[train, , drop = FALSE]
  y <- s$accuracy[train]
  w <- s$answer_first[train]
  model <- s$model[train]
  means <- tapply(y, list(model, w), mean)
  default <- as.integer(means[, "1"] > means[, "0"])
  names(default) <- rownames(means)

  marginal <- grf::regression_forest(x, y, num.trees = trees, seed = seed, num.threads = 2)
  cf <- grf::causal_forest(x, y, w, Y.hat = predict(marginal)$predictions, W.hat = .5,
                           num.trees = trees, seed = seed + 100L, num.threads = 2)
  gamma <- policytree::double_robust_scores(cf)
  # Equal total weight for each LLM, regardless of realized arm sizes.
  weight <- length(model) / (2 * as.numeric(table(model)[model]))
  tree <- policytree::policy_tree(x, gamma * weight, depth = 2, min.node.size = 50,
                                  verbose = FALSE)

  # Follow-up: force the first split to be the LLM. Each branch gets at most
  # one further split. The model weight is constant within each branch.
  branches <- list()
  for (m in names(default)) {
    i <- model == m
    branches[[m]] <- policytree::policy_tree(x[i, ], gamma[i, ], depth = 1,
                                             min.node.size = 50, verbose = FALSE)
  }
  choose <- function(features, llm) {
    structured <- integer(length(llm))
    for (m in names(branches)) {
      i <- llm == m
      structured[i] <- predict(branches[[m]], features[i, , drop = FALSE]) - 1L
    }
    cbind(direct = 0L, first = 1L, by_model = unname(default[llm]),
          personalized = predict(tree, features) - 1L, model_first = structured)
  }

  xt <- X[test, , drop = FALSE]
  scores <- action_scores(s$accuracy[test], s$answer_first[test],
                          predict(marginal, xt, num.threads = 2)$predictions,
                          predict(cf, xt, num.threads = 2)$predictions)
  decisions <- choose(xt, s$model[test])
  stopifnot(all(decisions %in% 0:1))
  values <- sapply(seq_len(ncol(decisions)), function(k) {
    scores[cbind(seq_len(nrow(xt)), decisions[, k] + 1L)]
  })
  colnames(values) <- colnames(decisions)
  # The forest predictions are out of bag, but the trees optimized these rewards.
  # Compare the same two policies on training rewards and on external scores.
  gains <- function(d, rewards, llm) {
    delta <- rewards[, 2] - rewards[, 1]
    vapply(c("personalized", "model_first"), function(rule) {
      diff <- (d[, rule] - d[, "by_model"]) * delta
      100 * mean(tapply(diff, llm, mean))
    }, numeric(1))
  }
  list(decisions = decisions, values = values, tree = tree, branches = branches,
       default = default, train_pp = gains(choose(x, model), gamma, model),
       test_pp = gains(decisions, scores, s$model[test]))
}

# Main SE: participant-level HC2 for the equal mixture of two model means.
# Keep the original batch-clustered calculation alongside it for sensitivity.
# For a contrast, pass the within-person differences rather than two separate SEs.
estimate <- function(score, s) {
  n <- table(s$model)
  weight <- .5 / as.numeric(n[s$model])
  value <- sum(weight * score)
  se <- .5 * sqrt(sum(tapply(score, s$model, var) / n))
  margin <- qt(.975, length(score) - 2) * se
  centered <- score - ave(score, s$model)
  block_if <- rowsum(weight * centered, s$block)
  g <- nrow(block_if)
  batch_se <- sqrt(g / (g - 1) * sum(block_if^2))
  batch_margin <- qt(.975, g - 1) * batch_se
  100 * c(estimate = value, se = se, lower = value - margin, upper = value + margin,
          batch_se = batch_se, batch_lower = value - batch_margin, batch_upper = value + batch_margin)
}

evaluate <- function(s, validation, trees = 2000) {
  fold <- if (validation == "person") s$person_fold else s$fold
  X <- model.matrix(~ 0 + subject + llama + prior + confidence, s)
  if (validation == "retrospective") X <- cbind(X, benchmark = s$benchmark)
  policies <- c("direct", "first", "by_model", "personalized", "model_first")
  actions <- values <- matrix(NA_real_, nrow(s), length(policies), dimnames = list(NULL, policies))
  rules <- character()
  per_fold <- gains <- list()
  for (k in 1:5) {
    test <- fold == k
    if (validation != "person") stopifnot(!any(s$block[test] %in% s$block[!test]))
    fit <- learn_fold(s, X, test, 20261225L + k, trees)
    actions[test, ] <- fit$decisions
    values[test, ] <- fit$values
    for (label in c("personalized", names(fit$branches))) {
      tree <- if (label == "personalized") fit$tree else fit$branches[[label]]
      lines <- trimws(capture.output(print(tree)), which = "right")
      description <- if (label == "personalized") label else paste("model_first:", label)
      rules <- c(rules, paste(validation, "| Fold", k, "|", description), lines[nzchar(lines)], "")
    }
    gains[[k]] <- data.frame(validation, fold = k, policy = names(fit$train_pp),
                             train_pp = fit$train_pp, test_pp = fit$test_pp, row.names = NULL)
    per_fold[[k]] <- data.frame(validation, fold = k, n_train = sum(!test), n_test = sum(test),
      gpt_first = fit$default[["gpt-4o"]], llama_first = fit$default[["llama-3.1-8b"]],
      tree_first = sum(fit$decisions[, "personalized"]),
      changed = sum(fit$decisions[, "by_model"] != fit$decisions[, "personalized"]),
      structured_first = sum(fit$decisions[, "model_first"]),
      structured_changed = sum(fit$decisions[, "by_model"] != fit$decisions[, "model_first"]))
  }
  stopifnot(all(is.finite(values)), !anyNA(actions))
  results <- data.frame(validation, policy = colnames(values), t(apply(values, 2, estimate, s = s)),
                        gpt_first_pct = 100 * colMeans(actions[s$llama == 0, ]),
                        llama_first_pct = 100 * colMeans(actions[s$llama == 1, ]), row.names = NULL)
  compare <- function(a, b) {
    data.frame(validation, policy = a, relative_to = b, changed = sum(actions[, a] != actions[, b]),
               t(estimate(values[, a] - values[, b], s)), row.names = NULL)
  }
  contrasts <- rbind(compare("personalized", "by_model"), compare("by_model", "direct"),
                     compare("by_model", "first"), compare("personalized", "direct"),
                     compare("personalized", "first"), compare("first", "direct"),
                     compare("model_first", "by_model"), compare("model_first", "personalized"))
  list(values = results, contrasts = contrasts, allocation = do.call(rbind, per_fold),
       gains = do.call(rbind, gains), rules = rules)
}
