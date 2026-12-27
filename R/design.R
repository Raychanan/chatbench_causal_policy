# Build the session-level ChatBench sample.
# 1. Fetch the two pinned, public inputs and verify their checksums.
# 2. Reconstruct assignments, Phase 1 features and Phase 2 assisted accuracy.
# 3. Allocate complete question batches to folds without using outcomes.

read_release <- function(filename, sha256) {
  revision <- "ad14137b4904b4a54d0caf86479ff28e68d27be9"
  base <- "https://huggingface.co/datasets/microsoft/ChatBench/resolve"
  path <- file.path("data", basename(filename))
  if (!file.exists(path)) {
    download.file(paste(base, revision, filename, sep = "/"), path, mode = "wb", quiet = TRUE)
  }
  stopifnot(digest::digest(file = path, algo = "sha256") == sha256)
  read.csv(path, na.strings = "")
}

shuffle_batches <- function(block, by_subject) {
  groups <- unlist(lapply(by_subject, sample), use.names = FALSE)
  (match(block, groups) - 1L) %% 5L + 1L
}

batch_folds <- function(s, seed) {
  set.seed(seed)
  by_subject <- lapply(c("math", "moral", "physics"), function(subject) {
    sort(unique(s$block[s$subject == subject]), method = "radix")
  })
  shuffle_batches(s$block, by_subject)
}

build_sessions <- function() {
  u <- read_release("full_study/user_answers_filtered.csv",
                    "5322f82f230d601c32205d3db6bb4b25c98425b398f6e4faf798eaaefeab30ad")
  ai <- read_release("ai_alone_answers.csv",
                     "f5109c9910d24fec747f29d0e636e823979341c46f606edf928f994c39ce9232")
  u$block <- sprintf("%s_%02d", u$subject, u$batch)
  assignment <- unique(u[c("worker_id", "model", "condition", "subject", "block")])
  # All 396 questions belong to exactly one of the 33 blocks.
  items <- unique(u[c("question_id", "block")])
  stopifnot(nrow(assignment) == 643, !anyDuplicated(assignment$worker_id),
            nrow(items) == 396, !anyDuplicated(items$question_id),
            length(unique(items$block)) == 33, all(table(items$block) == 12))

  pre <- subset(u, phase == 1)
  pre$conf <- match(pre$confidence, c("not-confident", "somewhat-confident", "very-confident"))
  pre$conf <- (pre$conf - 1) / 2
  # No initial guesses made inside the answer-first arm contribute to the outcome.
  post <- subset(u, phase == 2 & answer_type == "user-AI")
  stopifnot(nrow(post) == 5619, !anyDuplicated(post[c("worker_id", "question_id")]),
            !anyDuplicated(u[u$phase == 1 | u$answer_type == "user-AI", c("worker_id", "question_id")]))
  people <- assignment[order(assignment$worker_id, method = "radix"), ]
  people$n <- as.integer(table(factor(post$worker_id, levels = people$worker_id)))
  flow <- aggregate(cbind(available = rep(1, nrow(people)), observed = people$n > 0,
                          complete = people$n == 9, assisted_answers = people$n),
                    people[c("model", "condition")], sum)
  flow$no_assisted_answers <- flow$available - flow$observed
  s <- subset(people, n > 0)
  s$accuracy <- as.numeric(tapply(post$acc, post$worker_id, mean)[s$worker_id])
  s$prior <- as.numeric(tapply(pre$acc, pre$worker_id, mean)[s$worker_id])
  s$confidence <- as.numeric(tapply(pre$conf, pre$worker_id, mean, na.rm = TRUE)[s$worker_id])
  s$answer_first <- as.integer(s$condition == "answer-first")
  s$llama <- as.integer(s$model == "llama-3.1-8b")
  stopifnot(nrow(s) == 630, sum(s$n == 9) == 620, !anyNA(s),
            all(table(pre$worker_id)[s$worker_id] == 3))

  # Diagnostic only. Reconstruct the nine assigned tasks even if an answer is missing.
  # Item accuracy is based on graded model-only runs, not the participant's answers.
  ai <- merge(ai, items, by = "question_id")
  stopifnot(nrow(ai) == 792, !anyDuplicated(ai[c("question_id", "model")]))
  block_total <- tapply(ai$free_text_acc, list(ai$block, ai$model), sum)
  pre_ai <- merge(pre, ai, by = c("model", "question_id"))
  prior_total <- tapply(pre_ai$free_text_acc, pre_ai$worker_id, sum)
  s$benchmark <- (block_total[cbind(s$block, s$model)] - as.numeric(prior_total[s$worker_id])) / 9
  stopifnot(all(s$benchmark >= -1e-12 & s$benchmark <= 1 + 1e-12))

  s$fold <- batch_folds(s, 20261225)
  set.seed(20261226)
  s$person_fold <- sample(rep(1:5, length.out = nrow(s)))
  folds <- aggregate(list(people = rep(1L, nrow(s)), answers = s$n), s[c("fold", "block")], sum)
  stopifnot(nrow(folds) == 33, !anyNA(s$fold), sum(folds$answers) == nrow(post),
            sum(folds$people) == nrow(s))
  list(people = s, flow = flow, folds = folds[order(folds$fold, folds$block), ])
}

# Linear contrasts in percentage points. One row per person unless weighted by answers.
observed_effects <- function(s) {
  models <- list(raw = lm(accuracy ~ answer_first * llama, data = s),
                 adjusted = lm(accuracy ~ answer_first * llama + prior + confidence +
                                 factor(block), data = s),
                 complete = lm(accuracy ~ answer_first * llama, data = subset(s, n == 9)),
                 answer_weighted = lm(accuracy ~ answer_first * llama, data = s, weights = n))
  L <- rbind(gpt = c(1, 0), llama = c(1, 1), interaction = c(0, 1), equal_mix = c(1, .5))
  terms <- c("answer_first", "answer_first:llama")
  do.call(rbind, lapply(names(models), function(name) {
    m <- models[[name]]
    V <- sandwich::vcovHC(m, type = "HC2")[terms, terms]
    pp <- drop(100 * L %*% coef(m)[terms])
    se <- 100 * sqrt(diag(L %*% V %*% t(L)))
    margin <- qt(.975, df.residual(m)) * se
    data.frame(spec = name, contrast = rownames(L), people = nobs(m), effect_pp = pp,
               se_pp = se, lower_pp = pp - margin, upper_pp = pp + margin,
               p = 2 * pt(-abs(pp / se), df.residual(m)), row.names = NULL)
  }))
}
