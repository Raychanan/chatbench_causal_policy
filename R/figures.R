# Render the observed effects and held-out policy comparisons.
# 1. Draw the same estimates as vector PDF and high-resolution PNG.
# 2. Use paired differences, not marginal intervals, in the policy panel.
draw_figures <- function(arms, effects, results, contrasts) {
  teal <- "#006D69"
  blue <- "#315A90"
  label <- function(x, y, text, size = 12, align = 0, bold = FALSE, col = "black") {
    graphics::text(x, y, text, adj = c(align, .5), cex = size / 12, font = if (bold) 2 else 1, col = col)
  }
  render <- function(name, draw) {
    for (format in c("pdf", "png")) {
      path <- file.path("figures", paste0(name, ".", format))
      if (format == "pdf") {
        pdf(path, width = 10, height = 5.3, useDingbats = FALSE, family = "Helvetica")
      } else {
        ragg::agg_png(path, width = 10, height = 5.3, units = "in", res = 200)
      }
      par(mar = rep(0, 4), xaxs = "i", yaxs = "i", lend = 1, family = "sans")
      plot.new()
      plot.window(c(0, 100), c(0, 53))
      draw()
      dev.off()
    }
  }
  intervals <- function(y, d, ticks, colors, x1, x2, baseline = integer()) {
    scale_x <- function(x) x1 + (x2 - x1) * (x - min(ticks)) / diff(range(ticks))
    stopifnot(all(d$lower >= min(ticks)), all(d$upper <= max(ticks)))
    segments(scale_x(0), 14, scale_x(0), 36, lwd = .85, lty = 3)
    for (i in seq_along(y)) {
      if (i %in% baseline) next
      segments(scale_x(d$lower[i]), y[i], scale_x(d$upper[i]), y[i], col = colors[i], lwd = 2.2)
      points(scale_x(d$estimate[i]), y[i], pch = 16, cex = 1.37, col = colors[i])
    }
    segments(x1, 14, x2, 14, lwd = .7)
    segments(scale_x(ticks), 14, scale_x(ticks), 13.5, lwd = .7)
    label(scale_x(ticks), 11.8, ticks, 10, .5)
  }

  render("01_interface_effects", function() {
    d <- subset(effects, spec == "raw" & contrast != "interaction")
    cross <- subset(effects, spec == "raw" & contrast == "interaction")
    d$estimate <- d$effect_pp
    rates <- with(arms, 100 * tapply(accuracy, list(model, condition), mean))
    rates <- rbind(rates, colMeans(rates))
    ink <- c(blue, teal, "black")
    y <- c(32.5, 26, 18.5)
    label(3, 48.4, "Does answering first help?", 21, bold = TRUE)
    label(3, 43.8, sprintf("Difference in effects, Llama minus GPT-4o: %+.2f percentage points (95%% CI: %+.2f to %+.2f).",
                           cross$effect_pp, cross$lower_pp, cross$upper_pp), 11.7)
    label(3, 38.6, "Assigned model", 11, bold = TRUE)
    label(29, 38.6, "Direct", 11, 1, TRUE)
    label(45, 38.6, "Answer first", 11, 1, TRUE)
    label(72.5, 38.6, "Answer first minus direct (percentage points)", 11, .5, TRUE)
    label(3, y, c("GPT-4o", "Llama-3.1-8B", "Equal mix"), 12, bold = TRUE)
    label(29, y, sprintf("%.2f%%", rates[, "direct-to-AI"]), 12, 1)
    label(45, y, sprintf("%.2f%%", rates[, "answer-first"]), 12, 1)
    label(56, y, sprintf("%+.2f", d$estimate), 12, 1, TRUE, ink)
    intervals(y, d, seq(-8, 8, 2), ink, 60, 96)
    label(3, 7.1, "Final accuracy with immediate AI access or a required attempt first. Each of the 630 users counts once within model.", 10)
    label(3, 3.8, "Equal mix: 50% per model. Bars show participant-level 95% intervals (HC2). Data: ChatBench, Chang et al. (2025).", 10)
  })

  render("02_policy_values", function() {
    v <- subset(results, validation == "batch")
    diff <- subset(contrasts, validation == "batch")
    rel <- diff[c(which(diff$policy == "by_model"), which(diff$relative_to == "by_model")), ]
    stopifnot(identical(rel$relative_to, c("direct", "first", "by_model", "by_model")))
    # Reverse both endpoints when reversing a comparison.
    d <- data.frame(estimate = c(-rel$estimate[1:2], 0, rel$estimate[3:4]),
                    lower = c(-rel$upper[1:2], 0, rel$lower[3:4]),
                    upper = c(-rel$lower[1:2], 0, rel$upper[3:4]))
    stopifnot(max(abs(v$estimate - v$estimate[3] - d$estimate)) < 1e-8)
    y <- seq(34, 16.4, length.out = 5)
    ink <- c(blue, blue, "black", teal, teal)
    label(3, 48.4, "Choosing an interface for new users and tasks", 20, bold = TRUE)
    label(3, 43.8, "The model rule chose direct access for GPT-4o and an independent attempt for Llama in all five folds.", 11.7)
    label(3, 38.6, "Interface rule", 11, bold = TRUE)
    label(38, 38.6, "Accuracy", 11, 1, TRUE)
    label(71, 38.6, "Difference from the model rule (percentage points)", 11, .5, TRUE)
    label(3, y, c("Always direct", "Always answer first", "Model rule", "Personalized tree",
                  "Model-first tree"), 12, bold = TRUE)
    label(38, y, sprintf("%.2f%%", v$estimate), 12, 1)
    label(51, y, ifelse(v$policy == "by_model", "Ref.", sprintf("%+.2f", d$estimate)), 12, 1, TRUE, ink)
    intervals(y, d, seq(-4, 2), ink, 55, 96, baseline = 3)
    label(3, 8, "The model-first tree splits by LLM, then allows one more split per model. The personalized tree can split freely.", 10)
    label(3, 5.3, "Five-fold AIPW estimates with equal model weights. No person or question appeared on both sides of a split.", 10)
    label(3, 2.6, "Bars show approximate 95% intervals for paired participant scores. Data: ChatBench, Chang et al. (2025).", 10)
  })
}
