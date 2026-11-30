# deepspat_nn_GP fit + predict for models.DeepSpat (one configuration; tune.py varies m, nsteps, arch and r).
# usage: Rscript cluster/deepspat_fit.R train.csv test.csv out.csv [m=25] [nsteps=150] [lr_scale=0.1] [arch=full] [r=50]
#   train.csv: s1, s2, z (coordinates in [-0.5, 0.5]^2, trend removed); test.csv: s1, s2.
#   out.csv:   pred_mean, pred_var (response type, i.e. including measurement error), one row per test point, input order.
# Model: warping AWU(r, dim=1) + AWU(r, dim=2) followed by RBF_block(1) + LFT() (arch full; the default configuration, chosen in
# scaling tests before any test-set scoring), RBF_block(1) only (nolft), or RBF_block(1) + RBF_block(2) + LFT() (rbf2);
# nearest-neighbour GP with exponential covariance on the warped domain (family "exp_nonstat", REML), m neighbours,
# maxmin ordering; all learning rates of init_learn_rates() scaled by lr_scale (the defaults diverge at n = 50,000).
args <- commandArgs(TRUE)
if (length(args) < 3) stop("usage: deepspat_fit.R train.csv test.csv out.csv [m] [nsteps] [lr_scale] [arch] [r]")
m <- if (length(args) > 3) as.integer(args[4]) else 25L
nsteps <- if (length(args) > 4) as.integer(args[5]) else 150L
lr_scale <- if (length(args) > 5) as.numeric(args[6]) else 0.1
arch <- if (length(args) > 6) args[7] else "full"          # full | nolft | rbf2
r_awu <- if (length(args) > 7) as.integer(args[8]) else 50L
if (nzchar(Sys.getenv("DS_LR_SCALE"))) lr_scale <- as.numeric(Sys.getenv("DS_LR_SCALE"))   # per-run override (retries)
suppressMessages({library(deepspat); library(reticulate)})
th <- as.integer(Sys.getenv("DS_THREADS", "0"))           # cap TF threads when several folds run in parallel (NJOBS > 1)
if (th > 0) { tf <- import("tensorflow"); tf$config$threading$set_intra_op_parallelism_threads(th)
              tf$config$threading$set_inter_op_parallelism_threads(1L) }
set.seed(0); set_deepspat_seed(0L)

tr <- read.csv(args[1]); te <- read.csv(args[2])
n <- nrow(tr); m <- as.integer(max(1L, min(m, n - 1L)))
locs <- cbind(tr$s1, tr$s2); newlocs <- cbind(te$s1, te$s2)

ord <- GpGp::order_maxmin(locs)
nn <- GpGp::find_ordered_nn(locs[ord, , drop = FALSE], m)
for (j in 2:(m + 1)) nn[is.na(nn[, j]), j] <- n + (j - 1L)   # deepspat pads with m dummy far points n+1..n+m
storage.mode(nn) <- "integer"

awu <- c(AWU(r = r_awu, dim = 1L, grad = 200, lims = c(-0.5, 0.5)),
         AWU(r = r_awu, dim = 2L, grad = 200, lims = c(-0.5, 0.5)))
layers <- switch(arch, full = c(awu, RBF_block(1L), LFT()), nolft = c(awu, RBF_block(1L)),
                 rbf2 = c(awu, RBF_block(1L), RBF_block(2L), LFT()), stop("unknown arch ", arch))
fit_at <- function(rate) {
  lr <- lapply(init_learn_rates(), function(x) x * rate)
  set.seed(0); set_deepspat_seed(0L)
  deepspat_nn_GP(f = z ~ s1 + s2 - 1, data = tr[, c("s1", "s2", "z")], g = ~ 1, layers = layers, m = m,
                 order_id = as.integer(ord), nn_id = nn, method = "REML", family = "exp_nonstat",
                 learn_rates = lr, nsteps = nsteps)
}
# Per-fold fallback, on when DS_FALLBACK_LOG is set: if the fit at lr_scale fails, refit at x0.1; if that fails
# too, write NaN predictions (the run continues; that fold's cache was then removed by hand, as recorded in results2/<ds>/deepspat_fallback.txt) and log the fold as failed.
# The fold id comes from DK_CKPT, which run_benchmark.run_one sets to the fold's cache path.
flog <- Sys.getenv("DS_FALLBACK_LOG"); fold <- basename(Sys.getenv("DK_CKPT", "unknown"))
rates <- if (nzchar(flog) && lr_scale > 0.1) c(lr_scale, 0.1) else lr_scale
t0 <- proc.time()[["elapsed"]]; fit <- NULL; used <- "failed"
for (rate in rates) {
  fit <- tryCatch(fit_at(rate), error = function(e) { cat(sprintf("deepspat_fit: lr_scale=%g failed: %s\n", rate,
                                                                 conditionMessage(e))); NULL })
  if (!is.null(fit)) { used <- format(rate); break }
}
if (nzchar(flog)) cat(sprintf("%s\t%s\n", fold, used), file = flog, append = TRUE)
t1 <- proc.time()[["elapsed"]]
if (is.null(fit)) {
  if (!nzchar(flog)) stop("deepspat fit failed")
  write.csv(data.frame(pred_mean = rep(NaN, nrow(te)), pred_var = rep(NaN, nrow(te))), args[3], row.names = FALSE)
  cat(sprintf("deepspat_fit: n=%d npred=%d FAILED at lr_scale %s\n", n, nrow(te), paste(rates, collapse = ", ")))
  quit(save = "no", status = 0)
}
nnp <- FNN::get.knnx(locs, newlocs, k = m)$nn.index   # 1-based training rows, original order
storage.mode(nnp) <- "integer"
p <- predict(fit, newdata = te[, c("s1", "s2")], nn_id = nnp, type = "response")$df_pred
stopifnot(nrow(p) == nrow(te))
write.csv(data.frame(pred_mean = p$pred_mean, pred_var = p$pred_var), args[3], row.names = FALSE)
cat(sprintf("deepspat_fit: arch=%s r=%d n=%d npred=%d m=%d nsteps=%d lr_scale=%s fit %.1fs predict %.1fs\n",
            arch, r_awu, n, nrow(te), m, nsteps, used, t1 - t0, proc.time()[["elapsed"]] - t1))
