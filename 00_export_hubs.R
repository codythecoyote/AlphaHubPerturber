#!/usr/bin/env Rscript
# =============================================================================
# Step 0: Export Synergistic hubs and summarize 1 Mb feasibility.
#
# INPUT   Human_GM12878_porechip_reps.chr0.chromunity.results.annotation.RData
#         -> enhancer_synergy_binsets_annotated
#         Each GRanges row is an observed hub-member interval. `chid` identifies
#         the hub and `name` identifies the member as "<chid>-<index>".
#
# OUTPUT  hubs_bins.tsv     one row per bin
#         hubs_summary.tsv  one row per hub, with span and 1 Mb feasibility flag
#
# WHY THE SPAN ANNOTATION
#   AlphaGenome takes a 1 Mb input window. Every bin of a hub must sit inside
#   that window, and the window gets centred on the target gene's TSS. If the
#   TSS ends up near one edge of the hub, we only have ~500 kb of reach on that
#   side. We therefore annotate span <= max_span_bp (default 800 kb) here as a
#   cheap feasibility signal. We still export every Synergistic hub and do the
#   exact per-TSS check in 02_assign_target.py before model inference.
#
# USAGE
#   Rscript 00_export_hubs.R \
#     --rdata Human_GM12878_porechip_reps.chr0.chromunity.results.annotation.RData \
#     --outdir results --max_span 800000
# =============================================================================

suppressPackageStartupMessages({
  library(GenomicRanges)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) default else args[i + 1]
}

rdata <- get_arg(
  "--rdata",
  "Human_GM12878_porechip_reps.chr0.chromunity.results.annotation.RData"
)
outdir   <- get_arg("--outdir", "results")
max_span <- as.numeric(get_arg("--max_span", 800000))

dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# ---- Load ----------------------------------------------------------------
message("Loading hub annotations from ", rdata, " ...")
input <- new.env()
load(path.expand(rdata), envir = input)

# Use the object documented in README section 2.
gr <- input$enhancer_synergy_binsets_annotated
if (is.null(gr)) stop("RData is missing enhancer_synergy_binsets_annotated")

# Fail before exporting a partially populated table.
required <- c(
  "chid", "bid", "name", "cardinality", "confidence", "category",
  "fdr_Human_GM12878_porechip_rep1", "est_Human_GM12878_porechip_rep1",
  "fdr_Human_GM12878_porechip_rep2", "est_Human_GM12878_porechip_rep2"
)
missing <- setdiff(required, names(mcols(gr)))
if (length(missing)) stop("Missing metadata columns: ", paste(missing, collapse = ", "))

message("Loaded ", length(gr), " intervals across ",
        length(unique(gr$chid)), " annotated hubs.")

# This project studies the hubs classified as Synergistic.
gr <- gr[gr$category == "Synergistic"]
message("Retained ", length(gr), " intervals across ",
        length(unique(gr$chid)), " Synergistic hubs.")

# Convert GRanges coordinates once: 1-based inclusive to 0-based half-open.
df <- data.frame(
  chrom       = as.character(seqnames(gr)),
  start       = start(gr) - 1L,
  end         = end(gr),
  chid        = gr$chid,
  bid         = gr$bid,
  name        = gr$name,
  cardinality = gr$cardinality,
  fdr_rep1    = gr$fdr_Human_GM12878_porechip_rep1,
  est_rep1    = gr$est_Human_GM12878_porechip_rep1,
  fdr_rep2    = gr$fdr_Human_GM12878_porechip_rep2,
  est_rep2    = gr$est_Human_GM12878_porechip_rep2,
  confidence  = gr$confidence,
  category    = gr$category,
  stringsAsFactors = FALSE
)

# ---- Per-hub summary -----------------------------------------------------
message("Summarizing hubs ...")
hubs <- do.call(rbind, lapply(split(df, df$chid), function(d) {
  data.frame(
    chid        = d$chid[1],
    chrom       = d$chrom[1],
    hub_start   = min(d$start),
    hub_end     = max(d$end),
    span        = max(d$end) - min(d$start),
    n_bins      = nrow(d),
    cardinality = d$cardinality[1],
    bin_min_kb  = round(min(d$end - d$start) / 1000, 1),
    bin_max_kb  = round(max(d$end - d$start) / 1000, 1),
    fdr_rep1    = d$fdr_rep1[1],
    est_rep1    = d$est_rep1[1],
    fdr_rep2    = d$fdr_rep2[1],
    est_rep2    = d$est_rep2[1],
    confidence  = d$confidence[1],
    category    = d$category[1],
    stringsAsFactors = FALSE
  )
}))

# Sanity: a hub must live on one chromosome.
multi <- names(which(sapply(split(df$chrom, df$chid), function(x) length(unique(x))) > 1))
if (length(multi)) stop("Hubs span multiple chromosomes: ", paste(multi, collapse = ", "))

# Incomplete membership would change the perturbation lattice and its meaning.
bad <- hubs$chid[hubs$n_bins != hubs$cardinality]
if (length(bad)) {
  warning("n_bins != cardinality for ", length(bad), " hubs (e.g. ",
          paste(head(bad, 3), collapse = ", "),
          "). They are exported but cannot be analyzed as complete hubs.")
}
hubs$cardinality_ok <- hubs$n_bins == hubs$cardinality

# Mark hubs likely to fit after centering the 1 Mb window on a target TSS.
hubs$fits_1mb <- hubs$span <= max_span

# Exhaustive knockout is 2^(n_bins - 1) subsets (one bin is the anchor).
# Require at least one enhancer and cap the design at 12 enhancers.
hubs$n_enhancers_max <- hubs$n_bins - 1
hubs$exhaustive_ok   <- hubs$n_enhancers_max >= 1 & hubs$n_enhancers_max <= 12
hubs$n_subsets       <- 2^pmin(hubs$n_enhancers_max, 20)

# Use a stable hub-ID order. Choosing a hub is intentionally a separate decision.
hubs <- hubs[order(hubs$chid), ]

# Write all Synergistic intervals and their hub-level inventory.
write.table(df,   file.path(outdir, "hubs_bins.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
write.table(hubs, file.path(outdir, "hubs_summary.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# ---- Report --------------------------------------------------------------
cat("\n=== Hub inventory ===\n")
cat("total hubs                :", nrow(hubs), "\n")
cat("fits in 1 Mb window       :", sum(hubs$fits_1mb), "\n")
cat("  ...and exhaustive-able  :", sum(hubs$fits_1mb & hubs$exhaustive_ok), "\n")
cat("cardinality matches rows   :", sum(hubs$cardinality_ok), "\n")
cat("\nspan (kb) quantiles:\n")
print(round(quantile(hubs$span / 1000, c(0, .25, .5, .75, .9, 1)), 1))
cat("\nbin width (kb) range: ", min(hubs$bin_min_kb), " - ", max(hubs$bin_max_kb), "\n", sep = "")
cat("\nWrote ", file.path(outdir, "hubs_bins.tsv"), " and hubs_summary.tsv\n", sep = "")
cat("Genome assembly is not stored in the RData; confirm hg38 before sequence extraction.\n")
cat("\nNext: run one chosen chid with pipeline.py run.\n")
