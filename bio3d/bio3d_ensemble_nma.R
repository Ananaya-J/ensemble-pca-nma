#!/usr/bin/env Rscript
#
# bio3d_ensemble_nma.R
# ====================
# Bio3D ensemble NMA + PCA on AF2 conformations of 8YGJ RT.
#
# What this does:
#   1. Load & align all ensemble PDBs onto Cα
#   2. PCA on the aligned ensemble
#   3. Ensemble NMA (ANM on each conformation)
#   4. RMSIP between PCA and NMA modes
#   5. DCCM (Dynamic Cross-Correlation Maps) from both
#   6. Clustering by dynamical similarity
#   7. Plots: PCA landscape, RMSF comparison, DCCM, dendrogram
#
# Usage:
#   Rscript bio3d_ensemble_nma.R
#

library(bio3d)

cat("=== Bio3D Ensemble NMA + PCA ===\n\n")

# ─── 1. Load ensemble ───────────────────────────────────────────────────────

pdb_dir <- "~/nma/8ygj_bio3d"
ref_pdb <- "~/nma/8ygj_fixed.pdb"
out_dir <- "~/nma/bio3d_results"
dir.create(out_dir, showWarnings=FALSE, recursive=TRUE)

# List all PDBs
pdb_files <- list.files(path.expand(pdb_dir), pattern="\\.pdb$", full.names=TRUE)
cat(sprintf("  Found %d PDB files\n", length(pdb_files)))

# Read all structures directly (same sequence, no alignment needed)
pdb_list <- lapply(pdb_files, read.pdb)

# Extract Cα coordinates from each
ca_xyz <- NULL
for(i in 1:length(pdb_list)) {
  ca.inds <- atom.select(pdb_list[[i]], "calpha")
  coords <- pdb_list[[i]]$xyz[, ca.inds$xyz]
  if(is.null(ca_xyz)) {
    ca_xyz <- coords
  } else {
    ca_xyz <- rbind(ca_xyz, coords)
  }
}
n_res <- ncol(ca_xyz) / 3
cat(sprintf("  Loaded %d structures, %d Cα residues\n", length(pdb_files), n_res))

# Superimpose all onto first structure
ca_xyz <- fit.xyz(fixed=ca_xyz[1,], mobile=ca_xyz)

# Extract combo labels from filenames
labels <- basename(pdb_files)
combos <- gsub("_8ygj.*", "", labels)

# ─── 2. PCA ─────────────────────────────────────────────────────────────────

cat("\n[1/5] Running PCA...\n")

# PCA on Cα coordinates (already superimposed)
pc <- pca.xyz(ca_xyz)

# Variance explained
var_exp <- round(pc$L / sum(pc$L) * 100, 1)
cat(sprintf("  PC1: %.1f%%, PC2: %.1f%%, PC3: %.1f%%\n", var_exp[1], var_exp[2], var_exp[3]))
cat(sprintf("  Cumulative (3 PCs): %.1f%%\n", sum(var_exp[1:3])))

# ─── 3. Ensemble NMA ────────────────────────────────────────────────────────

cat("\n[2/5] Running ensemble NMA (ANM on each conformation)...\n")

# Run NMA on each structure individually
n_modes_nma <- 20
mode_list <- list()
fluct_mat <- matrix(0, nrow=length(pdb_list), ncol=n_res)

for(i in 1:length(pdb_list)) {
  m <- nma(pdb_list[[i]])
  mode_list[[i]] <- m
  fluct_mat[i,] <- m$fluctuations
  if(i %% 5 == 0) cat(sprintf("    NMA %d/%d done\n", i, length(pdb_list)))
}
cat(sprintf("  Computed NMA for %d structures\n", length(mode_list)))

# ─── 4. RMSIP ───────────────────────────────────────────────────────────────

cat("\n[3/5] Computing RMSIP (pairwise NMA mode similarity)...\n")

n_modes <- 10

# RMSIP matrix: between all pairs of NMA modes
cat("  Computing pairwise RMSIP between all NMA models...\n")
rmsip_mat <- matrix(0, nrow=length(pdb_list), ncol=length(pdb_list))
for(i in 1:length(pdb_list)) {
  for(j in i:length(pdb_list)) {
    # Extract mode vectors (first n_modes non-trivial modes)
    vi <- mode_list[[i]]$U[, 7:(6+n_modes)]
    vj <- mode_list[[j]]$U[, 7:(6+n_modes)]
    r <- rmsip(vi, vj)$rmsip
    rmsip_mat[i,j] <- r
    rmsip_mat[j,i] <- r
  }
}
cat(sprintf("  RMSIP range: %.3f - %.3f\n", min(rmsip_mat[lower.tri(rmsip_mat)]), 
            max(rmsip_mat[lower.tri(rmsip_mat)])))
cat(sprintf("  Mean pairwise RMSIP: %.3f\n", mean(rmsip_mat[lower.tri(rmsip_mat)])))

# ─── 5. DCCM comparison ─────────────────────────────────────────────────────

cat("\n[4/5] Computing DCCM...\n")

# DCCM from PCA (observed correlations)
cij_pca <- dccm(pc)

# DCCM from NMA (average across all models)
cij_nma_list <- lapply(mode_list, dccm)
cij_nma <- Reduce("+", cij_nma_list) / length(cij_nma_list)

# Correlation between the two DCCMs
upper_pca <- cij_pca[upper.tri(cij_pca)]
upper_nma <- cij_nma[upper.tri(cij_nma)]
dccm_corr <- cor(upper_pca, upper_nma)
cat(sprintf("  DCCM correlation (PCA vs NMA): %.4f\n", dccm_corr))

# ─── 6. Clustering ──────────────────────────────────────────────────────────

cat("\n[5/5] Clustering by dynamical similarity...\n")

# Convert RMSIP to distance (1 - RMSIP)
dist_mat <- as.dist(1 - rmsip_mat)
hc <- hclust(dist_mat, method="average")

# ─── 7. Plots ───────────────────────────────────────────────────────────────

cat("\nGenerating plots...\n")

# Plot 1: PCA scatter (PC1 vs PC2) colored by combo
png(file.path(path.expand(out_dir), "bio3d_pca_scatter.png"), width=800, height=700, res=120)
combo_cols <- c(C1="red", C2="blue", C3="green3", C4="purple")
cols <- combo_cols[combos]
plot(pc$z[,1], pc$z[,2], 
     col=cols, pch=19, cex=1.5,
     xlab=sprintf("PC1 (%.1f%%)", var_exp[1]),
     ylab=sprintf("PC2 (%.1f%%)", var_exp[2]),
     main="AF2 Ensemble PCA — 8YGJ RT")
legend("topright", names(combo_cols), col=combo_cols, pch=19, cex=0.9)
abline(h=0, v=0, lty=2, col="gray")
dev.off()
cat("  Saved: bio3d_pca_scatter.png\n")

# Plot 2: RMSF comparison (PCA vs NMA)
png(file.path(path.expand(out_dir), "bio3d_rmsf_comparison.png"), width=1200, height=500, res=120)
# PCA RMSF
rmsf_pca <- sqrt(rowSums(pc$U[,1:3]^2 * rep(pc$L[1:3], each=nrow(pc$U))))
rmsf_pca_norm <- rmsf_pca / max(rmsf_pca)

# NMA RMSF (from fluctuations)
rmsf_nma <- colMeans(fluct_mat)
rmsf_nma_norm <- rmsf_nma / max(rmsf_nma)

n_res <- length(rmsf_pca_norm)
plot(1:n_res, rmsf_pca_norm, type="l", col="red", lwd=1.5,
     xlab="Residue Index", ylab="Normalized Fluctuation",
     main=sprintf("PCA vs NMA RMSF (Pearson r=%.3f)", cor(rmsf_pca_norm, rmsf_nma_norm)),
     ylim=c(0, 1.05))
lines(1:n_res, rmsf_nma_norm, col="blue", lwd=1.5)
legend("topright", c("PCA (ensemble)", "NMA (elastic network)"), 
       col=c("red","blue"), lwd=2, cex=0.9)
dev.off()
cat("  Saved: bio3d_rmsf_comparison.png\n")

# Plot 3: DCCM side by side
png(file.path(path.expand(out_dir), "bio3d_dccm_pca.png"), width=800, height=700, res=120)
plot.dccm(cij_pca, main="DCCM from PCA")
dev.off()
cat("  Saved: bio3d_dccm_pca.png\n")

png(file.path(path.expand(out_dir), "bio3d_dccm_nma.png"), width=800, height=700, res=120)
plot.dccm(cij_nma, main="DCCM from NMA")
dev.off()
cat("  Saved: bio3d_dccm_nma.png\n")

# Plot 4: DCCM difference
png(file.path(path.expand(out_dir), "bio3d_dccm_diff.png"), width=800, height=700, res=120)
plot.dccm(cij_pca - cij_nma, main=sprintf("DCCM Difference (PCA - NMA, r=%.3f)", dccm_corr))
dev.off()
cat("  Saved: bio3d_dccm_diff.png\n")

# Plot 5: Dendrogram (clustering by dynamical similarity)
png(file.path(path.expand(out_dir), "bio3d_dendrogram.png"), width=1000, height=600, res=120)
# Color labels by combo
label_cols <- combo_cols[combos]
plot(hc, labels=combos, hang=-1, 
     main="Clustering by Dynamical Similarity (1 - RMSIP)",
     xlab="", ylab="Dynamical Distance (1 - RMSIP)", cex=0.8)
dev.off()
cat("  Saved: bio3d_dendrogram.png\n")

# Plot 6: RMSIP heatmap
png(file.path(path.expand(out_dir), "bio3d_rmsip_heatmap.png"), width=800, height=700, res=120)
heatmap(rmsip_mat, labRow=combos, labCol=combos,
        col=colorRampPalette(c("white","steelblue","darkblue"))(50),
        main="Pairwise RMSIP (NMA mode similarity)",
        margins=c(8,8), symm=TRUE)
dev.off()
cat("  Saved: bio3d_rmsip_heatmap.png\n")

# Plot 7: Scree plot
png(file.path(path.expand(out_dir), "bio3d_scree.png"), width=800, height=500, res=120)
n_plot <- min(15, length(var_exp))
barplot(var_exp[1:n_plot], names.arg=paste0("PC", 1:n_plot),
        col="steelblue", ylab="Variance Explained (%)",
        main="PCA Scree Plot — 8YGJ Ensemble")
lines(1:n_plot - 0.5, cumsum(var_exp[1:n_plot]), col="red", type="b", pch=16)
axis(4, at=seq(0, 100, 20), labels=seq(0, 100, 20))
mtext("Cumulative %", side=4, line=2.5, col="red")
legend("right", c("Individual", "Cumulative"), col=c("steelblue","red"), 
       pch=c(15,16), cex=0.9)
dev.off()
cat("  Saved: bio3d_scree.png\n")

# ─── 8. Summary ──────────────────────────────────────────────────────────────

cat("\n========================================\n")
cat("RESULTS SUMMARY\n")
cat("========================================\n")
cat(sprintf("  Structures:         %d\n", length(pdb_files)))
cat(sprintf("  Residues (Cα):      %d\n", n_res))
cat(sprintf("  PC1 variance:       %.1f%%\n", var_exp[1]))
cat(sprintf("  PC1+2+3 cumvar:     %.1f%%\n", sum(var_exp[1:3])))
cat(sprintf("  RMSF Pearson (PCA vs NMA): %.4f\n", cor(rmsf_pca_norm, rmsf_nma_norm)))
cat(sprintf("  DCCM Pearson (PCA vs NMA): %.4f\n", dccm_corr))
cat(sprintf("  Mean pairwise NMA RMSIP:   %.4f\n", mean(rmsip_mat[lower.tri(rmsip_mat)])))
cat(sprintf("  Min pairwise NMA RMSIP:    %.4f\n", min(rmsip_mat[lower.tri(rmsip_mat)])))
cat("\nDone!\n")
