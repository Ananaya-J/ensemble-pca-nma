# Ensemble PCA vs NMA Validation

Validates elastic network normal mode analysis (ANM) against observed conformational variation from AlphaFold2 ensembles using PCA. Includes cross-platform validation with Bio3D (R).

## What it does

1. **Loads** a multi-model conformational ensemble (55 AF2 predictions per protein)
2. **Runs PCA** on superimposed Cα coordinates → observed conformational modes
3. **Runs ANM** on the mean structure → predicted dynamics modes
4. **Compares** via RMSIP, Spearman ρ, and DCCM correlation
5. **Generates** conformational landscape plots (colored by pLDDT and RMSD)

## Scripts

| Script | Purpose |
|---|---|
| `pca/pca_vs_nma.py` | Single-structure PCA vs ANM with 7 output plots |
| `pca/batch_pca_vs_nma.py` | Batch mode for all candidates (auto-groups PDBs by name across C1–C5) |
| `bio3d/bio3d_ensemble_nma.R` | R-based cross-validation with pairwise RMSIP and dynamics clustering |

## Installation

```bash
# Python
conda install -c conda-forge prody -y
pip install matplotlib scipy

# R (for Bio3D only)
sudo apt install r-base muscle
sudo R -e 'install.packages("bio3d", repos="https://cloud.r-project.org")'
```

## Usage

### Single structure

```bash
python pca/pca_vs_nma.py \
    --ensemble_dir /path/to/ensemble_pdbs \
    --ref_pdb reference.pdb \
    --n_modes 20 \
    --exclude C5 \
    --out_prefix my_protein
```

### Batch (all candidates)

```bash
python pca/batch_pca_vs_nma.py \
    --runs_dir /path/to/C1-C5_dirs \
    --ref_dir /path/to/reference_pdbs \
    --out_dir pca_results \
    --n_modes 20
```

### Bio3D cross-validation

```bash
# Prepare: prefix filenames with combo to avoid collisions
for pdb in $(find ensemble/ -name '*.pdb' | grep -v C5); do
    combo=$(echo "$pdb" | grep -oP 'C[1-4]')
    cp "$pdb" bio3d_input/${combo}_$(basename "$pdb")
done

Rscript bio3d/bio3d_ensemble_nma.R
```

## Comparison Metrics

| Metric | What it measures | Good range |
|---|---|---|
| **RMSIP** | Mode subspace overlap (PCA vs ANM) | >0.5 significant, >0.7 excellent |
| **Spearman ρ** | Rank agreement on flexible residues | >0.6 good |
| **DCCM Pearson** | Agreement on residue coupling network | >0.6 good |
| **PC1 variance %** | How much variation is one motion | >50% = single dominant motion |
| **RMSD spread** | Conformational diversity of ensemble | 1–5 Å moderate, >10 Å very diverse |

## AF2 Ensemble Design

55 models per protein from ColabFold 1.6.1:

| Combo | MSA depth | Recycles | Seeds | Dropout | Models |
|---|---|---|---|---|---|
| C1 | 512:1024 | 3 | 3 | ON | 15 |
| C2 | 64:128 | 6 | 1 | OFF | 5 |
| C3 | 32:64 | 3 | 3 | ON | 15 |
| C4 | 16:32 | 6 | 1 | OFF | 5 |
| C5 | 512:1024 | 1 | 3 | ON | 15 |

## Key Finding: Inverse Accuracy Relationship

| Protein class | RMSD spread | Spearman ρ |
|---|---|---|
| Rigid (spread <2 Å) | 1.38 Å | **0.86** |
| Flexible (spread >5 Å) | 5.78 Å | **0.63** |

ANM is a harmonic (linear) approximation → most accurate for small fluctuations, degrades for large conformational changes.

## Bio3D: What it Adds Over ProDy

| Feature | ProDy | Bio3D |
|---|---|---|
| PCA eigenvalues | ✅ | ✅ (identical) |
| Per-residue RMSF | ✅ | ✅ |
| DCCM | ✅ | ✅ |
| **Pairwise RMSIP heatmap** | ❌ | ✅ |
| **Dynamics-based dendrogram** | ❌ | ✅ |
| **All-atom elastic network** | ❌ (Cα only) | ✅ |

## Output Files (single-structure mode)

| File | Content |
|---|---|
| `_comparison.png` | 4-panel: fluctuation overlay, scatter, mode overlap, CC difference |
| `_pc1_pc2.png` | Conformational space colored by AF2 combo |
| `_landscape.png` | pLDDT-colored + RMSD-colored energy landscape |
| `_pc1_profiles.png` | PC1 vs RMSD and PC1 vs pLDDT |
| `_scree.png` | Variance explained per principal component |
| `_crosscorr.png` | Side-by-side PCA vs ANM cross-correlation maps |
| `_projections.csv` | PC1–5 coordinates + pLDDT + RMSD per model |

## Gotchas

- **ProDy API**: `ensemble.getMeanCoords()` doesn't exist → use `ensemble.getCoordsets().mean(axis=0)`
- **RMSF dimension mismatch**: PCA eigenvectors are 3N (xyz), NMA fluctuations are N (per-residue). Reshape with `sapply` over residue indices
- **Bio3D pdbaln**: Requires MUSCLE for sequence alignment. For same-sequence ensembles, bypass entirely with `read.pdb()` + `fit.xyz()`
- **Filename collisions**: AF2 combos produce same-named PDB files. Prefix with combo (C1_, C2_) before Bio3D

## References

1. Amadei A et al. (1999) Proteins 36:419–424. (RMSIP threshold)
2. Bakan A et al. (2011) Bioinformatics 27:1575–1577. (ProDy)
3. Grant BJ et al. (2006) Bioinformatics 22:2695–2696. (Bio3D)
4. del Alamo D et al. (2022) eLife 11:e75751. (AF2 ensemble dynamics)
