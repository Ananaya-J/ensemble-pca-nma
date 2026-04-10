#!/usr/bin/env python3
"""
pca_vs_nma.py
=============
PCA on AF2 ensemble conformations vs ProDy ANM normal modes.

1. Load all ensemble PDBs, superimpose on Cα
2. Run PCA on Cα coordinate deviations
3. Run ANM on the mean structure
4. Compare: RMSIP, per-residue RMSF correlation, mode overlap
5. Generate plots

Usage:
    python3 -u pca_vs_nma.py \
        --ensemble_dir /path/to/8ygj_ensemble \
        --ref_pdb 8ygj_fixed.pdb \
        --n_modes 20 \
        --out_prefix 8ygj_pca_vs_nma
"""

import argparse
import csv
import glob
import os
import sys
import time
import numpy as np

import prody
prody.confProDy(verbosity='warning')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load and superimpose ensemble
# ═══════════════════════════════════════════════════════════════════════════════

def load_ensemble(ensemble_dir, ref_pdb=None, exclude_combos=None):
    """Load all PDBs, extract Cα, superimpose onto reference. Optionally exclude combos."""

    pdb_files = sorted(glob.glob(os.path.join(ensemble_dir, '**', '*.pdb'), recursive=True))

    # Filter out excluded combos
    if exclude_combos:
        before = len(pdb_files)
        pdb_files = [p for p in pdb_files if not any(f'/{ex}/' in p for ex in exclude_combos)]
        print(f"  Excluded {exclude_combos}: {before} → {len(pdb_files)} PDBs", flush=True)

    print(f"  Found {len(pdb_files)} PDB files", flush=True)

    if not pdb_files:
        sys.exit("No PDB files found")

    # Parse reference (or use first ensemble member)
    if ref_pdb:
        ref_struct = prody.parsePDB(ref_pdb)
    else:
        ref_struct = prody.parsePDB(pdb_files[0])
    ref_ca = ref_struct.select('calpha')
    n_ca = ref_ca.numAtoms()
    resnums = ref_ca.getResnums()
    resnames = ref_ca.getResnames()

    print(f"  Reference: {n_ca} Cα atoms", flush=True)

    # Build ensemble
    ensemble = prody.Ensemble('AF2_ensemble')
    ensemble.setAtoms(ref_ca)
    ensemble.setCoords(ref_ca.getCoords())

    labels = []
    plddts = []
    rmsds_to_ref = []
    skipped = 0
    for pdb_path in pdb_files:
        try:
            s = prody.parsePDB(pdb_path)
            ca = s.select('calpha')
            if ca is None or ca.numAtoms() != n_ca:
                skipped += 1
                continue

            # Extract mean pLDDT from B-factor column (AF2 convention)
            bfactors = ca.getBetas()
            mean_plddt = np.mean(bfactors)
            # Normalize: AF2 uses 0-100 scale
            if mean_plddt <= 1.0:
                mean_plddt *= 100.0
            plddts.append(mean_plddt)

            # RMSD to reference before superposition
            prody.calcTransformation(ca, ref_ca).apply(ca)
            rmsd = prody.calcRMSD(ca, ref_ca)
            rmsds_to_ref.append(rmsd)

            ensemble.addCoordset(ca.getCoords())

            # Extract label: combo_model_seed
            fname = os.path.basename(pdb_path)
            parent = os.path.basename(os.path.dirname(pdb_path))
            labels.append(f"{parent}_{fname.split('_model_')[1].split('.')[0] if '_model_' in fname else fname[:10]}")
        except Exception as e:
            skipped += 1

    print(f"  Loaded {ensemble.numCoordsets()} conformations ({skipped} skipped)", flush=True)
    print(f"  pLDDT range: {min(plddts):.1f} - {max(plddts):.1f}", flush=True)
    print(f"  RMSD to ref range: {min(rmsds_to_ref):.2f} - {max(rmsds_to_ref):.2f} Å", flush=True)

    # Superimpose all onto mean (iterative)
    ensemble.iterpose()

    return ensemble, resnums, resnames, labels, np.array(plddts), np.array(rmsds_to_ref)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PCA
# ═══════════════════════════════════════════════════════════════════════════════

def run_pca(ensemble, n_modes=20):
    """Run PCA on the superimposed ensemble."""

    t0 = time.time()
    pca = prody.PCA('AF2_PCA')
    pca.buildCovariance(ensemble)
    pca.calcModes(n_modes=n_modes)

    elapsed = time.time() - t0
    print(f"  PCA: done in {elapsed:.1f}s", flush=True)
    print(f"  PCA: top 5 eigenvalues: {pca.getEigvals()[:5].round(4)}", flush=True)

    # Variance explained
    eigvals = pca.getEigvals()
    total_var = eigvals.sum()
    cumvar = np.cumsum(eigvals) / total_var * 100
    for i in range(min(5, len(eigvals))):
        print(f"    PC{i+1}: {eigvals[i]/total_var*100:.1f}% variance (cumulative: {cumvar[i]:.1f}%)", flush=True)

    return pca


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ANM
# ═══════════════════════════════════════════════════════════════════════════════

def run_anm(ensemble, n_modes=20, cutoff=15.0):
    """Run ANM on the mean structure of the ensemble."""

    t0 = time.time()
    mean_coords = ensemble.getMeanCoords()

    # Create a temporary AtomGroup with mean coords
    atoms = ensemble.getAtoms().copy()
    atoms.setCoords(mean_coords)

    anm = prody.ANM('ANM')
    anm.buildHessian(atoms, cutoff=cutoff)
    anm.calcModes(n_modes=n_modes, zeros=False)

    elapsed = time.time() - t0
    print(f"  ANM: done in {elapsed:.1f}s", flush=True)
    print(f"  ANM: top 5 eigenvalues: {anm.getEigvals()[:5].round(4)}", flush=True)

    return anm


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Comparison metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compare_pca_nma(pca, anm, n_overlap=10):
    """Compare PCA and ANM modes."""
    from scipy.stats import spearmanr

    # ── Per-residue fluctuations ──
    pca_sqflucts = prody.calcSqFlucts(pca)
    anm_sqflucts = prody.calcSqFlucts(anm)

    pca_norm = pca_sqflucts / pca_sqflucts.max()
    anm_norm = anm_sqflucts / anm_sqflucts.max()

    pearson = np.corrcoef(pca_norm, anm_norm)[0, 1]
    spearman, _ = spearmanr(pca_norm, anm_norm)

    # ── RMSIP (Root Mean Square Inner Product) ──
    # Standard metric for comparing two sets of modes
    # RMSIP = sqrt( (1/n) * sum_i sum_j (v_i · w_j)^2 )
    n = min(n_overlap, pca.numModes(), anm.numModes())
    pca_vecs = pca.getEigvecs()[:, :n]
    anm_vecs = anm.getEigvecs()[:, :n]

    overlap_matrix = np.dot(pca_vecs.T, anm_vecs)  # (n, n)
    rmsip = np.sqrt(np.sum(overlap_matrix ** 2) / n)

    # Subspace overlap (same as before)
    subspace_overlap = np.sum(overlap_matrix ** 2) / n

    # Per-mode overlap
    # For each PCA mode, how well is it captured by the ANM subspace?
    pca_mode_overlap = np.sum(overlap_matrix ** 2, axis=1)
    # For each ANM mode, how well is it captured by the PCA subspace?
    anm_mode_overlap = np.sum(overlap_matrix ** 2, axis=0)

    # ── Cross-correlation comparison ──
    pca_cc = prody.calcCrossCorr(pca)
    anm_cc = prody.calcCrossCorr(anm)
    mask = np.triu_indices_from(pca_cc, k=1)
    cc_pearson = np.corrcoef(pca_cc[mask], anm_cc[mask])[0, 1]

    return {
        'fluctuation_pearson': pearson,
        'fluctuation_spearman': spearman,
        'rmsip': rmsip,
        'subspace_overlap': subspace_overlap,
        'pca_mode_overlap': pca_mode_overlap,
        'anm_mode_overlap': anm_mode_overlap,
        'cross_corr_pearson': cc_pearson,
        'n_modes_compared': n,
        'pca_sqflucts': pca_sqflucts,
        'anm_sqflucts': anm_sqflucts,
        'pca_cc': pca_cc,
        'anm_cc': anm_cc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Plots
# ═══════════════════════════════════════════════════════════════════════════════

def make_plots(pca, anm, ensemble, comparison, resnums, labels, plddts, rmsds, out_prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_res = len(resnums)

    # ── Figure 1: 4-panel comparison ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    pca_norm = comparison['pca_sqflucts'] / comparison['pca_sqflucts'].max()
    anm_norm = comparison['anm_sqflucts'] / comparison['anm_sqflucts'].max()

    # 1a. Per-residue fluctuations
    ax = axes[0, 0]
    ax.plot(resnums, pca_norm, 'r-', alpha=0.7, lw=1.2, label='PCA (AF2 ensemble)')
    ax.plot(resnums, anm_norm, 'b-', alpha=0.7, lw=1.2, label='ANM (elastic network)')
    ax.set_xlabel('Residue Number')
    ax.set_ylabel('Normalized Squared Fluctuation')
    ax.set_title(f'PCA vs ANM Fluctuations (Pearson r={comparison["fluctuation_pearson"]:.3f})')
    ax.legend()
    ax.set_xlim(resnums[0], resnums[-1])

    # 1b. Scatter
    ax = axes[0, 1]
    ax.scatter(anm_norm, pca_norm, s=8, alpha=0.5, c='steelblue')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.set_xlabel('ANM (normalized)')
    ax.set_ylabel('PCA (normalized)')
    ax.set_title(f'Spearman ρ={comparison["fluctuation_spearman"]:.3f}')
    ax.set_aspect('equal')

    # 1c. Per-mode overlap (PCA modes captured by ANM)
    ax = axes[1, 0]
    n_m = len(comparison['pca_mode_overlap'])
    modes = np.arange(1, n_m + 1)
    ax.bar(modes - 0.15, comparison['pca_mode_overlap'], 0.3, color='red', alpha=0.7, label='PCA→ANM')
    ax.bar(modes + 0.15, comparison['anm_mode_overlap'], 0.3, color='blue', alpha=0.7, label='ANM→PCA')
    ax.axhline(y=1.0, color='k', ls='--', alpha=0.3)
    ax.set_xlabel('Mode #')
    ax.set_ylabel('Subspace Overlap')
    ax.set_title(f'RMSIP = {comparison["rmsip"]:.3f} (top {n_m} modes)')
    ax.legend()
    ax.set_xticks(modes)
    ax.set_ylim(0, 1.1)

    # 1d. Cross-correlation difference
    ax = axes[1, 1]
    cc_diff = comparison['pca_cc'] - comparison['anm_cc']
    im = ax.imshow(cc_diff, cmap='RdBu_r', vmin=-1, vmax=1,
                   extent=[resnums[0], resnums[-1], resnums[-1], resnums[0]])
    plt.colorbar(im, ax=ax, shrink=0.8, label='PCA − ANM')
    ax.set_title(f'Cross-Correlation Difference (r={comparison["cross_corr_pearson"]:.3f})')
    ax.set_xlabel('Residue')
    ax.set_ylabel('Residue')

    plt.tight_layout()
    plt.savefig(f'{out_prefix}_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_comparison.png", flush=True)

    # ── Figure 2: PC1 vs PC2 scatter (colored by combo) ──
    fig, ax = plt.subplots(figsize=(10, 8))

    projection = prody.calcProjection(ensemble, pca[:2])  # project onto PC1, PC2

    # Color by combo
    combo_colors = {'C1': '#E74C3C', 'C2': '#3498DB', 'C3': '#2ECC71',
                    'C4': '#9B59B6', 'C5': '#F39C12'}
    for i in range(projection.shape[0]):
        combo = labels[i].split('_')[0] if i < len(labels) else 'C?'
        color = combo_colors.get(combo, '#95A5A6')
        ax.scatter(projection[i, 0], projection[i, 1], c=color, s=80,
                   edgecolors='black', linewidth=0.5, zorder=3)

    # Legend
    for combo, color in combo_colors.items():
        ax.scatter([], [], c=color, s=80, edgecolors='black', linewidth=0.5, label=combo)
    ax.legend(title='AF2 Combo', fontsize=10)

    eigvals = pca.getEigvals()
    total_var = eigvals.sum()
    ax.set_xlabel(f'PC1 ({eigvals[0]/total_var*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({eigvals[1]/total_var*100:.1f}% variance)')
    ax.set_title(f'AF2 Ensemble PCA — {projection.shape[0]} conformations')
    ax.axhline(0, color='gray', alpha=0.3, ls='--')
    ax.axvline(0, color='gray', alpha=0.3, ls='--')

    plt.tight_layout()
    plt.savefig(f'{out_prefix}_pc1_pc2.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_pc1_pc2.png", flush=True)

    # ── Figure 3: Side-by-side cross-correlation maps ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    im1 = ax1.imshow(comparison['pca_cc'], cmap='RdBu_r', vmin=-1, vmax=1,
                      extent=[resnums[0], resnums[-1], resnums[-1], resnums[0]])
    ax1.set_title('PCA Cross-Correlation')
    plt.colorbar(im1, ax=ax1, shrink=0.8)
    im2 = ax2.imshow(comparison['anm_cc'], cmap='RdBu_r', vmin=-1, vmax=1,
                      extent=[resnums[0], resnums[-1], resnums[-1], resnums[0]])
    ax2.set_title('ANM Cross-Correlation')
    plt.colorbar(im2, ax=ax2, shrink=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel('Residue')
        ax.set_ylabel('Residue')
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_crosscorr.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_crosscorr.png", flush=True)

    # ── Figure 4: Variance explained (scree plot) ──
    fig, ax = plt.subplots(figsize=(8, 5))
    n_plot = min(20, len(eigvals))
    modes = np.arange(1, n_plot + 1)
    cumvar = np.cumsum(eigvals[:n_plot]) / total_var * 100
    ax.bar(modes, eigvals[:n_plot] / total_var * 100, color='steelblue', alpha=0.7, label='Individual')
    ax.plot(modes, cumvar, 'r-o', markersize=5, label='Cumulative')
    ax.set_xlabel('Principal Component')
    ax.set_ylabel('Variance Explained (%)')
    ax.set_title('PCA Scree Plot')
    ax.legend()
    ax.set_xticks(modes)
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_scree.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_scree.png", flush=True)

    # ── Figure 5: PC1 vs PC2 colored by pLDDT (pseudo-energy landscape) ──
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    projection = prody.calcProjection(ensemble, pca[:2])
    eigvals = pca.getEigvals()
    total_var = eigvals.sum()

    # 5a. pLDDT colored (higher pLDDT ≈ lower energy / more stable)
    ax = axes[0]
    sc = ax.scatter(projection[:, 0], projection[:, 1], c=plddts, cmap='RdYlGn',
                    s=120, edgecolors='black', linewidth=0.5, vmin=50, vmax=100, zorder=3)
    plt.colorbar(sc, ax=ax, label='Mean pLDDT', shrink=0.8)
    # Add labels
    for i in range(len(labels)):
        combo = labels[i].split('_')[0] if i < len(labels) else ''
        ax.annotate(combo, (projection[i, 0], projection[i, 1]),
                    fontsize=7, ha='center', va='bottom', alpha=0.7)
    ax.set_xlabel(f'PC1 ({eigvals[0]/total_var*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({eigvals[1]/total_var*100:.1f}%)')
    ax.set_title('Conformational Landscape (colored by pLDDT)')
    ax.axhline(0, color='gray', alpha=0.2, ls='--')
    ax.axvline(0, color='gray', alpha=0.2, ls='--')

    # 5b. Pseudo free energy: -ln(density)
    ax = axes[1]
    # With few points, use RMSD to ref as energy proxy instead of density
    sc2 = ax.scatter(projection[:, 0], projection[:, 1], c=rmsds, cmap='coolwarm',
                     s=120, edgecolors='black', linewidth=0.5, zorder=3)
    plt.colorbar(sc2, ax=ax, label='RMSD to reference (Å)', shrink=0.8)
    for i in range(len(labels)):
        combo = labels[i].split('_')[0] if i < len(labels) else ''
        ax.annotate(combo, (projection[i, 0], projection[i, 1]),
                    fontsize=7, ha='center', va='bottom', alpha=0.7)
    ax.set_xlabel(f'PC1 ({eigvals[0]/total_var*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({eigvals[1]/total_var*100:.1f}%)')
    ax.set_title('Conformational Landscape (colored by RMSD to ref)')
    ax.axhline(0, color='gray', alpha=0.2, ls='--')
    ax.axvline(0, color='gray', alpha=0.2, ls='--')

    plt.tight_layout()
    plt.savefig(f'{out_prefix}_landscape.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_landscape.png", flush=True)

    # ── Figure 6: PC1 vs RMSD and PC1 vs pLDDT ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    combo_colors = {'C1': '#E74C3C', 'C2': '#3498DB', 'C3': '#2ECC71',
                    'C4': '#9B59B6', 'C5': '#F39C12'}
    for i in range(len(labels)):
        combo = labels[i].split('_')[0]
        ax.scatter(projection[i, 0], rmsds[i], c=combo_colors.get(combo, 'gray'),
                   s=80, edgecolors='black', linewidth=0.5, zorder=3)
    ax.set_xlabel(f'PC1 ({eigvals[0]/total_var*100:.1f}%)')
    ax.set_ylabel('RMSD to reference (Å)')
    ax.set_title('Conformational Change along PC1')
    # Legend
    for combo, color in combo_colors.items():
        if any(labels[i].startswith(combo) for i in range(len(labels))):
            ax.scatter([], [], c=color, s=80, edgecolors='black', linewidth=0.5, label=combo)
    ax.legend(fontsize=9)

    ax = axes[1]
    for i in range(len(labels)):
        combo = labels[i].split('_')[0]
        ax.scatter(projection[i, 0], plddts[i], c=combo_colors.get(combo, 'gray'),
                   s=80, edgecolors='black', linewidth=0.5, zorder=3)
    ax.set_xlabel(f'PC1 ({eigvals[0]/total_var*100:.1f}%)')
    ax.set_ylabel('Mean pLDDT')
    ax.set_title('Confidence along PC1')
    for combo, color in combo_colors.items():
        if any(labels[i].startswith(combo) for i in range(len(labels))):
            ax.scatter([], [], c=color, s=80, edgecolors='black', linewidth=0.5, label=combo)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{out_prefix}_pc1_profiles.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_prefix}_pc1_profiles.png", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. CSV outputs
# ═══════════════════════════════════════════════════════════════════════════════

def save_outputs(pca, anm, ensemble, comparison, resnums, resnames, labels, plddts, rmsds, out_prefix):
    # Per-residue CSV
    with open(f'{out_prefix}_per_residue.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['resnum', 'resname', 'pca_sqfluct', 'anm_sqfluct', 'pca_norm', 'anm_norm'])
        pn = comparison['pca_sqflucts'] / comparison['pca_sqflucts'].max()
        an = comparison['anm_sqflucts'] / comparison['anm_sqflucts'].max()
        for i in range(len(resnums)):
            w.writerow([int(resnums[i]), resnames[i],
                        f'{comparison["pca_sqflucts"][i]:.6f}',
                        f'{comparison["anm_sqflucts"][i]:.6f}',
                        f'{pn[i]:.6f}', f'{an[i]:.6f}'])
    print(f"  Saved: {out_prefix}_per_residue.csv", flush=True)

    # Summary
    with open(f'{out_prefix}_summary.txt', 'w') as f:
        f.write(f"PCA vs ANM Comparison\n{'='*50}\n\n")
        f.write(f"Ensemble: {ensemble.numCoordsets()} conformations\n")
        f.write(f"Residues: {len(resnums)}\n\n")
        eigvals = pca.getEigvals()
        total_var = eigvals.sum()
        f.write(f"PCA Variance Explained:\n")
        for i in range(min(10, len(eigvals))):
            f.write(f"  PC{i+1}: {eigvals[i]/total_var*100:.1f}%\n")
        f.write(f"\nAgreement Metrics:\n")
        f.write(f"  Fluctuation Pearson:  {comparison['fluctuation_pearson']:.4f}\n")
        f.write(f"  Fluctuation Spearman: {comparison['fluctuation_spearman']:.4f}\n")
        f.write(f"  RMSIP:                {comparison['rmsip']:.4f}\n")
        f.write(f"  Subspace Overlap:     {comparison['subspace_overlap']:.4f}\n")
        f.write(f"  Cross-Corr Pearson:   {comparison['cross_corr_pearson']:.4f}\n\n")
        f.write(f"Per-mode overlap (PCA→ANM):\n")
        for i, ov in enumerate(comparison['pca_mode_overlap']):
            f.write(f"  PC{i+1}: {ov:.4f}\n")
    print(f"  Saved: {out_prefix}_summary.txt", flush=True)

    # Projection coordinates for each conformation
    projection = prody.calcProjection(ensemble, pca[:min(5, pca.numModes())])
    with open(f'{out_prefix}_projections.csv', 'w', newline='') as f:
        w = csv.writer(f)
        header = ['label', 'plddt', 'rmsd_to_ref'] + [f'PC{i+1}' for i in range(projection.shape[1])]
        w.writerow(header)
        for i in range(projection.shape[0]):
            label = labels[i] if i < len(labels) else f'conf_{i}'
            plddt = f'{plddts[i]:.1f}' if i < len(plddts) else 'NA'
            rmsd = f'{rmsds[i]:.3f}' if i < len(rmsds) else 'NA'
            w.writerow([label, plddt, rmsd] + [f'{projection[i,j]:.4f}' for j in range(projection.shape[1])])
    print(f"  Saved: {out_prefix}_projections.csv", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="PCA on AF2 ensemble vs ProDy ANM")
    parser.add_argument("--ensemble_dir", required=True, help="Directory with ensemble PDBs")
    parser.add_argument("--ref_pdb", default=None, help="Reference PDB for alignment (default: first ensemble member)")
    parser.add_argument("--n_modes", type=int, default=20)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--out_prefix", default="pca_vs_nma")
    parser.add_argument("--exclude", nargs='*', default=[], help="Combo names to exclude (e.g. C5)")
    args = parser.parse_args()

    print(f"PCA vs NMA: {args.ensemble_dir}", flush=True)
    print(f"Modes: {args.n_modes}, ANM cutoff: {args.cutoff} Å", flush=True)
    print(flush=True)

    print("[1/5] Loading ensemble...", flush=True)
    ensemble, resnums, resnames, labels, plddts, rmsds = load_ensemble(
        args.ensemble_dir, args.ref_pdb, exclude_combos=args.exclude)
    print(flush=True)

    print("[2/5] Running PCA...", flush=True)
    pca = run_pca(ensemble, n_modes=args.n_modes)
    print(flush=True)

    print("[3/5] Running ANM on mean structure...", flush=True)
    anm = run_anm(ensemble, n_modes=args.n_modes, cutoff=args.cutoff)
    print(flush=True)

    print("[4/5] Comparing PCA vs ANM...", flush=True)
    comparison = compare_pca_nma(pca, anm, n_overlap=min(10, args.n_modes))

    print(f"\n{'='*55}", flush=True)
    print(f"RESULTS", flush=True)
    print(f"{'='*55}", flush=True)
    print(f"  Conformations:        {ensemble.numCoordsets()}", flush=True)
    print(f"  Fluctuation Pearson:  {comparison['fluctuation_pearson']:.4f}", flush=True)
    print(f"  Fluctuation Spearman: {comparison['fluctuation_spearman']:.4f}", flush=True)
    print(f"  RMSIP:                {comparison['rmsip']:.4f}", flush=True)
    print(f"  Subspace Overlap:     {comparison['subspace_overlap']:.4f}", flush=True)
    print(f"  Cross-Corr Pearson:   {comparison['cross_corr_pearson']:.4f}", flush=True)
    print(flush=True)

    print("[5/5] Saving outputs and plots...", flush=True)
    save_outputs(pca, anm, ensemble, comparison, resnums, resnames, labels, plddts, rmsds, args.out_prefix)
    make_plots(pca, anm, ensemble, comparison, resnums, labels, plddts, rmsds, args.out_prefix)

    print("\nDone!", flush=True)


if __name__ == "__main__":
    main()
