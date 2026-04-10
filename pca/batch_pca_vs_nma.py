#!/usr/bin/env python3
"""
batch_pca_vs_nma.py
===================
Run PCA vs ANM comparison for each RT candidate using their
AF2 ensemble (C1-C5, 55 models each).

Groups PDBs by candidate name, runs PCA on each ensemble,
compares with ANM on the mean structure, produces per-candidate
plots and a combined summary CSV.

Usage:
    python3 -u batch_pca_vs_nma.py \
        --runs_dir ~/nma/all_runs/runs \
        --ref_dir ~/nma/queries \
        --out_dir ~/nma/pca_results \
        --n_modes 20
"""

import argparse
import csv
import glob
import os
import sys
import time
import re
import numpy as np
from collections import defaultdict
from pathlib import Path

import prody
prody.confProDy(verbosity='warning')


# ─── Gather ensemble PDBs grouped by candidate ──────────────────────────────

def gather_ensembles(runs_dir, candidates):
    """
    For each candidate, find all matching PDBs across C1-C5.
    Returns dict: candidate_id -> list of PDB paths
    """
    ensembles = defaultdict(list)

    for combo in ['C1', 'C2', 'C3', 'C4', 'C5']:
        combo_dir = os.path.join(runs_dir, combo)
        if not os.path.isdir(combo_dir):
            continue
        for pdb_path in glob.glob(os.path.join(combo_dir, '*.pdb')):
            fname = os.path.basename(pdb_path)
            # Match candidate ID (timestamp_hash pattern)
            for cand_id in candidates:
                if fname.startswith(cand_id):
                    ensembles[cand_id].append(pdb_path)
                    break

    return dict(ensembles)


# ─── Process one candidate ───────────────────────────────────────────────────

def process_one(cand_id, ensemble_pdbs, ref_pdb, n_modes, cutoff, out_dir, save_plots=True):
    """Run PCA + ANM on one candidate's ensemble."""

    result = {'candidate': cand_id, 'status': 'OK'}
    short_id = cand_id[-4:] if len(cand_id) > 4 else cand_id

    try:
        # ── Load reference ──
        ref_struct = prody.parsePDB(ref_pdb)
        ref_ca = ref_struct.select('calpha')
        if ref_ca is None:
            result['status'] = 'NO_REF_CA'
            return result
        n_ca = ref_ca.numAtoms()
        resnums = ref_ca.getResnums()

        # ── Build ensemble ──
        ensemble = prody.Ensemble(short_id)
        ensemble.setAtoms(ref_ca)
        ensemble.setCoords(ref_ca.getCoords())

        labels = []
        plddts = []
        rmsds = []
        skipped = 0

        for pdb_path in sorted(ensemble_pdbs):
            try:
                s = prody.parsePDB(pdb_path)
                ca = s.select('calpha')
                if ca is None or ca.numAtoms() != n_ca:
                    skipped += 1
                    continue

                # pLDDT from B-factors
                betas = ca.getBetas()
                mean_plddt = np.mean(betas)
                if mean_plddt <= 1.0:
                    mean_plddt *= 100.0
                plddts.append(mean_plddt)

                # Superimpose and get RMSD
                prody.calcTransformation(ca, ref_ca).apply(ca)
                rmsds.append(prody.calcRMSD(ca, ref_ca))

                ensemble.addCoordset(ca.getCoords())

                # Label: combo_rank
                fname = os.path.basename(pdb_path)
                combo = os.path.basename(os.path.dirname(pdb_path))
                rank = re.search(r'rank_(\d+)', fname)
                model = re.search(r'model_(\d+)', fname)
                seed = re.search(r'seed_(\d+)', fname)
                label = f"{combo}_r{rank.group(1) if rank else '?'}_m{model.group(1) if model else '?'}_s{seed.group(1) if seed else '?'}"
                labels.append(label)

            except Exception:
                skipped += 1

        n_conf = ensemble.numCoordsets()
        if n_conf < 3:
            result['status'] = f'TOO_FEW_CONF ({n_conf})'
            return result

        plddts = np.array(plddts)
        rmsds = np.array(rmsds)

        result['n_conformations'] = n_conf
        result['n_skipped'] = skipped
        result['n_residues'] = n_ca
        result['plddt_mean'] = float(np.mean(plddts))
        result['plddt_min'] = float(np.min(plddts))
        result['plddt_max'] = float(np.max(plddts))
        result['rmsd_mean'] = float(np.mean(rmsds))
        result['rmsd_min'] = float(np.min(rmsds))
        result['rmsd_max'] = float(np.max(rmsds))
        result['rmsd_spread'] = float(np.max(rmsds) - np.min(rmsds))

        # Iterative superposition
        ensemble.iterpose()

        # ── PCA ──
        pca = prody.PCA(short_id)
        pca.buildCovariance(ensemble)
        n_pca = min(n_modes, n_conf - 1)
        pca.calcModes(n_modes=n_pca)

        eigvals = pca.getEigvals()
        total_var = eigvals.sum()
        result['pc1_variance'] = float(eigvals[0] / total_var * 100)
        result['pc2_variance'] = float(eigvals[1] / total_var * 100) if len(eigvals) > 1 else 0
        result['pc3_variance'] = float(eigvals[2] / total_var * 100) if len(eigvals) > 2 else 0
        cumvar3 = float(np.sum(eigvals[:3]) / total_var * 100) if len(eigvals) >= 3 else float(np.sum(eigvals) / total_var * 100)
        result['cumvar_3pc'] = cumvar3

        # ── ANM ──
        mean_coords = ensemble.getCoordsets().mean(axis=0)
        atoms_copy = ensemble.getAtoms().copy()
        atoms_copy.setCoords(mean_coords)

        anm = prody.ANM(short_id)
        anm.buildHessian(atoms_copy, cutoff=cutoff)
        anm.calcModes(n_modes=n_modes, zeros=False)

        result['anm_eigenval_1'] = float(anm.getEigvals()[0])

        # ── Compare ──
        pca_sqf = prody.calcSqFlucts(pca)
        anm_sqf = prody.calcSqFlucts(anm)
        pca_norm = pca_sqf / pca_sqf.max()
        anm_norm = anm_sqf / anm_sqf.max()

        from scipy.stats import spearmanr
        result['fluct_pearson'] = float(np.corrcoef(pca_norm, anm_norm)[0, 1])
        result['fluct_spearman'] = float(spearmanr(pca_norm, anm_norm)[0])

        # RMSIP
        n_overlap = min(10, pca.numModes(), anm.numModes())
        pca_vecs = pca.getEigvecs()[:, :n_overlap]
        anm_vecs = anm.getEigvecs()[:, :n_overlap]
        overlap_mat = np.dot(pca_vecs.T, anm_vecs)
        rmsip = float(np.sqrt(np.sum(overlap_mat ** 2) / n_overlap))
        result['rmsip'] = rmsip
        result['subspace_overlap'] = float(np.sum(overlap_mat ** 2) / n_overlap)

        # PC1→ANM overlap
        pc1_overlaps = overlap_mat[0, :] ** 2
        result['pc1_best_anm_overlap'] = float(np.max(pc1_overlaps))
        result['pc1_anm_subspace_overlap'] = float(np.sum(pc1_overlaps))

        # Cross-correlation
        pca_cc = prody.calcCrossCorr(pca)
        anm_cc = prody.calcCrossCorr(anm)
        mask = np.triu_indices_from(pca_cc, k=1)
        result['crosscorr_pearson'] = float(np.corrcoef(pca_cc[mask], anm_cc[mask])[0, 1])

        # ── Plots ──
        if save_plots:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'{short_id} — PCA ({n_conf} conf) vs ANM', fontsize=14)

            # Fluctuations
            ax = axes[0, 0]
            ax.plot(resnums, pca_norm, 'r-', alpha=0.7, lw=1, label='PCA')
            ax.plot(resnums, anm_norm, 'b-', alpha=0.7, lw=1, label='ANM')
            ax.set_xlabel('Residue')
            ax.set_ylabel('Norm. Fluctuation')
            ax.set_title(f'Pearson={result["fluct_pearson"]:.3f}, Spearman={result["fluct_spearman"]:.3f}')
            ax.legend()
            ax.set_xlim(resnums[0], resnums[-1])

            # PC1 vs PC2 colored by combo
            ax = axes[0, 1]
            projection = prody.calcProjection(ensemble, pca[:min(2, pca.numModes())])
            combo_colors = {'C1': '#E74C3C', 'C2': '#3498DB', 'C3': '#2ECC71', 'C4': '#9B59B6', 'C5': '#F39C12'}
            for i in range(projection.shape[0]):
                combo = labels[i].split('_')[0] if i < len(labels) else '?'
                ax.scatter(projection[i, 0], projection[i, 1] if projection.shape[1] > 1 else 0,
                           c=combo_colors.get(combo, 'gray'), s=60, edgecolors='k', lw=0.5)
            for combo, color in combo_colors.items():
                if any(l.startswith(combo) for l in labels):
                    ax.scatter([], [], c=color, s=60, edgecolors='k', lw=0.5, label=combo)
            ax.legend(fontsize=8)
            ax.set_xlabel(f'PC1 ({result["pc1_variance"]:.1f}%)')
            ax.set_ylabel(f'PC2 ({result["pc2_variance"]:.1f}%)')
            ax.set_title('Conformational Space')

            # Landscape: pLDDT
            ax = axes[1, 0]
            sc = ax.scatter(projection[:, 0], projection[:, 1] if projection.shape[1] > 1 else np.zeros(len(projection)),
                            c=plddts, cmap='RdYlGn', s=80, edgecolors='k', lw=0.5, vmin=50, vmax=100)
            plt.colorbar(sc, ax=ax, label='pLDDT', shrink=0.8)
            ax.set_xlabel(f'PC1 ({result["pc1_variance"]:.1f}%)')
            ax.set_ylabel(f'PC2 ({result["pc2_variance"]:.1f}%)')
            ax.set_title('Landscape (pLDDT)')

            # Landscape: RMSD
            ax = axes[1, 1]
            sc2 = ax.scatter(projection[:, 0], projection[:, 1] if projection.shape[1] > 1 else np.zeros(len(projection)),
                             c=rmsds, cmap='coolwarm', s=80, edgecolors='k', lw=0.5)
            plt.colorbar(sc2, ax=ax, label='RMSD to ref (Å)', shrink=0.8)
            ax.set_xlabel(f'PC1 ({result["pc1_variance"]:.1f}%)')
            ax.set_ylabel(f'PC2 ({result["pc2_variance"]:.1f}%)')
            ax.set_title('Landscape (RMSD)')

            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f'{short_id}_pca_nma.png'), dpi=120, bbox_inches='tight')
            plt.close()

    except Exception as e:
        result['status'] = f'ERROR: {e}'

    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch PCA vs NMA for RT candidates")
    parser.add_argument("--runs_dir", required=True, help="Directory with C1-C5 subdirs")
    parser.add_argument("--ref_dir", required=True, help="Directory with reference/query PDBs")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--n_modes", type=int, default=20)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--no_plots", action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Find all reference PDBs (the 36 candidates)
    ref_pdbs = {}
    for pdb_path in sorted(glob.glob(os.path.join(args.ref_dir, '*.pdb'))):
        fname = os.path.basename(pdb_path).replace('.pdb', '')
        ref_pdbs[fname] = pdb_path

    print(f"Found {len(ref_pdbs)} reference PDBs", flush=True)

    # Gather ensemble PDBs grouped by candidate
    candidates = list(ref_pdbs.keys())
    ensembles = gather_ensembles(args.runs_dir, candidates)

    print(f"Found ensembles for {len(ensembles)} candidates", flush=True)
    for cid in sorted(ensembles):
        print(f"  {cid[-15:]}: {len(ensembles[cid])} models", flush=True)
    print(flush=True)

    # Process each candidate
    fieldnames = [
        'candidate', 'status', 'n_conformations', 'n_skipped', 'n_residues',
        'plddt_mean', 'plddt_min', 'plddt_max',
        'rmsd_mean', 'rmsd_min', 'rmsd_max', 'rmsd_spread',
        'pc1_variance', 'pc2_variance', 'pc3_variance', 'cumvar_3pc',
        'anm_eigenval_1',
        'fluct_pearson', 'fluct_spearman', 'rmsip', 'subspace_overlap',
        'pc1_best_anm_overlap', 'pc1_anm_subspace_overlap',
        'crosscorr_pearson',
    ]

    results = []
    for i, cand_id in enumerate(sorted(ensembles), 1):
        if cand_id not in ref_pdbs:
            print(f"  [{i}/{len(ensembles)}] ✗ {cand_id[-8:]}: no reference PDB", flush=True)
            continue

        t0 = time.time()
        res = process_one(
            cand_id, ensembles[cand_id], ref_pdbs[cand_id],
            args.n_modes, args.cutoff, args.out_dir,
            save_plots=not args.no_plots
        )
        elapsed = time.time() - t0
        results.append(res)

        tag = "✓" if res['status'] == 'OK' else "✗"
        rmsip = res.get('rmsip', 0)
        pc1 = res.get('pc1_variance', 0)
        print(f"  [{i}/{len(ensembles)}] {tag} {cand_id[-8:]}: "
              f"n={res.get('n_conformations','?')}, "
              f"PC1={pc1:.1f}%, RMSIP={rmsip:.3f}, "
              f"({elapsed:.1f}s)", flush=True)

    # Write summary CSV
    csv_path = os.path.join(args.out_dir, 'pca_vs_nma_summary.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in sorted(results, key=lambda x: x['candidate']):
            for k, v in r.items():
                if isinstance(v, float):
                    r[k] = round(v, 4)
            w.writerow(r)

    print(f"\nSummary: {csv_path}", flush=True)

    # Quick ranking
    ok = [r for r in results if r['status'] == 'OK']
    if ok:
        print(f"\n{'ID':>8} {'#Conf':>5} {'PC1%':>6} {'RMSIP':>6} {'Spear':>6} {'CC':>6} {'RMSD_sp':>7} {'pLDDT':>6}", flush=True)
        print('-' * 60, flush=True)
        for r in sorted(ok, key=lambda x: -x.get('rmsip', 0)):
            print(f"{r['candidate'][-8:]:>8} {r.get('n_conformations',0):>5} "
                  f"{r.get('pc1_variance',0):>6.1f} {r.get('rmsip',0):>6.3f} "
                  f"{r.get('fluct_spearman',0):>6.3f} {r.get('crosscorr_pearson',0):>6.3f} "
                  f"{r.get('rmsd_spread',0):>7.2f} {r.get('plddt_mean',0):>6.1f}", flush=True)

    n_ok = sum(1 for r in results if r['status'] == 'OK')
    print(f"\nDone. {n_ok}/{len(results)} succeeded.", flush=True)


if __name__ == "__main__":
    main()
