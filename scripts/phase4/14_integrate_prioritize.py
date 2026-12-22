#!/usr/bin/env python
"""Phase 4 — Step: Integrated prioritization (modules AND genes).

Implements the USER-APPROVED scoring framework (2026-07-19):
  MODULE: 0.60*InternalBlock + 0.40*ExternalBlock (min-max normalized layers)
    Internal = mean(A1 coherence, A2 peak|d|*bootstrap, A3 dynamic_ratio)
    External = weighted mean(E2 net *1.0, E3 reg *0.5, E5 disease *1.0)
    E4 brain = eligibility gate (all pass, not weighted)
    E1 perturbation = null soft-fail (reported, zero weight)
  GENE: 0.45*proximity + 0.40*disease + 0.15*regulatory (min-max normalized)
Sensitivity over 50/50, 60/40, 70/30 internal:external with Spearman + tier change.
Regenerate-don't-patch: run to reproduce all ranked tables from consolidated matrices.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pickle
from scipy.stats import spearmanr
from _phase4_config import TABLES_DIR, CHECKPOINTS_DIR, ensure_dirs

W_INTERNAL_DEFAULT = 0.60          # APPROVED module internal weight
EXT_LAYER_W = {"n_E2": 1.0, "n_E3": 0.5, "n_E5": 1.0}
GENE_W = {"proximity": 0.45, "disease": 0.40, "regulatory": 0.15}
SENS_SCHEMES = {"50/50": 0.50, "60/40": 0.60, "70/30": 0.70}


def mm(s):
    s = pd.to_numeric(s, errors="coerce"); lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)


def score_modules(cons):
    M = cons.set_index("module_id").copy()
    M["n_A1"] = mm(M["A1_human_coherence_top_state"])
    M["A2_conf"] = M["A2_npc_peak_abs_delta"] * M["A2_npc_bootstrap_support"]
    M["n_A2"] = mm(M["A2_conf"])
    M["n_A3"] = mm(M["A3_dynamic_ratio"])
    M["InternalBlock"] = M[["n_A1", "n_A2", "n_A3"]].mean(axis=1, skipna=True)
    M["n_E2"], M["n_E3"], M["n_E5"] = mm(M["E2_asm_net"]), mm(M["E3_reg_OR"]), mm(M["E5_disease"])
    M["ExternalBlock"] = sum(M[k] * w for k, w in EXT_LAYER_W.items()) / sum(EXT_LAYER_W.values())
    M["E4_gate_pass"] = M["E4_brain"] >= 0.5
    M["ModuleScore"] = W_INTERNAL_DEFAULT * M["InternalBlock"] + (1 - W_INTERNAL_DEFAULT) * M["ExternalBlock"]
    return M


def score_genes(gene):
    G = gene.set_index("gene").copy()
    G["prox_raw"] = (G["string_smpd1_score"].fillna(0)
                     + 0.1 * G["reactome_shared_pathways"].fillna(0)
                     + 0.1 * G["kegg_shared_specific_pathways"].fillna(0))
    G["G_proximity"] = mm(G["prox_raw"])
    G["G_disease"] = mm(G["gene_disease_score"])
    G["reg_raw"] = G["n_shared_smpd1_tfs"] / G["n_regulators"].replace(0, np.nan)
    G["G_regulatory"] = mm(G["reg_raw"])
    G["GeneScore"] = (GENE_W["proximity"] * G["G_proximity"]
                      + GENE_W["disease"] * G["G_disease"]
                      + GENE_W["regulatory"] * G["G_regulatory"])
    return G


def sensitivity(M):
    sens = pd.DataFrame(index=M.index); sens["module_name"] = M["module_name"]
    for name, w in SENS_SCHEMES.items():
        sens[f"score_{name}"] = (w * M["InternalBlock"] + (1 - w) * M["ExternalBlock"]).round(4)
        sens[f"rank_{name}"] = sens[f"score_{name}"].rank(ascending=False).astype(int)
    tier = lambda s: pd.cut(s.rank(ascending=False), bins=[0, 3, 5, 8], labels=["High", "Mid", "Low"])
    for n in SENS_SCHEMES:
        sens[f"tier_{n}"] = tier(sens[f"score_{n}"])
    sens["tier_changes"] = sens[[f"tier_{n}" for n in SENS_SCHEMES]].nunique(axis=1) > 1
    pairs = list(SENS_SCHEMES)
    rho = {f"{a}_vs_{b}": round(spearmanr(sens[f"score_{a}"], sens[f"score_{b}"])[0], 3)
           for i, a in enumerate(pairs) for b in pairs[i + 1:]}
    return sens, rho


def main():
    ensure_dirs()
    cons = pd.read_csv(f"{TABLES_DIR}/consolidated_module_evidence_matrix.csv")
    gene = pd.read_csv(f"{TABLES_DIR}/consolidated_gene_evidence_matrix.csv")
    M = score_modules(cons); G = score_genes(gene)
    sens, rho = sensitivity(M)
    print("Spearman between schemes:", rho)
    print("Tier-changing modules:", [f"M{i}" for i in sens[sens.tier_changes].index])

    # Build module-level ranked table.
    evidence = pd.read_csv(
        os.path.join(TABLES_DIR, "final_module_evidence_table.csv")
    )
    evidence["module_id"] = (
        evidence["module"].str.extract(r"M(\d+)").astype(int)
    )
    evidence["A2_evidence_call"] = (
        evidence["evidence_call"].str.split(":").str[0]
    )

    module_rank = M[
        ["module_name", "InternalBlock", "ExternalBlock",
         "ModuleScore", "E4_gate_pass"]
    ].join(sens[
        ["rank_50/50", "rank_60/40", "rank_70/30",
         "tier_60/40", "tier_changes"]
    ])

    module_rank["priority_rank"] = (
        module_rank["ModuleScore"].rank(ascending=False).astype(int)
    )
    module_rank = module_rank.reset_index().merge(
        evidence[
            ["module_id", "A2_evidence_call",
             "npc_remodels", "npc_bootstrap_support"]
        ],
        on="module_id",
        validate="one_to_one"
    ).rename(columns={
        "npc_remodels": "A2_npc_remodels",
        "npc_bootstrap_support": "A2_npc_bootstrap_support"
    })

    module_rank = module_rank[
        ["module_id", "module_name", "InternalBlock",
         "ExternalBlock", "ModuleScore", "E4_gate_pass",
         "rank_50/50", "rank_60/40", "rank_70/30",
         "tier_60/40", "tier_changes", "priority_rank",
         "A2_evidence_call", "A2_npc_remodels",
         "A2_npc_bootstrap_support"]
    ].sort_values("priority_rank").reset_index(drop=True)

    # Build gene-level ranked table.
    gene_rank = G[
        ["module_id", "G_proximity", "G_disease",
         "G_regulatory", "GeneScore", "stability_status",
         "A2_evidence_call", "in_smpd1_signature",
         "brain_concordant"]
    ].copy()

    gene_rank["gene"] = gene_rank.index
    gene_rank["priority_rank"] = (
        gene_rank["GeneScore"].rank(ascending=False).astype(int)
    )

    gene_rank = gene_rank[
        ["gene", "module_id", "G_proximity", "G_disease",
         "G_regulatory", "GeneScore", "stability_status",
         "A2_evidence_call", "in_smpd1_signature",
         "brain_concordant", "priority_rank"]
    ].sort_values("priority_rank").reset_index(drop=True)

    # Preserve the four-decimal precision of the saved ranked tables.
    for col in ["InternalBlock", "ExternalBlock", "ModuleScore"]:
        module_rank[col] = module_rank[col].round(4)

    for col in ["G_proximity", "G_disease", "G_regulatory", "GeneScore"]:
        gene_rank[col] = gene_rank[col].round(4)

    # Assemble sensitivity output and provenance.
    sensitivity_table = sens.reset_index()
    provenance = pd.read_csv(
        os.path.join(TABLES_DIR, "phase4_layer_provenance_coverage.csv")
    )

    weights = {
        "module": {"internal": 0.60, "external": 0.40},
        "external_layer": {"n_E2": 1.0, "n_E3": 0.5, "n_E5": 1.0},
        "gene": {"proximity": 0.45, "disease": 0.40, "regulatory": 0.15}
    }

    # Write ranked tables.
    module_rank.to_csv(
        os.path.join(TABLES_DIR, "module_prioritization_ranked.csv"),
        index=False
    )
    gene_rank.to_csv(
        os.path.join(TABLES_DIR, "gene_prioritization_ranked.csv"),
        index=False
    )
    sensitivity_table.to_csv(
        os.path.join(TABLES_DIR, "module_weighting_sensitivity.csv"),
        index=False
    )

    # Save reproducibility checkpoint.
    checkpoint = {
        "M": M,
        "G": G,
        "module_rank": module_rank,
        "gene_rank": gene_rank,
        "sensitivity": sens,
        "provenance": provenance,
        "weights": weights
    }

    with open(
        os.path.join(CHECKPOINTS_DIR, "phase4_prioritization.pkl"), "wb"
    ) as f:
        pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("Spearman between schemes:", rho)
    print("Tier-changing modules:",
          [f"M{i}" for i in sens[sens.tier_changes].index])
    print("Module ranking:", module_rank.shape)
    print("Gene ranking:", gene_rank.shape)
    print("Sensitivity table:", sensitivity_table.shape)
    print("Checkpoint saved successfully.")



if __name__ == "__main__":
    main()
