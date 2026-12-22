#!/usr/bin/env python3
"""Phase 4, Layer E3 — Regulatory (transcription-factor) evidence.

QUESTION
    Do the conserved modules share upstream transcriptional regulators with
    SMPD1? A shared regulator is weaker evidence than a shared pathway, so this
    layer is deliberately down-weighted (x0.5) in the approved module framework.

METHOD — TWO DISTINCT SOURCES FOR TWO DISTINCT PURPOSES
    The layer uses two resources that must not be conflated. This separation was
    reverse-engineered from the published tables and confirmed numerically (see
    REPRODUCIBILITY CAVEAT); an earlier reading that took the ChEA3 ranking as
    the overlap set is wrong and cannot reproduce the published counts.

    (a) OVERLAP STATISTICS — Enrichr TF-ChIP-seq gene-set libraries.
        `ENCODE_TF_ChIP-seq_2015` and `ChEA_2016` are downloaded in full and
        inverted into a per-gene map {gene -> set of TFs with a ChIP-seq peak}.
        A gene's regulators are its TFs in that map; a module's regulators are
        the union over its genes; SMPD1's are its own entry. This is a
        membership lookup, NOT an enrichment ranking, which is why per-gene
        counts reach 55-93 rather than a fixed top-N.
        The TF universe (denominator of the Fisher test) is the union of SMPD1's
        regulators and every module regulator.

    (b) DISPLAY TABLE — ChEA3 `Integrated--meanRank`, top 15 per module.
        Queried once per module purely to populate
        `regulatory_module_top_tfs.csv`. It contributes NOTHING to the scores.

    Per module, overlap with SMPD1's regulator set is tested with a one-sided
    Fisher exact test against the TF universe; Jaccard and shared fraction are
    also reported. p-values are FDR-corrected (Benjamini-Hochberg) across the
    eight modules.

PUBLISHED RESULT
    All eight modules share regulators with SMPD1 and all eight reach FDR
    significance — but the overlap is broad and evenly spread (shared fraction
    0.285-0.476, odds ratios 2.15-4.29), i.e. it reflects promiscuous
    TF-ChIP-seq coverage rather than module-specific co-regulation with SMPD1.
    That non-specificity is precisely why the layer enters the module score at
    HALF weight.

    M8 (A2M) is a single-gene module. It still has ChIP-seq regulators (42) and
    so does receive a score, but ChEA3 requires >= 2 genes for a ranking, so M8
    is absent from the top-TF display table. That absence is expected.

EXTERNAL RESOURCES AND VERSIONS
    Enrichr gene-set libraries   https://maayanlab.cloud/Enrichr
        ENCODE_TF_ChIP-seq_2015
        ChEA_2016
        Individually these give 60 and 48 of SMPD1's published 107 regulators;
        their union gives 102. Neither alone reproduces the published counts.
    ChEA3 2022 release           https://maayanlab.cloud/chea3/api
        library: Integrated--meanRank  (display table only)
    Published access date: 2026-07-19

REPRODUCIBILITY CAVEAT — SMALL, QUANTIFIED DRIFT
    This layer does NOT reproduce the published numbers exactly, and cannot.
    Enrichr revises its libraries in place without versioned snapshots. At
    re-run the two libraries yield 102 of the 107 published SMPD1 regulators
    (95.3%); the five absent (ESR1, NR3C1, RUNX2, TBX2, TFAP2A) are not supplied
    by any other Enrichr TF library tested, so they were removed from these
    libraries after the published access date. The published set is a strict
    superset of the regenerated one — no spurious TFs appear.

    Consequence, measured at re-run (2026-08-07) against the published tables:
        MODULE TABLE (n=8)
            n_module_regulators   Spearman rho = 1.000   max |delta| = 20
            n_shared_with_smpd1   Spearman rho = 1.000   max |delta| =  6
            jaccard_smpd1         Spearman rho = 0.994   max |delta| =  0.014
            odds_ratio            Spearman rho = 0.976   max |delta| =  0.300
            frac_shared           Spearman rho = 0.898   max |delta| =  0.024
        GENE TABLE (n=41)
            n_regulators          Spearman rho = 0.989   max |delta| = 17
            n_shared_smpd1_tfs    Spearman rho = 0.983   max |delta| = 10
        SMPD1 anchor set   102 TFs regenerated vs 107 published
        tf_universe_N      385 regenerated vs 406 published
        FDR-significant modules: 8/8 both
    Counts shift down by ~5% roughly uniformly; every ranking is preserved, as
    is the qualitative conclusion. --validate reports the per-cell differences.

    The ChEA3 display table reproduced EXACTLY — all 105 rows, identical TFs and
    mean ranks. Its only differing cell is `is_smpd1_regulator` for NR3C1 at
    M4 rank 6, which is a direct consequence of NR3C1 having been removed from
    the ChIP-seq libraries: the flag is resolved against the anchor set, so the
    same five missing TFs explain it. ChEA3's integrated ranking is a mean over
    member libraries and its tail can reorder between releases, but it carries
    no score weight in any case.

OUTPUTS
    tables/regulatory_module_scores.csv
    tables/regulatory_gene_scores.csv
    tables/regulatory_module_top_tfs.csv
    checkpoints/phase4_checkpoint3_regulatory.pkl
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _phase4_config as cfg
import _phase4_acquisition as acq

LAYER = "E3_regulatory"

CHEA3_LIBRARY = "Integrated--meanRank"
TOP_N_TFS = 15          # rows retained per module in the DISPLAY table only
MIN_SET_SIZE = 2        # ChEA3 needs >= 2 genes for a stable ranking

# Enrichr TF-ChIP-seq libraries supplying the per-gene regulator membership that
# the overlap statistics are computed from. Both are needed: individually they
# give 60 and 48 of SMPD1's published 107 regulators; their union gives 102.
TF_LIBRARIES = ["ENCODE_TF_ChIP-seq_2015", "ChEA_2016"]

FDR_METHOD = "fdr_bh"


def fetch_tf_membership(session, logger, timeout, max_attempts) -> dict[str, set[str]]:
    """Per-gene TF membership {gene -> {TF, ...}} from the Enrichr TF libraries.

    Each library is a flat GMT-style text file: one gene set per line, as
    `set_name <tab> description <tab> gene <tab> gene ...`. Set names encode the
    TF plus experimental metadata (`TF_CELLTYPE_...` or `TF ... ChIP-Seq ...`),
    so the TF symbol is the leading token. Genes may carry a trailing
    `,weight` which is stripped.
    """
    membership: dict[str, set[str]] = {}
    for library in TF_LIBRARIES:
        resp = acq.request_with_retry(
            session, "GET", f"{acq.ENDPOINTS['enrichr']}/geneSetLibrary",
            logger=logger, timeout=timeout, max_attempts=max_attempts,
            params={"mode": "text", "libraryName": library},
        )
        n_sets = 0
        for line in resp.text.strip().split("\n"):
            fields = line.split("\t")
            if len(fields) < 3:
                continue
            n_sets += 1
            tf = fields[0].split("_")[0].split(" ")[0].strip().upper()
            for token in fields[2:]:
                gene = token.split(",")[0].strip().upper()
                if gene:
                    membership.setdefault(gene, set()).add(tf)
        logger.info("Enrichr %s: %d gene sets", library, n_sets)
    logger.info("TF membership built for %d genes", len(membership))
    return membership


def query_chea3(session, logger, timeout, max_attempts, name, genes):
    """Top-`TOP_N_TFS` ranked regulators for a gene set — DISPLAY TABLE ONLY.

    Returns a list of ``(tf, mean_rank)`` pairs ordered by ChEA3's integrated
    mean rank (lower = stronger). These values never enter the scores; they
    populate ``regulatory_module_top_tfs.csv`` so a reader can see which
    regulators drive each module. Returns [] for sets ChEA3 cannot rank.
    """
    if len(genes) < MIN_SET_SIZE:
        logger.warning("%s: %d gene(s) < minimum %d; no ChEA3 ranking "
                       "(expected for single-gene modules)",
                       name, len(genes), MIN_SET_SIZE)
        return []
    resp = acq.request_with_retry(
        session, "POST", f"{acq.ENDPOINTS['chea3']}/enrich/",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
        json={"query_name": name, "gene_set": list(genes)},
    )
    entries = resp.json().get(CHEA3_LIBRARY, [])
    ranked, seen = [], set()
    for entry in sorted(entries, key=lambda x: float(x.get("Score", 1e9))):
        tf = entry.get("TF", "").strip().upper()
        if not tf or tf in seen:
            continue
        seen.add(tf)
        ranked.append((tf, float(entry.get("Score", float("nan")))))
        if len(ranked) >= TOP_N_TFS:
            break
    logger.info("%s: ChEA3 top-%d retrieved", name, len(ranked))
    return ranked


def regulator_sets(membership):
    """SMPD1's regulators, each module's regulator union, and the TF universe."""
    smpd1 = set(membership.get("SMPD1", set()))
    if not smpd1:
        raise acq.ApiError("SMPD1 absent from every TF-ChIP-seq library; "
                           "the overlap test has no anchor set")
    per_gene = {g: set(membership.get(g.upper(), set())) for g in cfg.ALL_GENES}
    per_module = {m: set().union(*[per_gene[g] for g in cfg.MODULE_GENES[m]])
                  for m in cfg.MODULE_IDS}
    universe = set(smpd1).union(*per_module.values())
    return smpd1, per_gene, per_module, universe


def score_modules(smpd1, per_module, universe_n) -> pd.DataFrame:
    """One-sided Fisher overlap of each module's regulator set with SMPD1's.

    Contingency table is [[shared, module-only], [SMPD1-only, neither]] over the
    TF universe, so the test asks whether a module's regulators are enriched for
    SMPD1's regulators relative to all TFs seen anywhere in this study.
    """
    rows = []
    for module_id in cfg.MODULE_IDS:
        tfs = per_module[module_id]
        shared = len(tfs & smpd1)
        table = [[shared, len(tfs) - shared],
                 [len(smpd1) - shared,
                  max(universe_n - len(tfs) - (len(smpd1) - shared), 0)]]
        if tfs:
            odds, p = fisher_exact(table, alternative="greater")
            jaccard = shared / len(tfs | smpd1)
            frac = shared / len(tfs)
        else:
            odds, p, jaccard, frac = 0.0, 1.0, 0.0, 0.0
        rows.append({
            "module_id": module_id,
            "n_module_regulators": len(tfs),
            "n_shared_with_smpd1": shared,
            "frac_shared": round(frac, 3),
            "jaccard_smpd1": round(jaccard, 3),
            "odds_ratio": round(float(odds) if np.isfinite(odds) else 0.0, 2),
            "p_raw": float(p),
        })
    out = pd.DataFrame(rows)
    out["p_fdr"] = multipletests(out["p_raw"].values, method=FDR_METHOD)[1]
    return out


def score_genes(per_gene, smpd1) -> pd.DataFrame:
    """Per-gene regulator count and how many of those are also SMPD1's."""
    rows = [{"gene": g,
             "module_id": cfg.GENE_TO_MODULE[g],
             "n_regulators": len(per_gene[g]),
             "n_shared_smpd1_tfs": len(per_gene[g] & smpd1)}
            for g in cfg.ALL_GENES]
    return (pd.DataFrame(rows)
            .sort_values(["module_id", "gene"])
            .reset_index(drop=True))


def build_top_tf_table(chea3_ranked, smpd1) -> pd.DataFrame:
    """Display table: ChEA3 top-15 per module, flagged against SMPD1's ChIP set.

    `is_smpd1_regulator` is resolved against the Enrichr TF-ChIP-seq anchor set,
    NOT against a ChEA3 ranking for SMPD1 — the two resources are kept strictly
    separate (see module docstring).
    """
    rows = [{"module_id": module_id, "rank": i + 1, "tf": tf,
             "chea3_meanrank": mean_rank,
             "is_smpd1_regulator": tf in smpd1}
            for module_id, ranked in sorted(chea3_ranked.items())
            for i, (tf, mean_rank) in enumerate(ranked)]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = acq.base_arg_parser(
        LAYER, "Acquire Layer E3 regulatory (TF-overlap) evidence."
    ).parse_args(argv)
    logger = acq.get_logger(LAYER)
    logger.info("LAYER E3 — regulatory evidence")
    logger.info("overlap statistics from Enrichr %s", " + ".join(TF_LIBRARIES))
    logger.info("display table from ChEA3 %s (top %d, no score weight)",
                CHEA3_LIBRARY, TOP_N_TFS)

    session = acq.make_session()

    # (a) scoring source: per-gene TF-ChIP-seq membership
    membership = fetch_tf_membership(session, logger, args.timeout,
                                     args.max_attempts)
    smpd1, per_gene, per_module, universe = regulator_sets(membership)
    universe_n = len(universe)
    logger.info("SMPD1 regulators: %d | TF universe N = %d "
                "(published: 107 and 406 — see header caveat)",
                len(smpd1), universe_n)

    module_scores = score_modules(smpd1, per_module, universe_n)
    gene_scores = score_genes(per_gene, smpd1)

    # (b) display source: ChEA3 ranking per module
    chea3_ranked = {}
    for module_id in cfg.MODULE_IDS:
        ranked = query_chea3(session, logger, args.timeout, args.max_attempts,
                             f"M{module_id}", cfg.MODULE_GENES[module_id])
        if ranked:
            chea3_ranked[module_id] = ranked
    top_tfs = build_top_tf_table(chea3_ranked, smpd1)

    n_sig = int((module_scores.p_fdr < cfg.FDR_ALPHA).sum())
    logger.info("modules with p_fdr < %.2f: %d / %d",
                cfg.FDR_ALPHA, n_sig, len(cfg.MODULE_IDS))
    logger.info("frac_shared range: %.3f - %.3f (broad, non-specific overlap "
                "-> half weight downstream)",
                module_scores.frac_shared.min(), module_scores.frac_shared.max())

    for df, name in [
        (module_scores, "regulatory_module_scores.csv"),
        (gene_scores, "regulatory_gene_scores.csv"),
        (top_tfs, "regulatory_module_top_tfs.csv"),
    ]:
        acq.write_table(df, name, args.out_dir, logger, args.dry_run)

    if not args.dry_run:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        path = os.path.join(args.checkpoint_dir,
                            "phase4_checkpoint3_regulatory.pkl")
        with open(path, "wb") as fh:
            pickle.dump({"reg": module_scores,
                         "gene_scores": gene_scores,
                         "top_tfs": top_tfs,
                         "smpd1_tfs": sorted(smpd1),
                         "mod_tfs": {m: sorted(v) for m, v in per_module.items()},
                         "gene_reg": {g: sorted(v) for g, v in per_gene.items()},
                         "chea3_ranked": chea3_ranked,
                         "tf_universe_N": universe_n,
                         "tf_libraries": TF_LIBRARIES}, fh)
        logger.info("checkpoint -> %s", path)

    acq.write_provenance([acq.provenance_row(
        "E3", f"Enrichr {'+'.join(TF_LIBRARIES)}; ChEA3 {CHEA3_LIBRARY} (display)",
        f"{acq.SOURCE_VERSIONS['chipx']}; {acq.SOURCE_VERSIONS['chea3']}",
        len(cfg.ALL_GENES), n_sig,
        f"TF universe N={universe_n}; SMPD1 anchor {len(smpd1)} TFs; "
        f"{n_sig}/{len(cfg.MODULE_IDS)} FDR-significant; "
        f"enters module score at x0.5",
    )], LAYER, args.out_dir, logger, args.dry_run)

    if args.validate:
        results = [
            acq.compare_to_reference(module_scores, "regulatory_module_scores.csv",
                                     args.reference_dir, logger, key="module_id"),
            acq.compare_to_reference(gene_scores, "regulatory_gene_scores.csv",
                                     args.reference_dir, logger, key="gene"),
            acq.compare_to_reference(top_tfs, "regulatory_module_top_tfs.csv",
                                     args.reference_dir, logger,
                                     key=["module_id", "rank"]),
        ]
        acq.summarize_validation(results, logger)
        if not args.dry_run:
            acq.write_validation_report(results, LAYER, args.out_dir, logger)
        logger.info("NOTE: exact reproduction is NOT expected here — Enrichr "
                    "revises libraries in place. Expect counts ~5%% below the "
                    "published values with all rankings preserved. See header.")

    logger.info("LAYER E3 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
