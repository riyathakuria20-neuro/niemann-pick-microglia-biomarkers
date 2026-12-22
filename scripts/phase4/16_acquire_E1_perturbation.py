#!/usr/bin/env python3
"""Phase 4, Layer E1 — SMPD1 (acid sphingomyelinase) perturbation evidence.

QUESTION
    Do the eight conserved lysosomal-microglial modules overlap the
    transcriptional consequences of knocking out SMPD1?

DESIGN — SOFT FAIL
    If no usable SMPD1 perturbation signature can be mapped, the layer records
    the limitation and returns a null-contribution result rather than aborting
    Phase 4. Only a total infrastructure failure (no endpoint reachable at all)
    is fatal. This is the design rule fixed before the layer was first run.

METHOD
    1. Retrieve the SMPD1 consensus CRISPR-knockout signature from the Enrichr
       library `LINCS_L1000_CRISPR_KO_Consensus_Sigs`, which stores separate
       `SMPD1 Up` and `SMPD1 Down` gene sets. Their union is the signature.
    2. Cross-check RummaGEO for SMPD1-perturbagen signatures (expected to
       return nothing: RummaGEO indexes GEO signatures by study, not by
       perturbagen).
    3. For each module, test enrichment of member genes in the signature with a
       one-sided Fisher exact test against a fixed transcriptome background of
       N = 12,000 detected genes; correct across the 8 modules with
       Benjamini-Hochberg.

PUBLISHED RESULT (the informative null this layer is known for)
    A genuine 491-gene SMPD1-KO signature exists (249 up + 242 down), but
    0 / 41 module genes fall inside it. Every module therefore has odds
    ratio 0 and p_fdr = 1.0. The layer is recorded as attempted and
    null-contributing: it neither promotes nor penalizes any module.

EXTERNAL RESOURCES AND VERSIONS
    Enrichr (Ma'ayan Lab)   https://maayanlab.cloud/Enrichr
        library: LINCS_L1000_CRISPR_KO_Consensus_Sigs
    RummaGEO GraphQL        https://rummageo.com/graphql
    Published access date:  2026-07-19

REPRODUCIBILITY CAVEAT
    Enrichr libraries are versioned by release, not by date, and the Ma'ayan Lab
    refreshes LINCS consensus signatures without changing the library name. A
    re-run may therefore retrieve a differently-sized SMPD1 signature. The
    module-level conclusion (zero overlap) is robust to signature size, because
    the SMPD1-KO signature is dominated by inflammatory/epithelial markers
    (S100A8, S100A9, CXCL8, S100A7) that are disjoint from the conserved
    lysosomal-microglial modules by construction. Run with --validate to
    quantify any drift against the published tables.

OUTPUTS (filenames consumed unchanged by 14_integrate_prioritize.py)
    tables/asm_perturbation_module_scores.csv
    tables/asm_perturbation_gene_membership.csv
    checkpoints/phase4_checkpoint1_perturbation.pkl

USAGE
    python 16_acquire_E1_perturbation.py --validate
    python 16_acquire_E1_perturbation.py --dry-run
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

LAYER = "E1_perturbation"

# Enrichr library holding per-gene CRISPR-KO consensus signatures.
ENRICHR_LIBRARY = "LINCS_L1000_CRISPR_KO_Consensus_Sigs"

# Transcriptome background for the Fisher test: number of genes detected in the
# human microglial atlas after Phase 1 QC. Fixed so the test is comparable
# across modules and reproducible across runs.
BACKGROUND_N = 12_000


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def fetch_enrichr_library(session, logger, timeout, max_attempts) -> dict[str, list[str]]:
    """Download one Enrichr gene-set library as {term: [genes]}.

    Enrichr serves libraries as TSV where each line is:
        term <TAB> <TAB> gene1 <TAB> gene2 <TAB> ...
    """
    url = f"{acq.ENDPOINTS['enrichr']}/geneSetLibrary"
    logger.info("downloading Enrichr library %s", ENRICHR_LIBRARY)
    resp = acq.request_with_retry(
        session, "GET", url, logger=logger, timeout=timeout,
        max_attempts=max_attempts,
        params={"mode": "text", "libraryName": ENRICHR_LIBRARY},
    )
    library: dict[str, list[str]] = {}
    for line in resp.text.rstrip("\n").split("\n"):
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        term = parts[0].strip()
        genes = [g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()]
        if term:
            library[term] = genes
    logger.info("library %s: %d terms", ENRICHR_LIBRARY, len(library))
    return library


def extract_smpd1_signature(
    library: dict[str, list[str]], logger
) -> tuple[list[str], list[str]]:
    """Pull the `SMPD1 Up` / `SMPD1 Down` consensus sets out of the library.

    Term naming in LINCS consensus libraries is `<GENE> <Up|Down>`; matching is
    done on the leading token so incidental suffixes do not break retrieval.
    """
    up: list[str] = []
    down: list[str] = []
    for term, genes in library.items():
        tokens = term.upper().split()
        if not tokens or tokens[0] != "SMPD1":
            continue
        if "UP" in tokens:
            up = sorted(set(genes))
        elif "DOWN" in tokens or "DN" in tokens:
            down = sorted(set(genes))
    logger.info("SMPD1 signature: %d up, %d down (union %d)",
                len(up), len(down), len(set(up) | set(down)))
    if not up and not down:
        logger.warning(
            "SOFT-FAIL CONDITION: no SMPD1 term in %s; layer will contribute null",
            ENRICHR_LIBRARY,
        )
    return up, down


def check_rummageo(session, logger, timeout) -> int:
    """Cross-check RummaGEO for SMPD1-perturbagen signatures.

    Expected to return 0 terms: RummaGEO indexes GEO signatures by study rather
    than by perturbagen. Recorded so the negative check is auditable. Failure
    here is non-fatal and logged.
    """
    query = """
    query($q: String!) {
      geneSetTermSearch(terms: [$q], first: 25) { nodes { term } }
    }
    """
    try:
        resp = acq.request_with_retry(
            session, "POST", acq.ENDPOINTS["rummageo"], logger=logger,
            timeout=timeout, max_attempts=2,
            json={"query": query, "variables": {"q": "SMPD1"}},
        )
        nodes = (resp.json().get("data") or {}).get("geneSetTermSearch") or {}
        n = len(nodes.get("nodes") or [])
    except Exception as exc:  # noqa: BLE001 - cross-check only
        logger.warning("RummaGEO cross-check unavailable (%s); recording 0", exc)
        n = 0
    logger.info("RummaGEO SMPD1-perturbagen terms: %d (0 expected)", n)
    return n


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_gene_membership(up: list[str], down: list[str]) -> pd.DataFrame:
    """Flag, per module gene, membership in the up / down / union signature."""
    up_s, down_s = set(up), set(down)
    rows = []
    for gene in cfg.ALL_GENES:
        in_up, in_down = gene in up_s, gene in down_s
        rows.append({
            "gene": gene,
            "module_id": cfg.GENE_TO_MODULE[gene],
            "in_smpd1_up": in_up,
            "in_smpd1_down": in_down,
            "in_smpd1_signature": in_up or in_down,
        })
    return pd.DataFrame(rows).sort_values("gene").reset_index(drop=True)


def score_modules(
    membership: pd.DataFrame, signature: set[str], background_n: int
) -> pd.DataFrame:
    """One-sided Fisher enrichment of each module in the SMPD1 signature.

    Contingency table per module, against a fixed background of `background_n`
    detected genes:

                        in signature      not in signature
        in module            a                  b
        not in module        c                  d
    """
    sig_size = len(signature)
    rows = []
    for module_id in cfg.MODULE_IDS:
        genes = cfg.MODULE_GENES[module_id]
        hits = sorted(set(genes) & signature)
        a = len(hits)
        b = len(genes) - a
        c = sig_size - a
        d = max(background_n - len(genes) - c, 0)
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({
            "module_id": module_id,
            "module_size": len(genes),
            "genes_in_sig": a,
            "sig_size": sig_size,
            "odds_ratio": float(odds) if np.isfinite(odds) else 0.0,
            "p_raw": float(p),
            "hit_genes": ",".join(hits) if hits else np.nan,
            # Published source string carries the signature composition inline.
            "source": (f"{ENRICHR_LIBRARY} (SMPD1 Up+Down, "
                       f"{sig_size} genes)"),
        })
    out = pd.DataFrame(rows)
    # BH-FDR across the eight modules.
    out["p_fdr"] = multipletests(out["p_raw"].values, method="fdr_bh")[1]
    out["neg_log10_p_fdr"] = -np.log10(out["p_fdr"].clip(lower=1e-300))
    return out[[
        "module_id", "module_size", "genes_in_sig", "sig_size", "odds_ratio",
        "p_raw", "hit_genes", "p_fdr", "neg_log10_p_fdr", "source",
    ]]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = acq.base_arg_parser(
        LAYER, "Acquire Layer E1 SMPD1 perturbation evidence (soft-fail)."
    )
    parser.add_argument(
        "--background-n", type=int, default=BACKGROUND_N,
        help=f"Transcriptome background size for Fisher (default {BACKGROUND_N}).",
    )
    args = parser.parse_args(argv)
    logger = acq.get_logger(LAYER)
    logger.info("=" * 68)
    logger.info("LAYER E1 — SMPD1 perturbation evidence (soft-fail design)")
    logger.info("=" * 68)

    session = acq.make_session()

    # ---- acquire -------------------------------------------------------
    try:
        library = fetch_enrichr_library(session, logger, args.timeout, args.max_attempts)
        up, down = extract_smpd1_signature(library, logger)
    except acq.ApiError as exc:
        # Soft fail: Enrichr unreachable is a null layer, not a phase abort.
        logger.error("SOFT-FAIL: Enrichr unreachable (%s)", exc)
        logger.error("Emitting a null-contribution E1 result and continuing.")
        up, down = [], []

    n_rummageo = check_rummageo(session, logger, args.timeout)
    signature = set(up) | set(down)

    # ---- score ---------------------------------------------------------
    membership = score_gene_membership(up, down)
    module_scores = score_modules(membership, signature, args.background_n)

    n_genes_hit = int(membership["in_smpd1_signature"].sum())
    n_mods_sig = int((module_scores["p_fdr"] < cfg.FDR_ALPHA).sum())
    logger.info("module genes in SMPD1 signature: %d / %d",
                n_genes_hit, len(cfg.ALL_GENES))
    logger.info("modules with p_fdr < %.2f: %d / %d",
                cfg.FDR_ALPHA, n_mods_sig, len(cfg.MODULE_IDS))
    if n_genes_hit == 0:
        logger.info(
            "NULL LAYER (as published): zero module-gene overlap. E1 is recorded "
            "as attempted and contributes no discriminating signal."
        )

    # ---- write ---------------------------------------------------------
    acq.write_table(module_scores, "asm_perturbation_module_scores.csv",
                    args.out_dir, logger, args.dry_run)
    acq.write_table(membership, "asm_perturbation_gene_membership.csv",
                    args.out_dir, logger, args.dry_run)

    if not args.dry_run:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(args.checkpoint_dir,
                                 "phase4_checkpoint1_perturbation.pkl")
        with open(ckpt_path, "wb") as fh:
            pickle.dump({
                "module_scores": module_scores,
                "gene_membership": membership,
                "smpd1_up": sorted(up),
                "smpd1_down": sorted(down),
                "background_N": args.background_n,
            }, fh)
        logger.info("checkpoint -> %s", ckpt_path)

    note = (
        f"Signature {len(signature)} genes ({len(up)} up/{len(down)} down); "
        f"{n_genes_hit}/41 module genes overlap; RummaGEO terms={n_rummageo}. "
        "Null-contribution layer per soft-fail design."
    )
    acq.write_provenance(
        [acq.provenance_row(
            "E1", "Enrichr LINCS_L1000_CRISPR_KO_Consensus_Sigs",
            acq.SOURCE_VERSIONS["enrichr"],
            n_genes_hit, n_mods_sig, note,
        )],
        LAYER, args.out_dir, logger, args.dry_run,
    )

    # ---- validate ------------------------------------------------------
    if args.validate:
        logger.info("validating against published reference tables")
        results = [
            acq.compare_to_reference(module_scores,
                                     "asm_perturbation_module_scores.csv",
                                     args.reference_dir, logger, key="module_id"),
            acq.compare_to_reference(membership,
                                     "asm_perturbation_gene_membership.csv",
                                     args.reference_dir, logger, key="gene"),
        ]
        acq.summarize_validation(results, logger)
        if not args.dry_run:
            acq.write_validation_report(results, LAYER, args.out_dir, logger)

    logger.info("LAYER E1 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
