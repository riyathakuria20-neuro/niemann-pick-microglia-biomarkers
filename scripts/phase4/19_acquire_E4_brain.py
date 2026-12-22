#!/usr/bin/env python3
"""Phase 4, Layer E4 — Human brain expression concordance (eligibility gate).

QUESTION
    Are the module genes actually expressed in human brain? A module built from
    mouse-derived conserved signatures is only interpretable for human LSD
    biology if its genes are detectable in human brain tissue.

ROLE — GATE, NOT WEIGHT
    E4 does not contribute a weighted term to the module score. It is an
    eligibility gate: a module whose genes are not detected in human brain would
    be excluded from prioritization regardless of its other evidence. In the
    published run every module passed, so the gate is reported and does not
    reorder anything.

METHOD
    1. For each gene (and SMPD1), fetch the Human Protein Atlas per-gene record
       and read two categorical fields:
           - single-cell brain distribution   (`sn_brain_distribution`)
           - regional brain distribution      (`brain_regional_distribution`)
    2. Map the HPA ordinal category to a numeric detection level:
           Detected in all    -> 1.00
           Detected in many   -> 0.75
           Detected in some   -> 0.50
           Detected in single  -> 0.25
           Not detected / absent -> 0.00
    3. A gene is `brain_concordant` when its single-cell detection level is
       >= 0.75 (i.e. "Detected in many" or better).
    4. Per module:
           mean_brain_sn_detection  = mean(single-cell detection level)
           frac_brain_concordant    = fraction of genes concordant
           brain_concordance_score  = mean_brain_sn_detection

PUBLISHED RESULT
    frac_brain_concordant = 1.0 for every module: all 41 module genes are
    detected in many or all human brain cell types. The gate passes universally.

EXTERNAL RESOURCES AND VERSIONS
    Human Protein Atlas v23.0   https://www.proteinatlas.org
        per-gene JSON records (`/{ensembl_id}.json`)
    Published access date: 2026-07-19

REPRODUCIBILITY CAVEAT (IMPORTANT — DOCUMENTED PIVOT)
    The published run did NOT use HPA's bulk consensus-expression download. That
    endpoint was rate-limited at acquisition time and returned incomplete
    coverage, so the layer was switched to per-gene JSON records, which returned
    complete coverage for all 41 genes plus SMPD1. This script implements the
    per-gene approach that produced the published tables.

    HPA increments its major version roughly annually and recomputes single-cell
    distribution categories when new datasets are added. A gene sitting on a
    category boundary (for example "Detected in many" vs "Detected in all") can
    move by one ordinal step between releases, changing
    mean_brain_sn_detection by 0.25/n_genes. Because the published result
    saturates the gate (every gene well above the 0.75 threshold), the gate
    outcome is robust to one-step category drift. Run with --validate to
    quantify.

OUTPUTS
    tables/brain_expression_module_scores.csv
    tables/brain_expression_gene.csv
    checkpoints/phase4_checkpoint4_brain.pkl
"""
from __future__ import annotations

import os
import pickle
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _phase4_config as cfg
import _phase4_acquisition as acq

LAYER = "E4_brain"

# HPA ordinal category -> numeric detection level.
DETECTION_LEVELS = {
    "detected in all": 1.00,
    "detected in many": 0.75,
    "detected in some": 0.50,
    "detected in single": 0.25,
    "detected in single cell type": 0.25,
    "not detected": 0.00,
}

# A gene counts as brain-concordant at "Detected in many" or better.
CONCORDANCE_THRESHOLD = 0.75

# HPA per-gene JSON field names. Verified against a live record: HPA prefixes
# these keys with the assay ("RNA ..."), and the single-cell brain axis is the
# single-NUCLEI brain dataset, not the pan-tissue single-cell dataset.
FIELD_SN_DIST = "RNA single nuclei brain distribution"
FIELD_SN_SPEC = "RNA single nuclei brain specificity"
FIELD_REG_DIST = "RNA brain regional distribution"
FIELD_REG_SPEC = "RNA brain regional specificity"
FIELD_TISSUE_DIST = "RNA tissue distribution"
FIELD_TISSUE_SPEC = "RNA tissue specificity"


def detection_level(category: str | None) -> float:
    """Map an HPA distribution category to a numeric level in [0, 1]."""
    if not category:
        return 0.0
    return DETECTION_LEVELS.get(str(category).strip().lower(), 0.0)


def resolve_ensembl(session, logger, timeout, max_attempts) -> dict[str, str]:
    """Symbol -> Ensembl gene id for the module genes plus SMPD1."""
    symbols = [*cfg.ALL_GENES, "SMPD1"]
    resp = acq.request_with_retry(
        session, "POST", f"{acq.ENDPOINTS['ensembl']}/lookup/symbol/homo_sapiens",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
        headers={"Content-Type": "application/json"},
        json={"symbols": symbols},
    )
    out = {sym: rec["id"] for sym, rec in resp.json().items() if rec.get("id")}
    logger.info("resolved %d/%d Ensembl ids", len(out), len(symbols))
    return out


def fetch_hpa_record(session, logger, timeout, max_attempts, ensembl_id):
    """One HPA per-gene JSON record. Returns {} when the gene is absent."""
    try:
        resp = acq.request_with_retry(
            session, "GET",
            f"{acq.ENDPOINTS['proteinatlas']}/{ensembl_id}.json",
            logger=logger, timeout=timeout, max_attempts=max_attempts,
        )
        return resp.json()
    except acq.ApiError:
        logger.warning("HPA: no record for %s", ensembl_id)
        return {}


def _field(rec: dict, *names: str) -> str | None:
    """First present, non-empty value among candidate HPA field names."""
    for n in names:
        v = rec.get(n)
        if isinstance(v, list):
            v = ", ".join(str(x) for x in v) if v else None
        if v not in (None, "", []):
            return str(v)
    return None


def build_gene_table(records: dict[str, dict], logger) -> pd.DataFrame:
    """Per-gene brain detection table, including SMPD1 as the reference row."""
    rows = []
    for gene, rec in records.items():
        sn_cat = _field(rec, FIELD_SN_DIST)
        rg_cat = _field(rec, FIELD_REG_DIST)
        sn_lvl = detection_level(sn_cat)
        # Column order and names match the published table exactly.
        rows.append({
            "gene": gene,
            "ensembl": rec.get("Ensembl"),
            "brain_regional_specificity": _field(rec, FIELD_REG_SPEC),
            "brain_regional_distribution": rg_cat,
            "sn_brain_specificity": _field(rec, FIELD_SN_SPEC),
            "sn_brain_distribution": sn_cat,
            "tissue_specificity": _field(rec, FIELD_TISSUE_SPEC),
            "tissue_distribution": _field(rec, FIELD_TISSUE_DIST),
            "brain_sn_detection": sn_lvl,
            "brain_reg_detection": detection_level(rg_cat),
            "brain_concordant": bool(sn_lvl >= CONCORDANCE_THRESHOLD),
            "module_id": cfg.GENE_TO_MODULE.get(gene),   # NaN for SMPD1
        })
    df = pd.DataFrame(rows).sort_values("gene").reset_index(drop=True)
    n_conc = int(df[df.gene != "SMPD1"].brain_concordant.sum())
    logger.info("brain-concordant: %d / %d module genes (threshold %.2f)",
                n_conc, len(cfg.ALL_GENES), CONCORDANCE_THRESHOLD)
    return df


def score_modules(gene_table: pd.DataFrame) -> pd.DataFrame:
    mod = gene_table[gene_table.gene != "SMPD1"]
    rows = []
    for module_id in cfg.MODULE_IDS:
        sub = mod[mod.module_id == module_id]
        mean_sn = round(sub.brain_sn_detection.mean(), 3)
        rows.append({
            "module_id": module_id,
            "module_size": len(sub),
            # "expressed" = detected at all (level > 0); "concordant" = >= 0.75.
            "n_brain_expressed": int((sub.brain_sn_detection > 0).sum()),
            "n_brain_concordant": int(sub.brain_concordant.sum()),
            "frac_brain_concordant": round(sub.brain_concordant.mean(), 3),
            "mean_brain_sn_detection": mean_sn,
            "mean_brain_regional_detection": round(sub.brain_reg_detection.mean(), 3),
            # Gate value: equals mean single-nuclei detection by definition.
            "brain_concordance_score": mean_sn,
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = acq.base_arg_parser(
        LAYER, "Acquire Layer E4 human brain expression concordance (gate)."
    ).parse_args(argv)
    logger = acq.get_logger(LAYER)
    logger.info("LAYER E4 — brain expression concordance (HPA per-gene records)")
    logger.info("NOTE: per-gene JSON is used deliberately; the bulk consensus "
                "download was rate-limited and incomplete at acquisition time.")

    session = acq.make_session()
    ens = resolve_ensembl(session, logger, args.timeout, args.max_attempts)

    records = {}
    for sym, eid in ens.items():
        rec = fetch_hpa_record(session, logger, args.timeout, args.max_attempts, eid)
        rec.setdefault("Ensembl", eid)
        records[sym] = rec

    gene_table = build_gene_table(records, logger)
    module_scores = score_modules(gene_table)

    # A module passes the gate when every one of its genes is brain-concordant.
    # Derived here rather than stored, so the written table matches the
    # published column set exactly.
    passes = module_scores.frac_brain_concordant >= 1.0
    n_pass = int(passes.sum())
    logger.info("GATE: %d / %d modules pass the human-brain expression gate",
                n_pass, len(cfg.MODULE_IDS))
    if n_pass < len(cfg.MODULE_IDS):
        logger.warning("modules failing the gate: %s",
                       list(module_scores.loc[~passes, "module_id"]))

    acq.write_table(module_scores, "brain_expression_module_scores.csv",
                    args.out_dir, logger, args.dry_run)
    acq.write_table(gene_table, "brain_expression_gene.csv",
                    args.out_dir, logger, args.dry_run)

    if not args.dry_run:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        p = os.path.join(args.checkpoint_dir, "phase4_checkpoint4_brain.pkl")
        smpd1_row = gene_table[gene_table.gene == "SMPD1"]
        with open(p, "wb") as fh:
            pickle.dump({
                "hpa": gene_table,
                "module_scores": module_scores,
                "smpd1_brain": smpd1_row.to_dict("records")[0] if len(smpd1_row) else {},
                "ensembl_map": ens,
            }, fh)
        logger.info("checkpoint -> %s", p)

    acq.write_provenance([acq.provenance_row(
        "E4", "Human Protein Atlas per-gene records",
        acq.SOURCE_VERSIONS["hpa"],
        int(gene_table[gene_table.gene != "SMPD1"].brain_concordant.sum()),
        n_pass,
        f"eligibility gate, not weighted; {n_pass}/{len(cfg.MODULE_IDS)} modules "
        "pass; per-gene JSON used (bulk endpoint rate-limited)",
    )], LAYER, args.out_dir, logger, args.dry_run)

    if args.validate:
        results = [
            acq.compare_to_reference(module_scores,
                                     "brain_expression_module_scores.csv",
                                     args.reference_dir, logger, key="module_id"),
            acq.compare_to_reference(gene_table, "brain_expression_gene.csv",
                                     args.reference_dir, logger, key="gene"),
        ]
        acq.summarize_validation(results, logger)
        if not args.dry_run:
            acq.write_validation_report(results, LAYER, args.out_dir, logger)

    logger.info("LAYER E4 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
