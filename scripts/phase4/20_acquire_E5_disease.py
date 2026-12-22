#!/usr/bin/env python3
"""Phase 4, Layer E5 — Disease-association evidence.

QUESTION
    Are the module genes independently implicated in lysosomal storage disorders
    or neurodegeneration by human genetics and curated disease associations?

METHOD — TWO SOURCES, ONE BLENDED SCORE
    1. Open Targets Platform (GraphQL). For each gene, retrieve associated
       diseases with their overall association scores. Keep the associations
       whose disease name matches the LSD/neurodegeneration keyword set
       (`LSD_NEURO_KEYWORDS` in _phase4_config.py) and take the maximum score:

           max_lsd_neuro_score = max(overall score over matching diseases)

    2. ClinVar (NCBI E-utilities). Count submitted variants for the gene
       classified Pathogenic or Likely_pathogenic:

           clinvar_pathogenic = n variants
           clinvar_log        = log10(n + 1)

    3. Blend, normalizing the ClinVar term across the 41 module genes so both
       terms are on [0, 1]:

           gene_disease_score = 0.6 * max_lsd_neuro_score
                              + 0.4 * (clinvar_log / max(clinvar_log))

       The 60/40 split favours curated disease association over raw variant
       count, because variant counts track how heavily a gene has been
       sequenced as well as how pathogenic it is.

       IMPORTANT NORMALIZATION DETAIL: the ClinVar denominator is the maximum
       over the 41 MODULE genes only. SMPD1 itself (502 pathogenic variants) is
       retrieved as a reference row but is EXCLUDED from the denominator.
       Normalizing by SMPD1 instead shifts gene_disease_score by up to 0.023 and
       does not reproduce the published table.

    4. disease_assoc_score(module) = mean(gene_disease_score over module genes)

PUBLISHED RESULT
    M10 Sphingolipid metabolism = 0.601, the second-highest external axis after
    network proximity — independent genetic support for the same module the
    network layer favours.

EXTERNAL RESOURCES AND VERSIONS
    Open Targets Platform 23.06   https://api.platform.opentargets.org/api/v4/graphql
    ClinVar (NCBI E-utilities)    https://eutils.ncbi.nlm.nih.gov/entrez/eutils
        snapshot 2023-05 as recorded in the published provenance
    Published access date: 2026-07-19

REPRODUCIBILITY CAVEAT
    Both sources are moving targets and this is the layer most exposed to drift.
    Open Targets re-computes association scores every quarterly release, so
    `max_lsd_neuro_score` will differ numerically from the published table on any
    re-run against a later release. ClinVar grows continuously and variant
    reclassification is routine, so `clinvar_pathogenic` counts only increase.
    Because the ClinVar term is min-max normalized within the gene set, uniform
    growth largely cancels; a single gene gaining disproportionate variants will
    change the ranking.

    This layer therefore cannot be reproduced exactly without a pinned release.
    Pass `--ot-version` / `--clinvar-snapshot` to record which release a re-run
    used, and `--validate` to quantify the difference against the published
    tables. The published values remain the citable numbers; a re-run is a
    stability check, not a replacement.

    MEASURED DRIFT at re-run (2026-08-07), against the published tables:
        Open Targets — max_lsd_neuro_score, n_lsd_neuro_assoc, top_lsd_neuro,
            n_shared_smpd1_disease: IDENTICAL for all 41 genes. The association
            scores have not moved.
        ClinVar — clinvar_pathogenic changed for 8 of 41 genes, by +1 variant
            each except PIK3CA (+11) and UCHL1 (-1, a reclassification).
        Propagated effect: gene_disease_score changed for 4 genes in the 4th
            decimal (max |delta| 0.0059); disease_assoc_score changed for 1 of 8
            modules (M6, 0.3614 -> 0.3634). All rankings preserved; M10 remains
            highest at 0.601. This is the expected magnitude — if a re-run shows
            more than this, inspect the Open Targets release notes.

OUTPUTS
    tables/disease_association_module_scores.csv
    tables/disease_association_gene_scores.csv
    checkpoints/phase4_checkpoint5_disease.pkl
"""
from __future__ import annotations

import os
import pickle
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _phase4_config as cfg
import _phase4_acquisition as acq

LAYER = "E5_disease"

W_OPENTARGETS, W_CLINVAR = 0.6, 0.4
N_TOP_DISEASES = 3          # diseases named in `top_lsd_neuro`
OT_PAGE_SIZE = 200          # associated diseases retrieved per gene

OT_QUERY = """
query GeneAssoc($ensemblId: String!, $size: Int!) {
  target(ensemblId: $ensemblId) {
    approvedSymbol
    associatedDiseases(page: {index: 0, size: $size}) {
      count
      rows { score disease { id name } }
    }
  }
}
"""


def resolve_ensembl(session, logger, timeout, max_attempts) -> dict[str, str]:
    """Symbol -> Ensembl gene id for module genes plus SMPD1."""
    symbols = [*cfg.ALL_GENES, "SMPD1"]
    resp = acq.request_with_retry(
        session, "POST", f"{acq.ENDPOINTS['ensembl']}/lookup/symbol/homo_sapiens",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
        headers={"Content-Type": "application/json"}, json={"symbols": symbols},
    )
    out = {s: r["id"] for s, r in resp.json().items() if r.get("id")}
    logger.info("resolved %d/%d Ensembl ids", len(out), len(symbols))
    return out


def is_lsd_neuro(disease_name: str) -> bool:
    """Keyword match against the LSD / neurodegeneration disease vocabulary."""
    low = disease_name.lower()
    return any(kw.lower() in low for kw in acq.LSD_NEURO_KEYWORDS)


def fetch_opentargets(session, logger, timeout, max_attempts, ens_map):
    """Per gene: all associations, and the LSD/neuro-filtered subset."""
    all_assoc: dict[str, list[tuple[str, float]]] = {}
    lsd_assoc: dict[str, list[tuple[str, float]]] = {}
    # `count` is the server-side TOTAL number of associated diseases, which can
    # far exceed the page we retrieve. n_assoc_total in the published table is
    # that total, NOT the number of rows fetched — so it is recorded separately.
    n_total: dict[str, int] = {}
    for sym, eid in ens_map.items():
        try:
            resp = acq.request_with_retry(
                session, "POST", acq.ENDPOINTS["opentargets"], logger=logger,
                timeout=timeout, max_attempts=max_attempts,
                json={"query": OT_QUERY,
                      "variables": {"ensemblId": eid, "size": OT_PAGE_SIZE}},
            )
            target = (resp.json().get("data") or {}).get("target") or {}
            assoc = (target.get("associatedDiseases") or {})
            rows = assoc.get("rows") or []
            n_total[sym] = int(assoc.get("count") or len(rows))
        except acq.ApiError:
            logger.warning("Open Targets: no data for %s (%s)", sym, eid)
            rows, n_total[sym] = [], 0
        pairs = [((r.get("disease") or {}).get("name", ""), float(r.get("score", 0.0)))
                 for r in rows]
        all_assoc[sym] = pairs
        lsd_assoc[sym] = sorted(
            [(n, s) for n, s in pairs if n and is_lsd_neuro(n)],
            key=lambda x: -x[1])
        logger.info("%-10s %5d associations total (%d fetched), %3d LSD/neuro",
                    sym, n_total[sym], len(pairs), len(lsd_assoc[sym]))
    return all_assoc, lsd_assoc, n_total


def fetch_clinvar(session, logger, timeout, max_attempts, symbols) -> dict[str, int]:
    """Pathogenic / Likely-pathogenic ClinVar variant counts per gene symbol."""
    counts: dict[str, int] = {}
    for sym in symbols:
        term = (f'{sym}[gene] AND ("Pathogenic"[Clinical_Significance] OR '
                f'"Likely pathogenic"[Clinical_Significance])')
        try:
            resp = acq.request_with_retry(
                session, "GET", f"{acq.ENDPOINTS['eutils']}/esearch.fcgi",
                logger=logger, timeout=timeout, max_attempts=max_attempts,
                params={"db": "clinvar", "term": term, "retmode": "xml",
                        "retmax": 0},
            )
            root = ET.fromstring(resp.text)
            counts[sym] = int((root.findtext("Count") or "0"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("ClinVar: query failed for %s (%s); recording 0", sym, exc)
            counts[sym] = 0
    logger.info("ClinVar: median count %.0f across %d genes",
                float(np.median(list(counts.values()))), len(counts))
    return counts


def score_genes(lsd_assoc, all_assoc, n_total, clinvar, smpd1_diseases, logger) -> pd.DataFrame:
    """Blend the two sources into gene_disease_score."""
    smpd1_names = {n.lower() for n in smpd1_diseases}
    rows = []
    for gene in cfg.ALL_GENES:
        hits = lsd_assoc.get(gene, [])
        max_score = max((s for _, s in hits), default=0.0)
        top = "; ".join(f"{n}({s:.2f})" for n, s in hits[:N_TOP_DISEASES])
        shared = len({n.lower() for n, _ in all_assoc.get(gene, [])} & smpd1_names)
        n_pathogenic = int(clinvar.get(gene, 0))
        rows.append({
            "gene": gene,
            "module_id": cfg.GENE_TO_MODULE[gene],
            "n_assoc_total": int(n_total.get(gene, 0)),
            "n_lsd_neuro_assoc": len(hits),
            "max_lsd_neuro_score": round(max_score, 3),
            "top_lsd_neuro": top or np.nan,
            "n_shared_smpd1_disease": shared,
            "clinvar_pathogenic": n_pathogenic,
            "clinvar_log": float(np.log10(n_pathogenic + 1)),
        })
    df = pd.DataFrame(rows).sort_values("gene").reset_index(drop=True)

    # ClinVar normalization is over MODULE genes only; SMPD1 is excluded.
    denom = df.clinvar_log.max()
    logger.info("ClinVar normalization denominator (module-gene max) = %.4f", denom)
    norm = df.clinvar_log / denom if denom > 0 else 0.0
    df["gene_disease_score"] = (
        W_OPENTARGETS * df.max_lsd_neuro_score + W_CLINVAR * norm).round(4)
    return df


def score_modules(gene_scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for module_id in cfg.MODULE_IDS:
        sub = gene_scores[gene_scores.module_id == module_id]
        rows.append({
            "module_id": module_id,
            "module_size": len(sub),
            "mean_max_lsd_neuro_score": round(sub.max_lsd_neuro_score.mean(), 3),
            "max_max_lsd_neuro_score": round(sub.max_lsd_neuro_score.max(), 3),
            "n_genes_lsd_neuro_assoc": int((sub.n_lsd_neuro_assoc > 0).sum()),
            "mean_clinvar_pathogenic": round(sub.clinvar_pathogenic.mean(), 1),
            "sum_clinvar_pathogenic": int(sub.clinvar_pathogenic.sum()),
            "mean_shared_smpd1_disease": round(sub.n_shared_smpd1_disease.mean(), 1),
            "disease_assoc_score": round(sub.gene_disease_score.mean(), 4),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = acq.base_arg_parser(
        LAYER, "Acquire Layer E5 disease-association evidence.")
    parser.add_argument("--ot-version", default=acq.SOURCE_VERSIONS["opentargets"],
                        help="Open Targets release used by this run (provenance).")
    parser.add_argument("--clinvar-snapshot", default=acq.SOURCE_VERSIONS["clinvar"],
                        help="ClinVar snapshot label for this run (provenance).")
    args = parser.parse_args(argv)
    logger = acq.get_logger(LAYER)
    logger.info("LAYER E5 — disease association (Open Targets %s + ClinVar %s)",
                args.ot_version, args.clinvar_snapshot)

    session = acq.make_session()
    ens = resolve_ensembl(session, logger, args.timeout, args.max_attempts)
    all_assoc, lsd_assoc, n_total = fetch_opentargets(
        session, logger, args.timeout, args.max_attempts, ens)
    clinvar = fetch_clinvar(session, logger, args.timeout, args.max_attempts,
                            [*cfg.ALL_GENES, "SMPD1"])

    smpd1_diseases = dict(all_assoc.get("SMPD1", []))
    logger.info("SMPD1 reference: %d associations, %d pathogenic ClinVar variants",
                len(smpd1_diseases), clinvar.get("SMPD1", 0))

    gene_scores = score_genes(lsd_assoc, all_assoc, n_total, clinvar, smpd1_diseases, logger)
    module_scores = score_modules(gene_scores)
    top = module_scores.sort_values("disease_assoc_score", ascending=False).iloc[0]
    logger.info("highest disease association: M%d = %.3f",
                top.module_id, top.disease_assoc_score)

    acq.write_table(module_scores, "disease_association_module_scores.csv",
                    args.out_dir, logger, args.dry_run)
    acq.write_table(gene_scores, "disease_association_gene_scores.csv",
                    args.out_dir, logger, args.dry_run)

    if not args.dry_run:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        p = os.path.join(args.checkpoint_dir, "phase4_checkpoint5_disease.pkl")
        with open(p, "wb") as fh:
            pickle.dump({"module_scores": module_scores, "gene_scores": gene_scores,
                         "clinvar": clinvar, "smpd1_diseases": smpd1_diseases,
                         "all_assoc": all_assoc, "lsd_assoc": lsd_assoc,
                         "ot_version": args.ot_version,
                         "clinvar_snapshot": args.clinvar_snapshot}, fh)
        logger.info("checkpoint -> %s", p)

    acq.write_provenance([acq.provenance_row(
        "E5", f"Open Targets {args.ot_version} + ClinVar {args.clinvar_snapshot}",
        args.ot_version, len(cfg.ALL_GENES), len(cfg.MODULE_IDS),
        f"0.6*OT + 0.4*norm(log10 ClinVar+1), denominator = module-gene max "
        f"(SMPD1 excluded); top module M{int(top.module_id)}="
        f"{top.disease_assoc_score:.3f}",
    )], LAYER, args.out_dir, logger, args.dry_run)

    if args.validate:
        results = [
            acq.compare_to_reference(module_scores,
                                     "disease_association_module_scores.csv",
                                     args.reference_dir, logger, key="module_id"),
            acq.compare_to_reference(gene_scores,
                                     "disease_association_gene_scores.csv",
                                     args.reference_dir, logger, key="gene"),
        ]
        acq.summarize_validation(results, logger)
        if not args.dry_run:
            acq.write_validation_report(results, LAYER, args.out_dir, logger)
        logger.info("NOTE: numeric drift here is expected — Open Targets and "
                    "ClinVar are unpinned moving targets. See script header.")

    logger.info("LAYER E5 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
