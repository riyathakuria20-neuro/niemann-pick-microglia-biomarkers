#!/usr/bin/env python3
"""Phase 4, Layer E2 — ASM functional-network proximity.

QUESTION
    How close is each conserved module to SMPD1 (acid sphingomyelinase) in
    curated functional space?

DESIGN — ONE COMPOSITE SCORE FROM THREE COMPLEMENTARY SOURCES
    Three complementary, potentially correlated indicators of functional proximity to SMPD1 are combined into a
    single per-gene connectivity value, then averaged per module. Using one
    composite rather than three separate layers prevents the same protein
    interaction from being counted three times through correlated databases.

        gene_connectivity = 0.50 * min(STRING_combined_score, 1.0)
                          + 0.25 * [Reactome pathway co-membership >= 1]
                          + 0.25 * [KEGG specific-pathway co-membership >= 1]

        asm_network_score(module) = mean(gene_connectivity over module genes)

    STRING contributes the continuous half because its combined score is a
    calibrated confidence; the two pathway sources contribute binary quarters
    because co-membership is a set relation with no natural magnitude. KEGG
    co-membership is restricted to *specific* pathways: the global maps
    (hsa01100 Metabolic pathways, hsa01110 Biosynthesis of secondary
    metabolites) are excluded, since almost every metabolic gene shares them and
    they carry no proximity information.

PUBLISHED RESULT
    M10 Sphingolipid metabolism scores 0.863 — the most ASM-proximal module by
    this axis. M6 Translation Elongation scores 0.000: no STRING edge, no
    shared pathway. This is the layer that establishes external ASM centrality
    as a complementary external measure alongside the internal NPC-remodelling evidence.

EXTERNAL RESOURCES AND VERSIONS
    STRING     v12.0    https://string-db.org/api        (species 9606)
    Reactome   v85      https://reactome.org/ContentService
    KEGG       v108     https://rest.kegg.jp             (hsa:6609 = SMPD1)
    Published access date: 2026-07-19

REPRODUCIBILITY — EXACT
    Verified 2026-08-07: both output tables reproduce the published values with
    ZERO differing cells (41/41 genes, 8/8 modules; M10 = 0.863). All three
    resources are versioned releases and STRING v12.0 is a frozen archive.
    Reactome and KEGG do add pathway annotations continuously, so a future
    release could add a co-membership and raise a gene's connectivity by 0.25;
    re-run with --validate to detect that.

    KEGG IDENTIFIER PITFALL (fixed here — the cause of a 0.083 error in M10)
    `/list/hsa` gives each gene as "PRIMARY, ALIAS, ALIAS; product name". Several
    module genes' primary symbols are *aliases* of unrelated genes: PSAP is an
    alias of MTCH1 (hsa:23787). Matching aliases as freely as primaries and
    taking the first hit therefore resolved PSAP to MTCH1 instead of prosaposin
    (hsa:5660), zeroing PSAP's KEGG co-membership and dropping M10's network
    score from 0.863 to 0.780. Primary symbols are now collected first and
    aliases only fill genes still unresolved, with a warning when that happens.
    Any re-implementation of this layer must preserve that precedence.

OUTPUTS
    tables/asm_network_module_scores.csv
    tables/asm_network_gene_scores.csv
    checkpoints/phase4_checkpoint2_network.pkl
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

LAYER = "E2_network"

SMPD1_UNIPROT = "P17405"        # human acid sphingomyelinase
SMPD1_KEGG = "hsa:6609"
STRING_SPECIES = 9606

# KEGG global/overview maps excluded from "specific pathway" co-membership.
KEGG_GLOBAL_MAPS = {"hsa01100", "hsa01110", "hsa01120", "hsa01200", "hsa01210",
                    "hsa01212", "hsa01230", "hsa01232", "hsa01250"}

W_STRING, W_REACTOME, W_KEGG = 0.50, 0.25, 0.25


# ---------------------------------------------------------------------------
# STRING
# ---------------------------------------------------------------------------
def fetch_string_edges(session, logger, timeout, max_attempts) -> dict[str, float]:
    """SMPD1-to-module-gene STRING combined scores, as {gene: score in [0,1]}.

    The `network` endpoint is queried with SMPD1 plus all module genes so that
    every returned row is an edge inside the requested set; rows touching SMPD1
    are kept. Genes with no returned edge score 0.0 (absence of evidence is
    encoded as zero proximity, not as missing data).
    """
    identifiers = "%0d".join(["SMPD1", *cfg.ALL_GENES])
    logger.info("STRING: querying network for SMPD1 + %d module genes",
                len(cfg.ALL_GENES))
    resp = acq.request_with_retry(
        session, "POST", f"{acq.ENDPOINTS['string']}/tsv/network",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
        # required_score=0 is LOAD-BEARING. STRING's default confidence cut
        # (400) discards weak edges, but the published table records SMPD1
        # scores as low as 0.163 (VDAC1) — i.e. the original query kept
        # sub-threshold edges and let the score itself carry the weight rather
        # than applying a hard cut. Omitting this returns only 5 of the 11
        # published edges.
        data={"identifiers": identifiers, "species": STRING_SPECIES,
              "required_score": 0,
              "caller_identity": acq.CALLER_IDENTITY},
    )
    edges: dict[str, float] = {}
    for line in resp.text.strip().split("\n")[1:]:
        f = line.split("\t")
        if len(f) < 6:
            continue
        a, b, score = f[2].upper(), f[3].upper(), float(f[5])
        if a == "SMPD1" and b != "SMPD1":
            edges[b] = max(edges.get(b, 0.0), score)
        elif b == "SMPD1" and a != "SMPD1":
            edges[a] = max(edges.get(a, 0.0), score)
    logger.info("STRING: %d module genes with an SMPD1 edge", len(edges))
    return {g: edges.get(g, 0.0) for g in cfg.ALL_GENES}


# ---------------------------------------------------------------------------
# Reactome
# ---------------------------------------------------------------------------
def _reactome_pathways(session, logger, timeout, max_attempts, uniprot: str) -> set[str]:
    """Lowest-level Reactome pathway stIds containing a UniProt accession."""
    url = (f"{acq.ENDPOINTS['reactome']}/data/mapping/UniProt/"
           f"{uniprot}/pathways")
    try:
        resp = acq.request_with_retry(
            session, "GET", url, logger=logger, timeout=timeout,
            max_attempts=max_attempts, params={"species": "9606"},
        )
        return {p["stId"] for p in resp.json() if "stId" in p}
    except acq.ApiError:
        logger.warning("Reactome: no mapping for %s", uniprot)
        return set()


def fetch_reactome_comembership(
    session, logger, timeout, max_attempts, uniprot_map: dict[str, str]
) -> dict[str, list[str]]:
    """Reactome pathways each module gene shares with SMPD1."""
    smpd1_paths = _reactome_pathways(session, logger, timeout, max_attempts,
                                    SMPD1_UNIPROT)
    logger.info("Reactome: SMPD1 in %d pathways", len(smpd1_paths))
    shared: dict[str, list[str]] = {}
    for gene in cfg.ALL_GENES:
        acc = uniprot_map.get(gene)
        if not acc:
            shared[gene] = []
            continue
        shared[gene] = sorted(
            _reactome_pathways(session, logger, timeout, max_attempts, acc)
            & smpd1_paths
        )
    n = sum(1 for v in shared.values() if v)
    logger.info("Reactome: %d module genes co-member with SMPD1", n)
    return shared


# ---------------------------------------------------------------------------
# KEGG
# ---------------------------------------------------------------------------
def _kegg_pathways(session, logger, timeout, max_attempts, kegg_id: str) -> set[str]:
    """KEGG pathway ids for a gene, excluding global/overview maps."""
    try:
        resp = acq.request_with_retry(
            session, "GET", f"{acq.ENDPOINTS['kegg']}/link/pathway/{kegg_id}",
            logger=logger, timeout=timeout, max_attempts=max_attempts,
        )
    except acq.ApiError:
        return set()
    out = set()
    for line in resp.text.strip().split("\n"):
        if "\t" in line:
            pid = line.split("\t")[1].replace("path:", "").strip()
            if pid and pid not in KEGG_GLOBAL_MAPS:
                out.add(pid)
    return out


def fetch_kegg_comembership(
    session, logger, timeout, max_attempts, kegg_map: dict[str, str]
) -> dict[str, list[str]]:
    """Specific (non-global) KEGG pathways each module gene shares with SMPD1."""
    smpd1_paths = _kegg_pathways(session, logger, timeout, max_attempts, SMPD1_KEGG)
    logger.info("KEGG: SMPD1 in %d specific pathways", len(smpd1_paths))
    shared: dict[str, list[str]] = {}
    for gene in cfg.ALL_GENES:
        kid = kegg_map.get(gene)
        shared[gene] = sorted(
            _kegg_pathways(session, logger, timeout, max_attempts, kid) & smpd1_paths
        ) if kid else []
    n = sum(1 for v in shared.values() if v)
    logger.info("KEGG: %d module genes co-member with SMPD1", n)
    return shared


def resolve_identifiers(session, logger, timeout, max_attempts):
    """Map gene symbols to UniProt accessions (for Reactome) and KEGG gene ids."""
    uniprot: dict[str, str] = {}
    resp = acq.request_with_retry(
        session, "GET", f"{acq.ENDPOINTS['uniprot']}/uniprotkb/search",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
        params={"query": "(" + " OR ".join(f"gene_exact:{g}" for g in cfg.ALL_GENES)
                         + ") AND organism_id:9606 AND reviewed:true",
                "fields": "accession,gene_primary", "size": 500, "format": "json"},
    )
    for rec in resp.json().get("results", []):
        for g in rec.get("genes", []):
            sym = (g.get("geneName") or {}).get("value", "").upper()
            if sym in cfg.GENE_TO_MODULE and sym not in uniprot:
                uniprot[sym] = rec["primaryAccession"]
    logger.info("resolved %d/%d UniProt accessions", len(uniprot), len(cfg.ALL_GENES))

    kegg: dict[str, str] = {}
    resp = acq.request_with_retry(
        session, "GET", f"{acq.ENDPOINTS['kegg']}/list/hsa",
        logger=logger, timeout=timeout, max_attempts=max_attempts,
    )
    # `/list/hsa` returns 4 tab-separated fields: id, type, locus, description.
    # Gene symbols live at the START of the DESCRIPTION field (last column) as a
    # semicolon-delimited "SYM, ALIAS, ALIAS; product name". Earlier KEGG
    # releases put symbols in field 2, which is why a fixed index silently
    # resolved zero genes — take the last field and parse it.
    #
    # The FIRST comma-separated token is the primary (HGNC) symbol; the rest are
    # aliases. Matching aliases as freely as primaries mis-resolves genes whose
    # symbol is another gene's alias: PSAP is an alias of MTCH1 (hsa:23787), and
    # first-match-wins on aliases assigned PSAP to MTCH1 rather than prosaposin
    # (hsa:5660), which zeroed PSAP's KEGG co-membership and dropped M10's
    # network score from 0.863 to 0.780. Primary symbols are therefore collected
    # in a first pass and aliases only fill genes still unresolved afterwards.
    wanted = set(cfg.ALL_GENES)
    alias_fallback: dict[str, str] = {}
    for line in resp.text.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        symbols = [s.strip().upper() for s in parts[-1].split(";")[0].split(",")]
        if not symbols:
            continue
        primary, aliases = symbols[0], symbols[1:]
        if primary in wanted and primary not in kegg:
            kegg[primary] = parts[0]
        for alias in aliases:
            if alias in wanted and alias not in alias_fallback:
                alias_fallback[alias] = parts[0]
    for sym, kid in alias_fallback.items():
        if sym not in kegg:
            logger.warning("KEGG: %s resolved via alias only -> %s", sym, kid)
            kegg[sym] = kid
    logger.info("resolved %d/%d KEGG gene ids", len(kegg), len(cfg.ALL_GENES))
    return uniprot, kegg


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_genes(string_edges, reactome, kegg) -> pd.DataFrame:
    rows = []
    for gene in cfg.ALL_GENES:
        s = float(string_edges.get(gene, 0.0))
        n_r, n_k = len(reactome.get(gene, [])), len(kegg.get(gene, []))
        rows.append({
            "gene": gene,
            "module_id": cfg.GENE_TO_MODULE[gene],
            "string_smpd1_score": round(s, 3),
            "reactome_shared_pathways": n_r,
            "kegg_shared_specific_pathways": n_k,
            "asm_connected": bool(s > 0 or n_r > 0 or n_k > 0),
            "gene_connectivity": round(
                W_STRING * min(s, 1.0)
                + W_REACTOME * (1 if n_r >= 1 else 0)
                + W_KEGG * (1 if n_k >= 1 else 0), 4),
        })
    return pd.DataFrame(rows).sort_values("gene").reset_index(drop=True)


def score_modules(gene_scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for module_id in cfg.MODULE_IDS:
        sub = gene_scores[gene_scores.module_id == module_id]
        rows.append({
            "module_id": module_id,
            "module_size": len(sub),
            "n_asm_connected": int(sub.asm_connected.sum()),
            "frac_asm_connected": round(sub.asm_connected.mean(), 3),
            "mean_string_smpd1": round(sub.string_smpd1_score.mean(), 3),
            "max_string_smpd1": round(sub.string_smpd1_score.max(), 3),
            "n_reactome_shared": int((sub.reactome_shared_pathways > 0).sum()),
            "n_kegg_shared": int((sub.kegg_shared_specific_pathways > 0).sum()),
            "asm_network_score": round(sub.gene_connectivity.mean(), 4),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = acq.base_arg_parser(
        LAYER, "Acquire Layer E2 ASM functional-network proximity."
    ).parse_args(argv)
    logger = acq.get_logger(LAYER)
    logger.info("LAYER E2 — ASM functional-network proximity (STRING+Reactome+KEGG)")

    session = acq.make_session()
    uniprot_map, kegg_map = resolve_identifiers(
        session, logger, args.timeout, args.max_attempts)
    string_edges = fetch_string_edges(session, logger, args.timeout, args.max_attempts)
    reactome = fetch_reactome_comembership(
        session, logger, args.timeout, args.max_attempts, uniprot_map)
    kegg = fetch_kegg_comembership(
        session, logger, args.timeout, args.max_attempts, kegg_map)

    gene_scores = score_genes(string_edges, reactome, kegg)
    module_scores = score_modules(gene_scores)
    top = module_scores.sort_values("asm_network_score", ascending=False)
    logger.info("most ASM-proximal: M%d = %.3f | least: M%d = %.3f",
                top.iloc[0].module_id, top.iloc[0].asm_network_score,
                top.iloc[-1].module_id, top.iloc[-1].asm_network_score)

    acq.write_table(module_scores, "asm_network_module_scores.csv",
                    args.out_dir, logger, args.dry_run)
    acq.write_table(gene_scores, "asm_network_gene_scores.csv",
                    args.out_dir, logger, args.dry_run)

    if not args.dry_run:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        p = os.path.join(args.checkpoint_dir, "phase4_checkpoint2_network.pkl")
        with open(p, "wb") as fh:
            pickle.dump({"module_scores": module_scores, "gene_scores": gene_scores,
                         "smpd1_string_edges": string_edges,
                         "reactome_comembers": reactome,
                         "kegg_specific": kegg,
                         "uniprot_map": uniprot_map, "kegg_map": kegg_map}, fh)
        logger.info("checkpoint -> %s", p)

    acq.write_provenance([acq.provenance_row(
        "E2", "STRING v12.0 + Reactome v85 + KEGG v108",
        acq.SOURCE_VERSIONS["string"],
        int(gene_scores.asm_connected.sum()), len(cfg.MODULE_IDS),
        f"top module M{int(top.iloc[0].module_id)}="
        f"{top.iloc[0].asm_network_score:.3f}; weights 0.50/0.25/0.25",
    )], LAYER, args.out_dir, logger, args.dry_run)

    if args.validate:
        results = [
            acq.compare_to_reference(module_scores, "asm_network_module_scores.csv",
                                     args.reference_dir, logger, key="module_id"),
            acq.compare_to_reference(gene_scores, "asm_network_gene_scores.csv",
                                     args.reference_dir, logger, key="gene"),
        ]
        acq.summarize_validation(results, logger)
        if not args.dry_run:
            acq.write_validation_report(results, LAYER, args.out_dir, logger)

    logger.info("LAYER E2 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
