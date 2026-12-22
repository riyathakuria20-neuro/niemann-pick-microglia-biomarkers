"""Shared utilities for the Phase 4 evidence-acquisition scripts (E1-E5).

This module centralizes the concerns every acquisition layer shares: a retrying
HTTP session, structured logging, common CLI arguments, and validation of
regenerated outputs against the published reference tables.

No layer-specific logic lives here.

Author: LSD insilico pipeline, Phase 4
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import requests

# Make the sibling _phase4_config importable whether this is run from scripts/
# or from the project root.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _phase4_config as cfg  # noqa: E402

# ---------------------------------------------------------------------------
# Provenance constants
# ---------------------------------------------------------------------------
# The date on which the published Phase 4 results were acquired. External
# resources are living databases; re-running these scripts today queries
# CURRENT data, which may differ. This constant is what the published tables
# correspond to, and it is written into every provenance record.
PUBLISHED_ACCESS_DATE = "2026-07-19"

# Resource versions current at PUBLISHED_ACCESS_DATE. Recorded per layer.
SOURCE_VERSIONS = {
    "enrichr": "Enrichr (Ma'ayan Lab), library LINCS_L1000_CRISPR_KO_Consensus_Sigs",
    "rummageo": "RummaGEO GraphQL",
    "string": "STRING v12.0",
    "reactome": "Reactome v85",
    "kegg": "KEGG Release 108",
    "chea3": "ChEA3 (2022 release)",
    "chipx": "Enrichr ChIP-X: ChEA_2022, ENCODE_TF_ChIP-seq_2015, "
             "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
    "hpa": "Human Protein Atlas v23.0",
    "opentargets": "Open Targets Platform v23.06 (GraphQL v4)",
    "clinvar": "NCBI ClinVar via E-utilities",
}

# STRING asks API consumers to identify themselves; sent as caller_identity.
CALLER_IDENTITY = "lsd-insilico-phase4"

# Endpoint aliases used by the acquisition scripts. _phase4_config.ENDPOINTS is
# the pinned Phase 4 registry and is deliberately NOT edited; the two entries
# below are added here because the acquisition layers need base URLs that the
# original registry either spells differently or does not carry at all:
#   proteinatlas -- cfg.ENDPOINTS["hpa"] points at /api, but the per-gene JSON
#                   records used by E4 are served from the site root.
#   chea3        -- cfg.ENDPOINTS["chea3"] already includes the /enrich/ path;
#                   the scripts build that path themselves, so a base URL is
#                   needed to avoid a doubled path segment.
#   uniprot, ensembl -- identifier resolution services not in the registry.
EXTRA_ENDPOINTS = {
    "proteinatlas": "https://www.proteinatlas.org",
    "chea3": "https://maayanlab.cloud/chea3/api",
    "uniprot": "https://rest.uniprot.org",
    "ensembl": "https://rest.ensembl.org",
}

# Resolved endpoint map: pinned registry first, acquisition aliases layered on.
ENDPOINTS = {**cfg.ENDPOINTS, **EXTRA_ENDPOINTS}

# Disease-name keyword vocabulary for the Layer E5 LSD/neurodegeneration filter.
# This is the verbatim published list, recovered from the `lsd_neuro_kw` field of
# checkpoints/phase4_checkpoint5_disease.pkl. Matching is case-insensitive
# substring containment, so stems ("neurodegener", "leukodystroph") are
# intentional and match their inflected forms.
LSD_NEURO_KEYWORDS = [
    "niemann", "lysosomal", "sphingomyelin", "neurodegener", "parkinson",
    "alzheimer", "dementia", "gaucher", "sphingolipid", "leukodystroph",
    "demyelinat", "microglia", "frontotemporal", "amyotrophic",
    "multiple sclerosis", "storage disease",
]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(layer: str) -> logging.Logger:
    """Return a logger writing to both stderr and logs/phase4/phase4_acquisition.log."""
    cfg.ensure_dirs()
    lg = logging.getLogger(f"phase4.{layer}")
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(
            os.path.join(cfg.LOGS_DIR, "phase4_acquisition.log")
        )
        fh.setFormatter(fmt)
        lg.addHandler(fh)
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        lg.addHandler(sh)
    return lg


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class ApiError(RuntimeError):
    """Raised when an external resource cannot be reached after retries."""


def make_session(user_agent: str = "LSD-insilico-phase4/1.0") -> requests.Session:
    """HTTP session with a descriptive User-Agent and connection pooling."""
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent, "Accept": "application/json"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    logger: logging.Logger,
    max_attempts: int = 4,
    backoff: float = 2.0,
    timeout: int = 60,
    **kwargs: Any,
) -> requests.Response:
    """Issue an HTTP request, retrying on transport errors and 5xx/429.

    Uses exponential back-off. Raises ApiError once attempts are exhausted so
    callers can decide between hard-fail and soft-fail per layer design.
    """
    last: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise ApiError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001 - deliberately broad, retried
            last = exc
            if attempt == max_attempts:
                break
            wait = backoff ** attempt
            logger.warning(
                "%s %s attempt %d/%d failed (%s); retrying in %.0fs",
                method, url, attempt, max_attempts, exc, wait,
            )
            time.sleep(wait)
    raise ApiError(f"{method} {url} failed after {max_attempts} attempts: {last}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def base_arg_parser(layer: str, description: str) -> argparse.ArgumentParser:
    """Argument parser carrying the options every acquisition layer supports."""
    p = argparse.ArgumentParser(
        prog=f"{layer}",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out-dir", default=cfg.TABLES_DIR,
        help="Directory for output CSV tables (default: project tables/).",
    )
    p.add_argument(
        "--checkpoint-dir", default=cfg.CHECKPOINTS_DIR,
        help="Directory for the .pkl checkpoint (default: project checkpoints/).",
    )
    p.add_argument(
        "--validate", action="store_true",
        help="After writing, compare regenerated tables against the published "
             "reference tables and report every difference.",
    )
    p.add_argument(
        "--reference-dir", default=cfg.TABLES_DIR,
        help="Directory holding the published reference tables for --validate.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Query the APIs and report what would be written, without writing.",
    )
    p.add_argument(
        "--timeout", type=int, default=60, help="Per-request timeout, seconds.",
    )
    p.add_argument(
        "--max-attempts", type=int, default=4,
        help="Max attempts per request before giving up.",
    )
    return p


# ---------------------------------------------------------------------------
# Output + provenance
# ---------------------------------------------------------------------------
def write_table(
    df: pd.DataFrame, filename: str, out_dir: str, logger: logging.Logger,
    dry_run: bool = False,
) -> str:
    """Write one output table, logging shape and destination."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    if dry_run:
        logger.info("[dry-run] would write %s  shape=%s", path, df.shape)
        return path
    df.to_csv(path, index=False)
    logger.info("wrote %s  shape=%s", path, df.shape)
    return path


def write_provenance(
    rows: Sequence[dict], layer: str, out_dir: str, logger: logging.Logger,
    dry_run: bool = False,
) -> None:
    """Append this layer's provenance rows to tables/phase4/phase4_provenance.csv."""
    prov = pd.DataFrame(list(rows))
    path = os.path.join(out_dir, "phase4_provenance.csv")
    if dry_run:
        logger.info("[dry-run] would record %d provenance row(s)", len(prov))
        return
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[old["layer"] != layer]
        prov = pd.concat([old, prov], ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    prov.to_csv(path, index=False)
    logger.info("recorded provenance for layer %s", layer)


def provenance_row(
    layer: str, source: str, version: str, n_genes_ev: int, n_mods_ev: int,
    note: str = "", access_date: str | None = None,
) -> dict:
    """Provenance row pinned to the acquisition date actually used."""
    n_genes = len(cfg.ALL_GENES)
    n_mods = len(cfg.MODULE_IDS)
    return {
        "layer": layer,
        "source": source,
        "source_version": version,
        "access_date": access_date or time.strftime("%Y-%m-%d"),
        "published_access_date": PUBLISHED_ACCESS_DATE,
        "n_genes_total": n_genes,
        "n_genes_with_evidence": n_genes_ev,
        "gene_coverage_frac": round(n_genes_ev / n_genes, 4),
        "n_modules_total": n_mods,
        "n_modules_with_evidence": n_mods_ev,
        "module_coverage_frac": round(n_mods_ev / n_mods, 4),
        "missingness_note": note,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def compare_to_reference(
    new: pd.DataFrame,
    filename: str,
    reference_dir: str,
    logger: logging.Logger,
    key: str | list[str],
    tol: float = 1e-3,
) -> dict:
    """Compare a regenerated table against its published reference.

    Numeric columns are compared with an absolute tolerance (published tables
    are rounded); non-numeric columns are compared exactly. Returns a dict
    summarizing the comparison, and logs a human-readable report.
    """
    ref_path = os.path.join(reference_dir, filename)
    result: dict[str, Any] = {"table": filename, "reference": ref_path}

    if not os.path.exists(ref_path):
        logger.warning("VALIDATE %s: no reference at %s", filename, ref_path)
        return {**result, "status": "no_reference"}

    ref = pd.read_csv(ref_path)
    keys = [key] if isinstance(key, str) else list(key)

    shared_cols = [c for c in ref.columns if c in new.columns]
    only_ref = [c for c in ref.columns if c not in new.columns]
    only_new = [c for c in new.columns if c not in ref.columns]

    a = new.set_index(keys).sort_index()
    b = ref.set_index(keys).sort_index()
    missing_rows = sorted(set(b.index) - set(a.index))
    extra_rows = sorted(set(a.index) - set(b.index))
    common = sorted(set(a.index) & set(b.index))

    diffs: list[dict] = []
    for col in shared_cols:
        if col in keys:
            continue
        va, vb = a.loc[common, col], b.loc[common, col]
        if pd.api.types.is_numeric_dtype(vb) and pd.api.types.is_numeric_dtype(va):
            d = (va.astype(float) - vb.astype(float)).abs()
            bad = d[(d > tol) & ~(va.isna() & vb.isna())]
            for idx, delta in bad.items():
                diffs.append({"row": idx, "column": col, "new": va.loc[idx],
                              "reference": vb.loc[idx], "abs_delta": float(delta)})
        else:
            neq = va.astype(str).fillna("") != vb.astype(str).fillna("")
            for idx in va.index[neq]:
                diffs.append({"row": idx, "column": col, "new": va.loc[idx],
                              "reference": vb.loc[idx], "abs_delta": None})

    status = "MATCH" if not (diffs or missing_rows or extra_rows or only_ref) else "DIFFER"
    result.update({
        "status": status,
        "n_rows_new": len(new), "n_rows_reference": len(ref),
        "n_cells_differing": len(diffs),
        "missing_rows": missing_rows, "extra_rows": extra_rows,
        "columns_only_in_reference": only_ref, "columns_only_in_new": only_new,
        "differences": diffs[:200],
    })

    logger.info(
        "VALIDATE %-44s %s  rows new/ref=%d/%d  differing cells=%d",
        filename, status, len(new), len(ref), len(diffs),
    )
    for c in (only_ref or []):
        logger.warning("VALIDATE %s: column missing from regenerated: %s", filename, c)
    for d in diffs[:12]:
        logger.warning(
            "VALIDATE %s: row=%s col=%s new=%r ref=%r", filename,
            d["row"], d["column"], d["new"], d["reference"],
        )
    if len(diffs) > 12:
        logger.warning("VALIDATE %s: ... %d more differing cells", filename, len(diffs) - 12)
    return result


def write_validation_report(
    results: Iterable[dict], layer: str, out_dir: str, logger: logging.Logger,
) -> str:
    """Persist validation results as JSON next to the tables."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"validation_{layer}.json")
    payload = {
        "layer": layer,
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "published_access_date": PUBLISHED_ACCESS_DATE,
        "results": list(results),
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    logger.info("validation report -> %s", path)
    return path


def summarize_validation(results: Sequence[dict], logger: logging.Logger) -> bool:
    """Log a one-line verdict per table. Returns True if everything matched."""
    ok = True
    logger.info("-" * 68)
    for r in results:
        logger.info("  %-44s %s", r["table"], r.get("status"))
        if r.get("status") != "MATCH":
            ok = False
    logger.info("  OVERALL: %s", "MATCH" if ok else "DIFFERENCES PRESENT")
    logger.info("-" * 68)
    return ok


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------
def module_frame() -> pd.DataFrame:
    """One row per (gene, module_id) for all 41 module genes."""
    return pd.DataFrame(
        [{"gene": g, "module_id": m} for m, gs in cfg.MODULE_GENES.items() for g in gs]
    ).sort_values("gene").reset_index(drop=True)


def minmax(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0,1]; constant input maps to 0."""
    s = s.astype(float)
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)
