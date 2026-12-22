"""Phase 4 configuration — Integrative prioritization of conserved lysosomal
regulatory modules using internal discoveries and complementary ASM-centered evidence.

Centralizes all paths, identifiers, endpoints, and constants. No analysis here.
"""
import os, logging
from datetime import date

# ---------------------------------------------------------------- paths
# Resolve all project paths relative to this repository. Tables, figures,
# documentation, checkpoints, and logs are stored in the repository tree.
_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
TABLES_DIR      = os.path.join(PROJECT_ROOT, "tables", "phase4")
FIGURES_DIR     = os.path.join(PROJECT_ROOT, "figures", "phase4")
DOCS_DIR        = os.path.join(PROJECT_ROOT, "docs")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "phase4")
LOGS_DIR        = os.path.join(PROJECT_ROOT, "logs", "phase4")

def ensure_dirs():
    for d in (TABLES_DIR, FIGURES_DIR, DOCS_DIR, CHECKPOINTS_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------- modules
# 8 STRING MCL clusters carried from Phases 1-3. Never renamed / collapsed.
MODULE_IDS = [1, 4, 5, 6, 7, 8, 9, 10]
STRING_CLUSTER_NAMES = {
    1:  "PKA activation in glucagon signalling",
    4:  "Epidermal growth factor receptor signaling pathway",
    5:  "Rho protein signal transduction",
    6:  "Eukaryotic Translation Elongation",
    7:  "Apoptosis",
    8:  "Blood microparticle",
    9:  "Response to unfolded protein",
    10: "Sphingolipid metabolism",
}
# 41 human genes per module (from final_module_evidence_table.csv, Phase 3).
MODULE_GENES = {
    1:  ["ADCY2", "ADCY7", "ADCY9"],
    4:  ["GAB1", "GRB2", "IRS2", "JAK2", "PIK3CA", "PTK2", "PTK2B", "PTPN1",
         "ROCK2", "STAT1", "STAT3", "SYK"],
    5:  ["CDC42SE2", "CFL1", "MAP3K4", "PAK1", "RALA"],
    6:  ["EEF1A1", "GFAP", "NACA", "PCBP1"],
    7:  ["BCL2L1", "BNIP3L", "CTSS", "VDAC1"],
    8:  ["A2M"],
    9:  ["BAG3", "DNAJA1", "DNAJB1", "HSP90AA1", "HSP90AB1", "HSPA4", "HSPA8",
         "HSPD1", "UCHL1"],
    10: ["ASAH1", "PSAP", "UGT8"],
}
ALL_GENES = sorted({g for gs in MODULE_GENES.values() for g in gs})  # 41
GENE_TO_MODULE = {g: m for m, gs in MODULE_GENES.items() for g in gs}

# ---------------------------------------------------------------- SMPD1 / ASM
SMPD1 = {
    "symbol":  "SMPD1",
    "ensembl": "ENSG00000166311",
    "entrez":  "6609",
    "uniprot": "P17405",
    "string":  "9606.ENSP00000340409",
}

# ---------------------------------------------------------------- endpoints
ENDPOINTS = {
    # Layer E1 perturbation
    "enrichr":       "https://maayanlab.cloud/Enrichr",
    "enrichr_speedrichr": "https://maayanlab.cloud/speedrichr/api",
    "rummageo":      "https://rummageo.com/graphql",
    # Layer E2 functional network
    "string":        "https://string-db.org/api",
    "kegg":          "https://rest.kegg.jp",
    "reactome":      "https://reactome.org/ContentService",
    # Layer E3 regulation
    "chea3":         "https://maayanlab.cloud/chea3/api/enrich/",
    "jaspar":        "https://jaspar.genereg.net/api/v1",
    # Layer E4 brain expression
    "gtex":          "https://gtexportal.org/api/v2",
    "hpa":           "https://www.proteinatlas.org/api",
    # Layer E5 disease
    "eutils":        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
    "opentargets":   "https://api.platform.opentargets.org/api/v4/graphql",
    "mygene":        "https://mygene.info/v3",
}

# KEGG pathways of interest for the ASM functional network
KEGG_PATHWAYS = {"sphingolipid_metabolism": "hsa00600", "lysosome": "hsa04142"}

# ---------------------------------------------------------------- constants
RANDOM_SEED = 0
FDR_ALPHA   = 0.05
ACCESS_DATE = date.today().isoformat()

# ---------------------------------------------------------------- logging
def get_logger(name="phase4"):
    ensure_dirs()
    lg = logging.getLogger(name)
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(LOGS_DIR, "phase4.log"))
        fh.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        lg.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        lg.addHandler(sh)
    return lg

# ---------------------------------------------------------------- provenance
PROVENANCE_COLS = [
    "layer", "source", "source_version", "access_date",
    "n_genes_total", "n_genes_with_evidence", "gene_coverage_frac",
    "n_modules_total", "n_modules_with_evidence", "module_coverage_frac",
    "missingness_note",
]

def provenance_row(layer, source, version, n_genes_ev, n_mods_ev, note=""):
    """Build one provenance-ledger row with coverage fractions filled in."""
    return {
        "layer": layer, "source": source, "source_version": version,
        "access_date": ACCESS_DATE,
        "n_genes_total": len(ALL_GENES), "n_genes_with_evidence": n_genes_ev,
        "gene_coverage_frac": round(n_genes_ev / len(ALL_GENES), 4),
        "n_modules_total": len(MODULE_IDS), "n_modules_with_evidence": n_mods_ev,
        "module_coverage_frac": round(n_mods_ev / len(MODULE_IDS), 4),
        "missingness_note": note,
    }
