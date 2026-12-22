#!/usr/bin/env python3
"""
Shared configuration for LSD insilico Phase 3
(NPC disease kinetics of conserved lysosomal microglial modules).

Holds ONLY literal constants and small helpers (no side effects) so every
Phase 3 script (07..12) can import it. Paths, QC parameters, canonical mouse
microglia markers, the disease-axis metadata, and change-point settings live
here so nothing is invented inline in the analysis scripts.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
RAW_NPC_DIR   = os.path.join(ROOT, "data", "raw", "npc")
METADATA_DIR  = os.path.join(ROOT, "data", "metadata")
TABLES_DIR    = os.path.join(ROOT, "tables")
FIGURES_DIR   = os.path.join(ROOT, "figures")
DOCS_DIR      = os.path.join(ROOT, "docs")
LOGS_DIR      = os.path.join(ROOT, "logs")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")

ORTHOLOG_MAP      = os.path.join(METADATA_DIR, "ortholog_map.csv")
NPC_MICROGLIA_CKPT = os.path.join(CHECKPOINT_DIR, "npc_microglia.h5ad")

# GSE221609 snRNA-seq (10x MTX triplet)
GSE221609_MTX      = os.path.join(RAW_NPC_DIR, "GSE221609_matrix.mtx.gz")
GSE221609_BARCODES = os.path.join(RAW_NPC_DIR, "GSE221609_barcodes.tsv.gz")
GSE221609_FEATURES = os.path.join(RAW_NPC_DIR, "GSE221609_features.tsv.gz")
GSE221609_SAMPLE_KEY = os.path.join(RAW_NPC_DIR, "GSE221609_sample_key.csv")

# GSE152158 bulk RNA-seq
GSE152158_CSV = os.path.join(RAW_NPC_DIR, "GSE152158_NormCountData.csv.gz")

# --------------------------------------------------------------------------
# QC parameters for GSE221609 snRNA-seq (single-nucleus; low ambient mito).
# Thresholds follow common published snRNA-seq practice (e.g. scanpy /
# Luecken & Theis 2019). We report the pre/post distributions so the choices
# are auditable; nuclei with high mito fraction or extreme counts are removed.
# --------------------------------------------------------------------------
MIN_GENES_PER_CELL  = 200      # drop near-empty barcodes
MIN_CELLS_PER_GENE  = 3        # drop genes seen in <3 nuclei
MAX_PCT_MT          = 5.0      # single-nucleus: mito reads should be low
MITO_PREFIX         = "mt-"    # mouse mitochondrial gene symbol prefix

# Normalization
TARGET_SUM = 1e4               # CP10k
N_TOP_HVG  = 2000
N_PCS      = 30
N_NEIGHBORS = 15
LEIDEN_RESOLUTION = 1.0
RANDOM_SEED = 0

# --------------------------------------------------------------------------
# Canonical mouse microglia markers (confirmatory annotation).
# Homeostatic core + pan-microglial identity genes. Microglia are annotated
# by published-marker expression, NOT de novo cluster identity alone.
# --------------------------------------------------------------------------
MICROGLIA_MARKERS = ["Cx3cr1", "P2ry12", "Tmem119", "Hexb",
                     "C1qa", "C1qb", "Csf1r"]

# Markers for the other major forebrain cell classes (to separate microglia
# from oligodendrocytes/OPCs/astrocytes/neurons/endothelia in this
# oligodendrocyte-focused dataset).
CELLTYPE_MARKERS = {
    "Microglia":        ["Cx3cr1", "P2ry12", "Tmem119", "Hexb", "C1qa", "C1qb", "Csf1r"],
    "Oligodendrocyte":  ["Plp1", "Mbp", "Mog", "Mag"],
    "OPC":              ["Pdgfra", "Cspg4", "Olig1", "Olig2"],
    "Astrocyte":        ["Aqp4", "Gfap", "Slc1a3", "Aldh1l1"],
    "Neuron":           ["Rbfox3", "Snap25", "Syt1", "Meg3"],
    "Endothelial":      ["Cldn5", "Pecam1", "Flt1"],
    "Ependymal":        ["Foxj1", "Ccdc153"],
}

# --------------------------------------------------------------------------
# GSE152158 bulk disease-course axis. Disease-course samples are named
# WT-{week}{rep} and NPC-{week}{rep} for week in {1,3,6,9} and rep in A-D.
# EXCLUDE the CSF1R-inhibitor arms (NPC-PLX{1-5}, NPC-Con{1-5}).
# --------------------------------------------------------------------------
BULK_WEEKS = [1, 3, 6, 9]
BULK_GENOTYPES = ["WT", "NPC"]
BULK_EXCLUDE_PATTERNS = ["PLX", "Con"]   # substrings marking the inhibitor arms

# --------------------------------------------------------------------------
# STRING MCL cluster names (carried from Phase 2; never collapsed).
# --------------------------------------------------------------------------
STRING_CLUSTER_NAMES = {
    1: "PKA activation in glucagon signalling",
    4: "Epidermal growth factor receptor signaling pathway",
    5: "Rho protein signal transduction",
    6: "Eukaryotic Translation Elongation",
    7: "Apoptosis",
    8: "Blood microparticle",
    9: "Response to unfolded protein",
    10: "Sphingolipid metabolism",
}

# --------------------------------------------------------------------------
# score_genes parity with Phase 2 (IDENTICAL control-gene strategy).
# --------------------------------------------------------------------------
SCORE_GENES_CTRL_SIZE = 50
SCORE_GENES_RANDOM_STATE = 0

# --------------------------------------------------------------------------
# Change-point / kinetics settings (step 10).
# ruptures PELT is PRIMARY; pwlf is SENSITIVITY only.
# --------------------------------------------------------------------------
RUPTURES_MODEL = "l2"          # piecewise-constant mean shift on the score track
RUPTURES_MIN_SIZE = 3
BOOTSTRAP_N = 1000             # bootstrap resamples for onset/peak CIs
BOOTSTRAP_CI = 95             # percent CI


def ensure_dirs():
    for d in (TABLES_DIR, FIGURES_DIR, DOCS_DIR, METADATA_DIR, LOGS_DIR, CHECKPOINT_DIR):
        os.makedirs(d, exist_ok=True)


def get_logger(name):
    """Console + file logger shared across Phase 3 scripts."""
    import logging
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(os.path.join(LOGS_DIR, f"{name}.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger
