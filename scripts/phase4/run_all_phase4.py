#!/usr/bin/env python3
"""Phase 4 orchestrator — complementary evidence integration and prioritization.

Phase 4 has two distinct stages.

(1) EVIDENCE-LAYER ACQUISITION (historical, network-interactive)
    The published evidence tables were assembled using external resources
    accessed on 2026-07-19. The five external layers and internal evidence
    are supplied in tables/phase4/ as CSV files.

    This orchestrator does not reacquire those resources. External databases
    and enrichment services can change over time, so a later acquisition may
    not reproduce the published values. Acquisition methods, source details,
    access-date information, and layer handling are documented in
    docs/reproducibility/REPRODUCIBILITY_phase4.md.

    Saved acquisition pickle checkpoints are optional archival artifacts.
    They are not required inputs for the CSV-based integration workflow.

(2) INTEGRATION AND PRESENTATION (offline)
    Starting from the supplied evidence CSVs, this orchestrator runs:

      14  Integrated prioritization:
          modules 0.60 internal / 0.40 external;
          genes 0.45 proximity / 0.40 disease / 0.15 regulatory;
          min-max normalization and 50/50, 60/40, 70/30 sensitivity analysis.

      15  Five integration figures: P4-1 through P4-5.

    These steps use the saved CSV evidence and do not query external services.
    They write updated ranking tables, sensitivity results, and figures to
    the phase-specific output directories.

Usage
-----
    python scripts/phase4/run_all_phase4.py
    python scripts/phase4/run_all_phase4.py --dry-run

The orchestrator verifies the ten required evidence CSV files before
integration. It reports the availability of optional acquisition checkpoints
and prints the E1 null and E4 eligibility-gate outcomes for transparency.
It does not run the E1-E5 acquisition scripts.

Standard output and errors are captured in logs/phase4/run_all_phase4.log.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _phase4_config as cfg

ROOT = cfg.PROJECT_ROOT
LOGS_DIR = cfg.LOGS_DIR
TABLES_DIR = cfg.TABLES_DIR
CKPT_DIR = cfg.CHECKPOINTS_DIR
RUN_LOG = os.path.join(LOGS_DIR, "run_all_phase4.log")

# Evidence-layer artifacts that stage (2) depends on (verified, not recomputed).
REQUIRED_TABLES = [
    "internal_evidence_scores.csv",
    "asm_perturbation_module_scores.csv",
    "asm_network_module_scores.csv",
    "regulatory_module_scores.csv",
    "brain_expression_module_scores.csv",
    "disease_association_module_scores.csv",
    "consolidated_module_evidence_matrix.csv",
    "consolidated_gene_evidence_matrix.csv",
    "final_module_evidence_table.csv",
    "phase4_layer_provenance_coverage.csv",
]
# Stage (2): deterministic scripts, run in order.
STAGE2 = [
    ("14", "14_integrate_prioritize.py", "Integrated prioritization + sensitivity"),
    ("15", "15_phase4_figures.py", "Publication figures P4-1..P4-5"),
]


def _log(fh, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n"); fh.flush()


def verify_layers(fh):
    """Verify the saved CSV evidence required for offline integration."""
    missing = []

    for t in REQUIRED_TABLES:
        if not os.path.exists(os.path.join(TABLES_DIR, t)):
            missing.append(f"tables/phase4/{t}")

    if missing:
        _log(fh, "FATAL: required evidence tables are missing:")
        for m in missing:
            _log(fh, f"    - {m}")
        _log(fh, "Restore the published CSV evidence tables before integration.")
        sys.exit(2)

    optional_checkpoints = [
        "phase4_checkpoint1_perturbation.pkl",
        "phase4_checkpoint2_network.pkl",
        "phase4_checkpoint3_regulatory.pkl",
        "phase4_checkpoint4_brain.pkl",
        "phase4_checkpoint5_disease.pkl",
    ]
    present = sum(
        os.path.exists(os.path.join(CKPT_DIR, name))
        for name in optional_checkpoints
    )

    _log(fh, f"Evidence tables verified: {len(REQUIRED_TABLES)} required CSV files present.")
    _log(fh, f"Optional acquisition checkpoints present: {present}/{len(optional_checkpoints)}.")


def report_special_layers(fh):
    """Make the two non-standard layer handlings visible in the run log."""
    import csv
    e1 = os.path.join(TABLES_DIR, "asm_perturbation_module_scores.csv")
    try:
        with open(e1) as f:
            rows = list(csv.DictReader(f))
        ov = sum(int(float(r["genes_in_sig"])) for r in rows) if rows else 0
        _log(fh, f"E1 SMPD1 perturbation: total module-gene overlaps with KO signature = {ov} "
                 f"-> {'NULL soft-fail (zero weight)' if ov == 0 else 'nonzero (check weighting)'}")
    except Exception as e:
        _log(fh, f"E1 report skipped ({e})")
    e4 = os.path.join(TABLES_DIR, "brain_expression_module_scores.csv")
    try:
        with open(e4) as f:
            rows = list(csv.DictReader(f))
        _log(fh, f"E4 brain expression: {len(rows)} modules scored -> used as ELIGIBILITY GATE "
                 f"(non-discriminating positive control, not weighted).")
    except Exception as e:
        _log(fh, f"E4 report skipped ({e})")


def run_step(fh, tag, script, desc, dry):
    path = os.path.join(HERE, script)
    _log(fh, f"STEP {tag}: {desc}  ({script})")
    if dry:
        return
    if not os.path.exists(path):
        _log(fh, f"FATAL: {script} not found."); sys.exit(2)
    t0 = time.time()
    p = subprocess.run([sys.executable, path], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    fh.write(p.stdout); fh.flush()
    sys.stdout.write(p.stdout)
    if p.returncode != 0:
        _log(fh, f"FATAL: step {tag} exited {p.returncode}. Aborting."); sys.exit(p.returncode)
    _log(fh, f"STEP {tag} done in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg.ensure_dirs()
    with open(RUN_LOG, "a") as fh:
        _log(fh, "=" * 66)
        _log(fh, "Phase 4 orchestrator — evidence integration & prioritization")
        _log(fh, "Stage 1 (network-interactive layers) = verified, not recomputed.")
        verify_layers(fh)
        report_special_layers(fh)
        _log(fh, "Stage 2 (deterministic integration + figures):")
        for tag, script, desc in STAGE2:
            run_step(fh, tag, script, desc, args.dry_run)
        _log(fh, "Phase 4 pipeline complete." if not args.dry_run
                 else "[dry-run] plan printed; nothing executed.")


if __name__ == "__main__":
    main()
