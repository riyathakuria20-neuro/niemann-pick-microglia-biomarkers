# A Human Microglia-Centric Lysosomal Systems Biology Framework for Biomarker Prioritization in Niemann–Pick Disease

## Overview

This repository contains the analysis scripts, processed result tables, figures, and supporting materials for a systems biology framework designed to prioritize lysosomal modules and candidate biomarkers relevant to Niemann–Pick disease (NPD).

The framework combines lysosomal protein curation, human microglial expression analysis, disease-associated temporal analysis, and complementary evidence integration.

The repository is organized into four analysis phases. The scripts and outputs are provided to support inspection, methodological transparency, and further reproducibility work.

## Repository organization

```text
.
├── data/metadata/
├── docs/
│   ├── audit/
│   ├── methods/
│   └── reproducibility/
├── figures/phase1/
├── figures/phase2/
├── figures/phase3/
├── figures/phase4/
├── scripts/phase1_historical/
├── scripts/phase2/
├── scripts/phase3/
├── scripts/phase4/
├── tables/phase1/
├── tables/phase2/
├── tables/phase3/
├── tables/phase4/
└── requirements.txt
```

## Analysis phases

### Phase 1 — Historical lysosomal candidate identification

This phase contains historical scripts used for:
- Brain lysosome and lysosomal storage disorder protein overlap.
- Palmitoylation prediction.
- Protein interaction candidate mapping.
- Spatiotemporal expression assessment.
- Stable and dynamic gene classification.

The Phase 1 scripts represent a historically executed, manually organized workflow. They are retained for provenance and transparency and should not be interpreted as a fully automated, clean-environment pipeline.

### Phase 2 — Human microglial expression and module analysis

Phase 2 uses the HuMicAtlas human microglia resource to examine candidate-gene expression, gene states, and lysosomal module conservation.

The HuMicAtlas object used in the analysis contains 90,716 cells and 3,000 highly variable genes. The candidate universe comprised 109 genes. Of these, 41 were retained in the published highly variable gene matrix; the remaining 68 were filtered out of that matrix. Their absence from the published HVG matrix should not be interpreted as biological absence.

The large HuMicAtlas checkpoint is not included in this repository. Phase 2 execution therefore requires the corresponding validated input checkpoint or reconstruction of that input using the documented source data and preparation procedure.

### Phase 3 — NPC-associated temporal and module-remodelling analysis

Phase 3 contains scripts for NPC data preparation, quality control, trajectory-related analysis, module projection, temporal kinetics, and stability/remodelling assessment.

This phase includes NPC-related mouse data. It should therefore not be described as an exclusively human-data analysis.

The saved tables and figures are included for inspection. The complete Phase 3 workflow has not yet been independently validated in a fresh environment.

### Phase 4 — Complementary evidence integration and prioritization

Phase 4 integrates internal module evidence with complementary external evidence layers.

The external evidence layers include:
- SMPD1 perturbation evidence.
- Functional/network evidence from STRING, Reactome, and KEGG.
- Regulatory evidence.
- Brain expression evidence.
- Disease-association evidence.

The supplied evidence CSV files support offline integration and prioritization. The main integration workflow does not need to reacquire external resources when these CSV files are present.

External acquisition scripts are provided separately. Their results may differ on later execution because external databases and enrichment services change over time. The published evidence was assembled using external resources accessed on 2026-07-19.

Recovered execution fragments were reviewed during repository preparation but are not distributed here. Some depend on machine-specific workspace paths or unavailable execution-host APIs.

## Installation

The pinned package versions in `requirements.txt` reflect the working local environment used during repository preparation.

A Python 3.12 environment was used for the current dependency inspection.

Create and activate a virtual environment, then install the listed packages:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file has been checked against the current working environment. A fresh installation and complete end-to-end execution have not yet been verified.

## Workflow entry points

The following scripts are the principal orchestration entry points:

| Phase | Command |
|---|---|
| Phase 2 | `python scripts/phase2/06_run_all.py` |
| Phase 3 | `python scripts/phase3/run_all_phase3.py` |
| Phase 4 | `python scripts/phase4/run_all_phase4.py` |

These commands describe the intended entry points; they are not a guarantee of successful execution from a fresh clone.

### Input requirements and limitations

- **Phase 1:** Historical scripts may require manually supplied input files and local preparation steps.
- **Phase 2:** Requires the validated HuMicAtlas checkpoint or reconstruction of the required input object.
- **Phase 3:** Requires the relevant NPC and bulk-expression input data. Large intermediate AnnData files are not included.
- **Phase 4:** The offline integration workflow requires ten evidence CSV input files in `tables/phase4/`. External acquisition is a separate workflow.

Large source datasets and intermediate checkpoints are not distributed in this repository. Consult the relevant dataset publications and accessions when reconstructing the analyses.

## Data availability

This repository distributes selected analysis scripts, processed result tables, and figures. It does not include the full HuMicAtlas object, large NPC AnnData checkpoints, or all original source datasets.

Users seeking to reproduce the analyses should obtain the original datasets from their respective repositories and publications and prepare the required inputs described by the relevant phase.

## Citation

If you use this repository, please cite the associated manuscript once its publication details are available:

**A Human Microglia-Centric Lysosomal Systems Biology Framework for Biomarker Prioritization in Niemann–Pick Disease.**

Publication and DOI details will be added when available.

## License and reuse

No repository-wide license has currently been assigned. Until licensing and third-party dataset or software reuse conditions are reviewed, do not assume that the code, figures, or data files are licensed for redistribution or reuse.
