# Analysis Phases and Scientific Scope

## Project overview

This repository contains a multi-phase systems-biology workflow for prioritizing lysosomal and microglial candidate biomarkers relevant to Niemann–Pick disease (NPD). The phases combine historical candidate identification, human microglial atlas analysis, disease-associated trajectory analysis, and complementary evidence integration.

The phases have different levels of automation and different data requirements. Their presence in one repository should not be interpreted as evidence that every phase has been independently reproduced from a clean environment.

## Phase 1 — Historical candidate identification

Phase 1 contains the historical, manually executed workflow used to assemble and characterize candidate genes from the Brain Lysosome Atlas and lysosomal storage disorder literature. It includes candidate mapping, palmitoylation prediction, protein-interaction and spatiotemporal analyses, and stable/dynamic gene classification.

This phase is retained as historical provenance. Its scripts were originally run manually, with inputs and outputs placed in working directories by the researcher. It is not presented as a fully automated, clean-environment workflow. Some scripts depend on manually supplied input files and local execution assumptions.

## Phase 2 — Human microglial atlas analysis

Phase 2 uses HuMicAtlas v2.0.0 to examine candidate-gene representation and expression in human microglial populations.

The published atlas object used in this workflow contains 90,716 cells and 3,000 highly variable genes (HVGs). Of the 109 candidate genes evaluated, 41 were retained in the published HVG feature set and 68 were filtered out. Filtering from the HVG set must not be interpreted as biological absence or lack of expression in the underlying data.

The workflow includes environment and input inspection, expression analysis, state assignment, module conservation, and figure generation. Candidate-presence assessment is a prerequisite and is not called by the main Phase 2 orchestrator.

The large HuMicAtlas object and derived AnnData checkpoints are not distributed in this repository.

## Phase 3 — Disease-associated trajectory and module analysis

Phase 3 combines microglial disease-associated data with module-level analyses, including pseudotime-related analysis, bulk time-course analysis, module kinetics, and stability/remodelling assessment.

The workflow includes NPC-associated mouse data. Therefore, Phase 3 must not be described as exclusively human analysis. Human atlas analysis in Phase 2 and disease-associated analysis in Phase 3 have distinct evidential roles.

The Phase 3 QC gate selected `bulk_realtime` as the primary disease axis. The diffusion-pseudotime axis passed structural checks but failed the biological relevance criteria (DPT–DAM Spearman rho = 0.069; genotype-shift p = 1.00). The bulk time-course axis passed its specified timepoint and DAM–week association criteria (Spearman rho = 0.746).

Module onset was estimated using PELT change-point detection on the disease-deviation signal. An onset was recorded when PELT returned a breakpoint; otherwise, onset was recorded as missing. Bootstrap resampling within genotype–week groups generated percentile confidence intervals. The reported bootstrap onset fraction is the proportion of resamples returning an estimable onset, not a statistical significance probability or an independent remodelling threshold. Four modules (M1, M4, M6 and M7) had estimable onset values. All six pairwise onset confidence-interval comparisons overlapped; therefore, the analysis does not establish a statistically distinguishable activation sequence.

## Phase 4 — Complementary evidence integration and prioritization

Phase 4 integrates internal discovery evidence with five external evidence layers:

1. SMPD1 perturbation evidence.
2. ASM-associated network evidence.
3. Regulatory evidence.
4. Brain-expression evidence.
5. Disease-association evidence.

The integration workflow consumes prepared evidence tables and produces consolidated gene- and module-level evidence, prioritization outputs, sensitivity analyses, and figures. The main orchestrator is designed for offline integration of these prepared tables; the separate acquisition scripts retrieve external evidence and may depend on changing external resources.

The external evidence layers are complementary dimensions of support, not necessarily statistically independent or orthogonal measurements. In particular, the ASM network score combines STRING, Reactome, and KEGG-derived information and should be interpreted as a composite functional-proximity measure, not as proof of direct physical binding.

## Interpretation and reproducibility boundaries

- The 68 candidate genes not retained in the HuMicAtlas HVG feature set are classified as HVG-filtered, not biologically absent.
- Phase 1 is historical and manually executed; it is not represented as a fully automated pipeline.
- Phase 3 includes mouse NPC data and should not be described as exclusively human.
- Phase 4 integration depends on prepared input tables; external acquisition is a separate process.
- External databases and services can change, so later acquisition runs may not reproduce the exact published evidence.
- Figures and tables in this repository are retained outputs. Their presence does not imply that all outputs have been regenerated successfully from a clean installation.
- Scientific interpretation should follow the documented methods, input provenance, QC results, and limitations rather than figure labels alone.
