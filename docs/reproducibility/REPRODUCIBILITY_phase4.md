# Phase 4 Reproducibility Guide

## 1. Scope

Phase 4 integrates internal discovery evidence with five external evidence layers to prioritize modules and genes relevant to the lysosomal systems-biology framework.

The workflow has two distinct stages:

1. Historical evidence acquisition from external resources.
2. Offline integration, prioritization, sensitivity analysis, and figure generation from prepared CSV evidence.

The main orchestrator executes stage 2 only. It does not rerun the five external acquisition scripts.

## 2. Repository entry points

The Phase 4 scripts are located in `scripts/phase4/`.

| Script | Role |
|---|---|
| `_phase4_config.py` | Central paths, module definitions, identifiers, and constants |
| `run_all_phase4.py` | Verifies inputs and orchestrates offline integration |
| `14_integrate_prioritize.py` | Calculates module and gene scores, rankings, and weighting sensitivity |
| `15_phase4_figures.py` | Generates figures P4-1 through P4-5 |
| `16_acquire_E1_perturbation.py` | Acquires SMPD1 perturbation evidence |
| `17_acquire_E2_network.py` | Acquires ASM-associated network evidence |
| `18_acquire_E3_regulatory.py` | Acquires regulatory evidence |
| `19_acquire_E4_brain.py` | Acquires brain-expression evidence |
| `20_acquire_E5_disease.py` | Acquires disease-association evidence |

The acquisition scripts are separate from the offline integration orchestrator.

## 3. Historical evidence acquisition

The supplied evidence tables were assembled using external resources accessed on 2026-07-19.

The five external layers are:

- E1: SMPD1 perturbation evidence.
- E2: ASM-associated functional network evidence.
- E3: Regulatory evidence.
- E4: Brain-expression evidence.
- E5: Disease-association evidence.

The acquisition scripts use external databases and services. Their results may change with database updates, API changes, service availability, and changes in enrichment resources. Running them at a later date is not guaranteed to reproduce the supplied evidence tables.

The configuration defines an access date dynamically using the execution date. This runtime date should not be interpreted as the historical access date of the supplied evidence.

The supplied CSV evidence is the input to the published offline integration workflow. Optional acquisition pickle checkpoints are archival artifacts and are not required by the orchestrator.

## 4. Required input tables

The orchestrator checks for the following ten files in `tables/phase4/`:

1. `internal_evidence_scores.csv`
2. `asm_perturbation_module_scores.csv`
3. `asm_network_module_scores.csv`
4. `regulatory_module_scores.csv`
5. `brain_expression_module_scores.csv`
6. `disease_association_module_scores.csv`
7. `consolidated_module_evidence_matrix.csv`
8. `consolidated_gene_evidence_matrix.csv`
9. `final_module_evidence_table.csv`
10. `phase4_layer_provenance_coverage.csv`

The repository also contains supporting gene-level, mapping, provenance, and ranking tables. The ten files above are the explicit required-file list in `run_all_phase4.py`.

## 5. Module scoring

The integration script uses min–max normalization for the component evidence measures.

### 5.1 Internal block

The internal block is the mean of three normalized components:

- A1: human coherence in the top state.
- A2: NPC peak absolute deviation multiplied by bootstrap support, followed by min–max normalization.
- A3: dynamic-gene ratio.

A3 is the fraction of dynamic genes within a module:

`n_dynamic / n_genes`

### 5.2 External block

The external block combines three normalized evidence layers:

- E2 network evidence, weight 1.0.
- E3 regulatory evidence, weight 0.5.
- E5 disease evidence, weight 1.0.

E4 brain expression is used as an eligibility gate and is not included as a weighted component. The implementation sets the gate to pass when `E4_brain >= 0.5`.

E1 perturbation evidence is treated as a null soft-fail with zero weight under the supplied scoring framework.

### 5.3 Combined module score

The default module score is:

`ModuleScore = 0.60 * InternalBlock + 0.40 * ExternalBlock`

The eight module identifiers are 1, 4, 5, 6, 7, 8, 9, and 10.

## 6. Gene scoring

The gene score combines three min–max-normalized components:

- Proximity: weight 0.45.
- Disease association: weight 0.40.
- Regulatory evidence: weight 0.15.

The raw proximity measure combines the STRING SMPD1 score, Reactome shared-pathway count, and KEGG shared-specific-pathway count as implemented in script 14.

The network-derived measure is a composite functional-proximity score. It should not be interpreted as proof of direct physical binding.

## 7. Weighting sensitivity

The integration script evaluates three internal-to-external module weighting schemes:

- 50/50.
- 60/40.
- 70/30.

It calculates module ranks and tiers for each scheme, identifies modules whose tiers change, and calculates pairwise Spearman correlations between scheme scores.

The 0.81–0.95 values displayed in P4-4 are Spearman correlation coefficients, not p-values.

## 8. Execution

From the repository root, create and activate a Python environment and install the pinned dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/phase4/run_all_phase4.py --dry-run

python scripts/phase4/run_all_phase4.py
```

## 9. Expected generated outputs

Script 14 writes the module ranking, gene ranking, and weighting sensitivity CSV files in `tables/phase4/`, plus `checkpoints/phase4/phase4_prioritization.pkl`.

Script 15 generates PNG and PDF versions of P4-1 through P4-5 in `figures/phase4/`. P4-3 displays the top 15 genes.

## 10. Interpretation notes

- E1 zero overlap is a null result under the specified comparison, not proof of no biological effect.
- E4 is an eligibility gate, not a weighted score component.
- E2 is a composite functional-proximity measure, not proof of direct physical binding.
- External evidence layers are complementary and should not automatically be assumed statistically independent.
- A large NPC deviation does not necessarily meet the bootstrap-supported remodelling criterion.
- Overlapping onset confidence intervals do not establish sequential module activation.
- P4-4 values are Spearman correlation coefficients, not p-values.

## 11. Reproducibility status

The Phase 4 offline workflow was successfully executed during repository preparation in the existing Python 3.12.16 environment. The dry-run confirmed all ten required CSV inputs. The full run completed scripts 14 and 15, generated ranking and sensitivity outputs, saved the prioritization checkpoint, and regenerated P4-1 through P4-5.

The output dimensions were module ranking 8 x 15, gene ranking 41 x 11, and sensitivity table 8 x 12. Spearman correlations between weighting schemes were 0.929, 0.810, and 0.952. M6 and M10 changed tiers.

This was not a clean-environment installation test or an independent reconstruction of historical external evidence acquisition. Acquisition scripts 16–20 were not rerun. Optional acquisition checkpoints and large AnnData objects are not included in the public release.

External evidence acquisition is time-dependent. Historical reconstruction requires attention to source databases, access dates, query definitions, and service versions recorded in provenance tables and acquisition methods.
