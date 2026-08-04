# Main-figure code map

All files below use only the fully synthetic CSV inputs in `data/example/`. They are intended to make the analytical and plotting workflow reviewable. They must not be used to infer or replace the manuscript's results.

| Manuscript figure | Public script | Demonstrated panels |
| --- | --- | --- |
| Figure 1: cohort design and machine-learning framework | `scripts/figure_1_cohort_workflow.py` | aggregate cohort composition and the eight-step workflow |
| Figure 2: clinical CNSI-versus-non-CNSI panels | `scripts/figure_2_clinical_panels.py` | SHAP-ranked cumulative AUROC, five-model ROC/PR curves, CSF-inclusive versus blood-only comparison, external validation |
| Figure 3: plasma proteomic CNSI-versus-non-CNSI panels | `scripts/figure_3_proteomic_panels.py` | volcano plot, pathway summary, three-panel ROC/PR comparison, confusion matrices and validation |
| Figure 4: CNSI-versus-peripheral-infection panels | `scripts/figure_4_pi_signatures.py` | volcano plot, comparison overlap, pathway summary, cumulative selection, 16- versus 28-feature models |
| Figure 5: six-class etiological model | `scripts/figure_5_multiclass.py` | feature heat map, cumulative macro-AUROC, internal/external one-versus-rest ROC curves and confusion matrices |

## Example-data boundary

`figure1_cohort_counts.csv` contains only manuscript-level aggregate counts. `figure_demo_binary.csv`, `figure_demo_multiclass.csv`, and `figure_demo_enrichment.csv` are simulated data generated from a fixed random seed. They do not contain patient records, sample IDs, measured protein values, clinical values, trained model objects, or manuscript performance results.
