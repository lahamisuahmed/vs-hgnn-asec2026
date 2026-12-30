# VS-HGNN: vulnerability-specific attention over typed contract graphs (ASEC 2026)

Code and evaluation outputs for

> H. L. Ahmed, N. I. Mahmud, M. A. Suleiman, S. Y. Ibrahim. *VS-HGNN: Vulnerability-Specific Attention over Typed
> Contract Graphs for Leakage-Controlled Smart Contract Vulnerability Detection.* 7th International Electronic
> Conference on Applied Sciences (ASEC 2026), 14 to 16 December 2026. Abstract: https://sciforum.net/paper/38861.
> Proceeding paper submitted to *Engineering Proceedings*.

VS-HGNN compiles each Solidity contract to a typed semantic graph (6 node types, 13 edge relations), encodes it with a
relational graph convolutional network and pools it through one attention module per DASP-10 class. On a held-out
test split of 4,293 SmartBugs-Wild contracts it reaches a macro-F1 of 0.864 (95% CI 0.849 to 0.877); on the 142
human-labelled contracts of SmartBugs-Curated it scores 0.367, against 0.320 for Slither and 0.382 for Mythril.

## Contents

| Path | What |
|---|---|
| `code/` | the `vsagnn` package (model class `VSHGNN`), the configurations of the runs below and the tests, as of the commit that produced the paper's evaluation file |
| `code/data/frozen_splits/` | the contract identifiers of the corpus and of the four random splits (seeds 42, 1, 2, 3) |
| `results/numbers_asec.json` | every number in the paper, extracted from the run reports below |
| `results/runs/` | the run reports behind those numbers: metrics, bootstrap intervals, paired comparisons, thresholds, training histories and logs (prediction dumps and checkpoints are not included) |
| `paper/` | `make_asec_proceedings.py`, which builds the paper's text, tables and figures from `results/numbers_asec.json` |

## Runs

| Folder in `results/runs/` | Used for |
|---|---|
| `wild_cpu_seed42_continued` | reference model (seed 42, 40 epochs): test split, baselines, SmartBugs-Curated, SolidiFI (Tables 1 and 3, Figure 2a) |
| `wild_cpu_ablation_shared_seed42` | shared-attention variant on the reference split |
| `wild_seed1`, `wild_seed2`, `wild_seed3`, `seed_summary.json` | the three repeated splits (Table 2) |
| `abl_shared_seed1` to `3`, `colab_seed1_shared_attention` to `3` | shared-attention variant on seeds 1 to 3, run 1 (Apple-silicon GPU) and run 2 (NVIDIA GPU) |
| `colab_seed1_vshgnn` to `3` | VS-HGNN retrained on the NVIDIA GPU (variation between runs) |
| `abl_meanpool_matched_seed42`, `1` to `3` | mean-pooling variant with the two-layer class heads of VS-HGNN |
| `wild_cpu_seed42_e11/baselines` | Slither 0.11.6 and Mythril 0.24.8 on SmartBugs-Curated, with their per-contract findings |
| `solidifi_seed42` | the same architecture trained on SolidiFI only (Section 3.4, Figure 2b) |

## Data

The contracts are not redistributed here. Sources: SmartBugs-Wild (https://github.com/smartbugs/smartbugs-wild),
SmartBugs-Results (https://github.com/smartbugs/smartbugs-results), SmartBugs-Curated
(https://github.com/smartbugs/smartbugs-curated) and the SolidiFI benchmark
(https://github.com/DependableSystemsLab/SolidiFI-benchmark).

Labels: a class is positive when at least two tools report it (three for arithmetic), negative when none does, and
masked otherwise; masked labels are excluded from the loss and the metrics. Duplicates are removed while the corpus
is built: a contract is skipped when it is byte-identical to one already kept, or identical after comments,
pragma and import lines, letter case and white space are removed; wild contracts identical in that form to a
SmartBugs-Curated contract are removed as well (`code/src/vsagnn/data/wild.py`).

## Reproducing

```bash
cd code
pip install -r requirements-lock.txt && pip install -e .
pytest
```

Each contract is compiled with the solc version its pragma selects (through py-solc-x). The pipeline, with
`vsagnn-<name> --help` for the flags of each step:

1. Corpus: `python -m vsagnn.data.wild --results <smartbugs-results> --contracts <smartbugs-wild>`, and
   `vsagnn-fetch --datasets smartbugs solidifi` for SmartBugs-Curated and SolidiFI.
2. Graphs and split: `vsagnn-prepare --config configs/wild_seed42c.yaml` (uses the frozen split in `data/frozen_splits/`).
3. Training: `vsagnn-train --config configs/wild_seed42c.yaml`; the variants are selected with
   `--model-variant {vshgnn, shared_attention, base_gnn_matched}` (configurations in `configs/`).
4. Evaluation: `vsagnn-eval --checkpoint <best.pt> --config <config>` (add `--test-dataset smartbugs` for
   SmartBugs-Curated), `vsagnn-bootstrap` for intervals and paired comparisons, `vsagnn-slither` and
   `vsagnn-mythril` for the static analysers.

Every comparison is paired: both methods are scored on the same 2,000 contract-level bootstrap resamples.

To rebuild the paper from the stored numbers, download `engproc-template.dot` from the Engineering Proceedings
instructions for authors (https://www.mdpi.com/journal/engproc/instructions) and run

```bash
pip install python-docx matplotlib
python paper/make_asec_proceedings.py --template engproc-template.dot --out build
```

## License

MIT (see `LICENSE`). If you use this code or these results, please cite the paper (`CITATION.cff`).
