# AlphaHubPerturber

AlphaHubPerturber evaluates experimentally nominated synergistic regulatory
hubs with the local AlphaGenome `all_folds` checkpoint. It assigns a predicted
target gene, identifies sequence-dependent regulatory units, tests all
combinations of confirmed enhancer members, and reports Scaffold, Flexible,
null-sensitive, or inconclusive model support.

This is **in-silico AlphaGenome evidence**, not independent experimental
validation. A perturbation is an in-place, dinucleotide-preserving shuffle—not
a deletion or a literal CRISPRi experiment.

## Repository

```text
AlphaHubPerturber/
├── README.md, LICENSE, environment.yml, config.cluster.example.yaml
├── pipeline.py                 # export, single-hub, and cohort orchestration
├── run_and_plot.py             # recommended full run + automatic figures
├── 00_export_hubs.R            # RData/GRanges -> auditable TSV inventory
├── 01_candidate_genes.py       # enumerate TSS candidates
├── 02_assign_target.py         # target assignment
├── 03_screen_tiles.py          # naive/sensitized 1-kb screen
├── 04_refine_units.py          # gradient proposals + shuffle confirmation
├── 05_run_stage_a.py           # complete perturbation lattice
├── 06_analyze.py               # dual-null and contact analysis
├── model.py, alphagenome_remat.py
├── hubio.py, perturb.py, dinuc.py, designs.py, epistasis.py
└── figure_scripts/             # generic, CPU-only result plotting
```

Generated data live beneath the configured `run.out_dir` and are ignored by
Git.

## Cluster setup

The supplied configuration already points to the shared GRCh38.p13 FASTA,
GENCODE v46 GTF, and AlphaGenome checkpoint under `/storage2`.

```bash
cd /home/wg-cpeng/AlphaHubPerturber
cp config.cluster.example.yaml config.yaml
```

The current cluster Python is:

```bash
PYTHON=/storage2/fs1/syidan/Active/conda_cody/envs/hi-scooby/bin/python
```

Alternatively, create the pinned environment:

```bash
conda env create -f environment.yml
conda activate hub-perturb
PYTHON=python
```

Only configuration should need editing. In particular:

- change `data.annotation_rdata` for another compatible hub dataset;
- change `run.out_dir` to keep datasets or analyses separate;
- set `genome.atac_bed` only when an optional ATAC comparison is wanted;
- do not alter assembly, coordinate, model, or final-replication settings
  without intentionally defining a different protocol.

Git identity is recorded when available. A non-Git directory or an uncommitted
checkout emits a provenance warning but does not block a run.

## Input hub dataset

`data.annotation_rdata` must name an RData file containing a GRanges object
called `enhancer_synergy_binsets_annotated`. Each row represents one hub member.
The exporter retains rows whose `category` is `Synergistic`.

Required metadata columns are:

```text
chid
bid
name
cardinality
confidence
category
fdr_Human_GM12878_porechip_rep1
est_Human_GM12878_porechip_rep1
fdr_Human_GM12878_porechip_rep2
est_Human_GM12878_porechip_rep2
```

The assembly is declared in configuration because it is not stored in the
original RData. Input GRanges coordinates are converted once from 1-based
inclusive to hg38 0-based half-open coordinates. Dataset size is not fixed:
the runner derives hub and member counts from the validated export.

## Run the pipeline

Export the configured dataset once:

```bash
"$PYTHON" pipeline.py export --config config.yaml
```

Run one chosen hub and automatically generate figures:

```bash
"$PYTHON" run_and_plot.py --config config.yaml --chid chr20_23
```

Resume an interrupted run:

```bash
"$PYTHON" run_and_plot.py --config config.yaml --chid chr20_23 --resume
```

The pipeline requires one visible, idle H100 before each GPU stage and applies
`XLA_CLIENT_MEM_FRACTION=0.90` for the supported run.

### Other supported commands

Run only through the biological gates in Stage 04:

```bash
"$PYTHON" pipeline.py run --config config.yaml --chid <chid> --gates-only
```

Classify every exported hub through Stage 04:

```bash
"$PYTHON" pipeline.py cohort --config config.yaml
"$PYTHON" pipeline.py cohort --config config.yaml --resume
"$PYTHON" pipeline.py cohort --config config.yaml --resume --retry-indeterminate
```

The cohort denominator and structural/model queue sizes are computed from the
current export; they are not tied to the original dataset.

## Outputs

A full successful hub run writes its scientific artifacts to:

```text
<run.out_dir>/<chid>/
```

Important artifacts include `target.json`, `tiles.tsv`, `units.tsv`,
`controls.json`, the raw/log/linear Stage A JSON files,
`stage_a_contact.json`, `pilot_summary.json`, and `stage_a_figure.png`.

`run_and_plot.py` additionally creates:

```text
<run.out_dir>/<chid>/figures/
├── target.png
├── tile_screen.png
├── units.png
├── controls.png
├── lattice.png
├── conclusion.png
└── labeled_contact.png
```

Figures are generated only for a validated full run with status `complete`.
Structural or biological stops remain valid outcomes but do not have the full
lattice artifacts needed for these figures.

`run_summary.json` is the authoritative per-hub status:

- `complete`: Stages 01–06 and their artifact contracts passed;
- `gate_passed`: a gates-only run passed through Stage 04;
- `not_analyzable`: the hub is incompatible with the supported design;
- `biological_stop`: AlphaGenome did not clear a required biological gate;
- `indeterminate` or `error`: technical review or rerun is required;
- `interrupted`: resume from the first uncommitted stage.

Contact-map changes are secondary evidence and never determine the
Scaffold/Flexible verdict.

## Interpretation limits

- Reference assembly and alleles are hg38; phased or allele-specific analyses
  are not included.
- RNA and TF-track interpretation is GM12878-specific, but it remains a model
  prediction.
- `all_folds` is one released distilled checkpoint, not independent fold
  replication.
- TF labels indicate an AlphaGenome TF-track decrease, not measured binding.
- Native contact values are predicted contact-map signal, not calibrated Hi-C
  counts.
- A biological stop means this model/protocol did not support progression; it
  does not prove that a locus lacks regulatory activity.

## License and external resources

Repository code is released under the [MIT License](LICENSE). The license does
not cover AlphaGenome software or weights, reference genomes, GENCODE
annotations, or user-supplied experimental datasets; those remain governed by
their respective terms.
