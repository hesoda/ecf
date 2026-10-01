# Scaling the Computation of Optimal Subset Repairs via Linear-Size ILP Formulation

This repository contains the implementation and experiment scripts for the manuscript:

> **Scaling the Computation of Optimal Subset Repairs via Linear-Size ILP Formulation**  
> Lin Yuan, Xiaoxiao Xie, Pengyu Chen, Dongjing Miao, Dahua Lin, and Ge Sheng

The paper studies weighted optimal subset repair (OSR) under functional dependencies (FDs). The repository implements:

- **ECF**, an exact equivalence-class formulation that avoids materializing all conflicting tuple pairs;
- **TrimRound**, an approximation algorithm derived from the ECF LP relaxation;
- tuple-level exact and approximation baselines used in the experiments;
- reproducible data-generation and experiment-running utilities.

The current manuscript is available as [`main-submission.pdf`](main-submission.pdf).

## Project Structure

- `src/`: source code for data loading, FD processing, exact formulations, LP-based approximation, rounding, and baselines.
  - `driver.py`: main command-line entry point.
  - `exact.py`: pairwise ILP and ECF-based exact formulations.
  - `approx.py`: TE-LP, TrimRound, and related LP routines.
  - `table.py`: relation representation and tuple-weight handling.
  - `functional_dependency.py`: FD parsing and data structures.
  - `vertex_cover_approx.py`: L2VC baseline.
  - `solver_diagnostics.py`: model-size, runtime, and memory diagnostics.
- `data/`: experiment inputs.
  - `input_data_acs/`: ACS inputs with chain and non-chain FD sets.
  - `input_data_compas/`: COMPAS inputs with chain and non-chain FD sets.
  - synthetic inputs can be generated with `script/generate_synthetic.py`; see [Preparing the IPUMS Inputs](#preparing-the-ipums-inputs) for instructions on obtaining and preparing the IPUMS data.
- `script/`: experiment and data-preparation utilities.
  - `run_experiments.sh`: unified entry point for Experiments 1--4.
  - `generate_synthetic.py`: controlled synthetic generator for Experiment 4.
  - `prepare_ipums.py`: prepares the IPUMS workloads from a user-provided extract.
  - `kamis_weighted_osr.py`: adapter for the KaMIS exact weighted baseline.
  - `summarize_exp4.py`: collects Experiment 4 outputs into a CSV file.
- `external/KaMIS/`: KaMIS v3.2 as a pinned Git submodule.
- `result/`: generated experiment outputs. The directory is empty in a fresh checkout.
- `requirements.txt`: pinned Python dependencies.
- `LICENSE`: MIT License for software authored for this repository.
- `THIRD_PARTY.md`: versions and licenses of third-party components.
- `main-submission.pdf`: the paper manuscript.

## Python Package Requirements

The experiments use Python 3.11 and the following package versions:

```text
gurobipy==10.0.3
networkx==3.1
numpy==1.24.3
pandas==1.5.3
scipy==1.10.1
tqdm==4.65.0
```

Gurobi is used to solve the ILP and LP models. A valid Gurobi license is required. Large experiment instances require a full license; the size-limited license bundled with some installations is insufficient. Gurobi provides academic licenses separately from its Python package.

## Installation

Clone the repository together with its KaMIS submodules:

```bash
git clone --recurse-submodules git@github.com:hesoda/ecf.git
cd ecf
```

If the repository was cloned without `--recurse-submodules`, initialize the third-party code with:

```bash
git submodule update --init --recursive
```

Create a Python 3.11 environment and install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Confirm that the main program is available:

```bash
python src/driver.py --help
```

To include the KaMIS baseline, compile its pinned source tree:

```bash
cd external/KaMIS
./compile_withcmake.sh
cd ../..
```

The experiment runner expects the following executables after compilation:

```text
external/KaMIS/deploy/graphchecker
external/KaMIS/deploy/weighted_branch_reduce
```

## Example Usage

The general invocation of the main program is:

```bash
python src/driver.py \
  --input_dir <input-directory>/ \
  --result_dir <output-directory>/ \
  --relation <relation.csv> \
  --fdset <fdset.txt> \
  --rc <representative-constraint.txt> \
  --solvers <comma-separated-solver-names> \
  --weight_mode <unit|uniform|zipf_mild|zipf_heavy> \
  --weight_seed 42 \
  --strict_sanity
```

### Example: ACS with a non-chain FD set

The following command repairs the 4,000-row ACS instance with 5% noise. It runs ECF with lossless tuple folding and TrimRound with folding under reproducible uniform integer weights.

```bash
mkdir -p result/example

python src/driver.py \
  --input_dir data/input_data_acs/non_chain_FD/ \
  --result_dir result/example/ \
  --relation 4000_0.05_dirty.csv \
  --fdset non_chain_fdset.txt \
  --rc NATIVITY_rc.txt \
  --solvers equiv_class_ilp_agg,cc_lp_agg \
  --weight_mode uniform \
  --weight_seed 42 \
  --seed 42 \
  --strict_sanity \
  --disable_rc
```

The program prints solver progress and resource diagnostics to the terminal. For each selected solver, it writes a result file under `result/example/`. Important fields include:

```text
Overall Time cost(in secs.)
Solver
Total Tuple Weight
Retained Tuple Weight
Weighted Deletion Cost
Size of selected subset repair
FD Consistent
```

Gurobi model diagnostics, including variable, constraint, and nonzero counts, are emitted in the execution log. `--strict_sanity` terminates a run if the returned subset violates an FD.

## Solver Names

The following names can be passed to `--solvers` or selected through the experiment runner:

| Name in the paper | Solver name |
|---|---|
| ECF without folding | `equiv_class_ilp` |
| ECF with folding | `equiv_class_ilp_agg` |
| Pairwise ILP | `ilp_baseline` |
| Pairwise ILP with folding | `ilp_baseline_agg` |
| TrimRound without folding | `cc_lp` |
| TrimRound with folding | `cc_lp_agg` |
| TE-LP | `te_lp` |
| L2VC | `vc_approx_baseline` |
| KaMIS | `kamis` |
| KaMIS with folding | `kamis_agg` |

The KaMIS names are handled by `script/run_experiments.sh` through `script/kamis_weighted_osr.py`; they are not direct `src/driver.py` solver names.

## Reproducing the Paper Experiments

The unified runner executes every solver/configuration in a fresh process and records its status in:

```text
result/reproduction/run_status.tsv
```

Run a single experiment or the complete matrix with:

```bash
bash script/run_experiments.sh 1
bash script/run_experiments.sh 2
bash script/run_experiments.sh 3
bash script/run_experiments.sh 4
bash script/run_experiments.sh all
```

The experiments correspond to the current manuscript as follows:

1. **End-to-End Scalability:** IPUMS scalability and solution quality on IPUMS, ACS, and COMPAS.
2. **Model Size Comparison:** generated model sizes on IPUMS, ACS, and COMPAS.
3. **Ablation Study:** ECF and pairwise ILP on IPUMS, with and without lossless tuple folding.
4. **Sensitivity Analysis:** controlled synthetic sweeps over FD count, weight skew, NDV ratio, and noise rate.

Experiment 4 is self-contained: if its generated inputs are absent, the runner invokes `script/generate_synthetic.py` automatically. Experiments 1--3 require the separately obtained IPUMS extract described below.

After preparing the required IPUMS and synthetic inputs, inspect the complete set of planned commands without starting any solver with:

```bash
bash script/run_experiments.sh all --dry-run
```

Before IPUMS is available, a packaged-data-only dry run can be inspected with:

```bash
ALLOW_PARTIAL=1 bash script/run_experiments.sh 2 --dry-run
```

The full protocol uses 30 threads, a 64 GB process/Gurobi memory limit, and a 24-hour timeout per configuration. These defaults can be overridden with environment variables:

```bash
THREADS=1 \
TIMEOUT_SEC=3600 \
PROCESS_MEM_LIMIT_GB=16 \
GUROBI_MEM_LIMIT_GB=16 \
SIZES=4000 \
NOISE_RATES=0.05 \
SOLVERS=equiv_class_ilp_agg \
ALLOW_PARTIAL=1 \
bash script/run_experiments.sh 2
```

Useful controls include:

- `SIZES`: comma- or space-separated tuple counts, or `all`.
- `NOISE_RATES`: comma- or space-separated noise rates, or `all`.
- `SOLVERS`: comma-separated solver names.
- `FORCE=1`: rerun configurations already recorded as successful.
- `ALLOW_PARTIAL=1`: skip missing IPUMS workloads and run the packaged ACS/COMPAS portion only.
- `KAMIS_DIR`: use a KaMIS checkout outside `external/KaMIS`.
- `RESULT_ROOT`: write the reproduction hierarchy to another directory.

A partial run must not be interpreted as a reproduction of the full paper matrix.

## Synthetic Data Generation

Experiment 4 uses one-variable-at-a-time sensitivity workloads with 10,000 tuples. Generate them explicitly with:

```bash
python script/generate_synthetic.py \
  --output-dir data/synthetic/exp4 \
  --rows 10000 \
  --seed 42
```

The generated matrix covers:

- FD counts: 3, 5, 7, and 9;
- weight modes: uniform, Mild Zipf, and Heavy Zipf;
- NDV ratios: 0.1, 0.01, and 0.001;
- per-attribute noise rates: 0.01, 0.05, 0.10, and 0.20.

The generator writes relation CSV files, FD files, an RC file, `manifest.json`, and `experiment_matrix.tsv`. Existing generated relations are not overwritten unless `--force` is supplied.

## Preparing the IPUMS Inputs

### Obtaining the source extract

The source data for the IPUMS workload are obtained from [IPUMS USA](https://usa.ipums.org/usa/). Access is free of charge but requires registration and acceptance of the [IPUMS USA Terms of Use](https://usa.ipums.org/usa/terms.shtml). The source extract is not redistributed in this repository.

In the IPUMS extract system, select the [ACS 2015--2019 5-Year sample](https://usa.ipums.org/usa/sampdesc.shtml#us2019c), shown by IPUMS as the 2019 ACS 5-year sample, and include all variables listed below. **H** and **P** denote household-level and person-level variables, respectively.

| Type | Variable | Description |
|---|---|---|
| H | `YEAR` | Census year |
| H | `MULTYEAR` | Actual survey year in a multi-year ACS/PRCS sample |
| H | `SAMPLE` | IPUMS sample identifier |
| H | `SERIAL` | Household serial number |
| H | `CBSERIAL` | Original Census Bureau household serial number |
| H | `US2019C_DIVISION` | Division code based on 2010 Census definitions |
| H | `US2019C_REGION` | Region code based on 2010 Census definitions |
| H | `US2019C_ST` | State code based on 2010 Census definitions |
| P | `PERNUM` | Person number in the sample unit |
| P | `PERWT` | Person weight |
| P | `US2019C_CIT` | Citizenship status |
| P | `US2019C_NATIVITY` | Nativity |
| P | `US2019C_POBP` | Place of birth (recode) |
| P | `US2019C_RAC1P` | Recoded detailed race code |
| P | `US2019C_RAC2P` | Recoded detailed race code |
| P | `US2019C_WAOB` | World area of birth |

Request the extract in CSV format and download the compressed data file. The commands below assume that it is stored as:

```text
data/ipums/usa_00001.csv.gz
```

Please cite the source data as **IPUMS USA: Version 16.0** (Ruggles et al., 2025), DOI: [10.18128/D010.V16.0](https://doi.org/10.18128/D010.V16.0). IPUMS also asks users to acknowledge the underlying U.S. Census Bureau source data and register publications in the IPUMS bibliography; consult the [official citation guidance](https://usa.ipums.org/usa/cite.shtml) for details.

### Generating the experiment workloads

Generate the paper workloads with:

```bash
python script/prepare_ipums.py \
  --input data/ipums/usa_00001.csv.gz \
  --fdset data/input_data_acs/non_chain_FD/non_chain_fdset.txt \
  --rc data/input_data_acs/non_chain_FD/NATIVITY_rc.txt \
  --output-dir data/ipums_fd_cell_noise \
  --sizes 10000 100000 1000000 10000000 \
  --noise-rates 0.05 0.10 \
  --seed 42
```

The preparation script removes incomplete and duplicate records, cleans pre-existing FD conflicts, selects deterministic prefixes after seeded shuffling, and injects active-domain cell noise into FD-participating attributes. It records the preparation protocol and generated files in `manifest.json`.

## Input Format

Each run consumes three files: a relation, an FD set, and a representative-constraint (RC) file.

### Relation

Relations are comma-separated files with a header. For example:

```csv
RAC1P,SEX,REGION,ST,CIT,NATIVITY,DIS,DIVISION,RAC2P,POBP,WAOB,ID
1,2,1,42,3,1,2,2,1,301,7,24880
6,2,4,32,4,2,2,8,45,233,4,17891
```

FD-participating columns must not contain missing values. A non-negative tuple-weight column may be supplied with `--weight_column`; otherwise the driver assigns unit or seeded generated weights according to `--weight_mode`.

### Functional Dependency Set

An FD file contains one dependency per line:

```text
CIT -> NATIVITY
ST -> DIVISION
DIVISION -> REGION
RAC2P -> RAC1P
POBP -> WAOB
```

The left-hand side may contain one or more comma-separated columns. A multi-column right-hand side is split into singleton-right-hand-side FDs by the parser.

### Representative Constraint

An RC file contains the representative column, its values, and their lower-bound proportions:

```text
NATIVITY
1,2
4/5,1/5
```

The paper experiments evaluate weighted subset repair under FDs and invoke the driver with `--disable_rc`. An RC file is still supplied because it is part of the inherited input format. Without `--disable_rc`, the driver loads and reports the corresponding RC check.

## Experiment Input Data

The packaged ACS and COMPAS directories each contain `chain_FD/` and `non_chain_FD/` workloads. Their files follow these conventions:

- `<SIZE>_<NOISE>_dirty.csv`: noisy input relation, such as `4000_0.05_dirty.csv`;
- `chain_fdset.txt` or `non_chain_fdset.txt`: functional dependencies;
- `<ATTRIBUTE>_rc.txt`: representative-constraint specification.

The runner uses the non-chain ACS and COMPAS workloads in the current paper experiments. The chain workloads are retained for direct use and compatibility with the earlier RS-repair artifact.

Third-party datasets remain subject to their original licenses and terms of use. This repository does not grant additional rights to ACS, COMPAS, or IPUMS data.

## Code Workflow

`src/driver.py` is the main entry point:

1. `table.py` loads the relation and tuple weights into a `Table`.
2. `functional_dependency.py` parses the FD set.
3. `representative_constraint.py` parses the RC input.
4. The driver dispatches exact methods to `exact.py`, LP-based methods to `approx.py`, and the L2VC baseline through `reduction.py` and `vertex_cover_approx.py`.
5. The selected subset is checked against all FDs, and `--strict_sanity` converts a failed check into an error.
6. The driver writes objective, repair-size, consistency, fingerprint, and resource information to the result directory.

Lossless tuple folding groups tuples that agree on all FD-relevant attributes and sums their weights. Solver names ending in `_agg` enable this preprocessing and expand retained representatives back to original tuples after solving.

## KaMIS and Other Third-Party Components

KaMIS is tracked as a submodule rather than copied into this repository:

```text
Repository: https://github.com/KarlsruheMIS/KaMIS.git
Tag:        v3.2
Commit:     78d065d3087dc590e887c0aa3c608b5cafd30ac6
License:    MIT
```

The pinned KaMIS revision includes its own KaHIP submodule. Exact versions and license locations are recorded in [`THIRD_PARTY.md`](THIRD_PARTY.md). No third-party solver binaries or Gurobi licenses are distributed by this repository.

## Reproducibility Notes

- Randomized weights and generated noise use seed 42 by default.
- Each experiment configuration runs in a fresh Python process.
- Successful runs are skipped on restart unless `FORCE=1` is set.
- The reported wall-clock time and peak memory depend on hardware, thread count, solver license, and system load.
- Cross-machine validation should compare completion status, weighted deletion cost, FD consistency, model dimensions, and qualitative scaling trends rather than expecting identical timing values.

## License

Software authored for this repository is released under the [MIT License](LICENSE).

This license does not relicense the manuscript, third-party datasets, third-party components, or proprietary solver software. In particular:

- `main-submission.pdf` is governed by the copyright and license statement printed in the manuscript;
- ACS, COMPAS, and IPUMS data remain subject to their respective source terms;
- KaMIS and its nested KaHIP dependency retain their own licenses, as documented in [`THIRD_PARTY.md`](THIRD_PARTY.md);
- Gurobi is not distributed by this repository and requires a separately obtained license.

## Acknowledgments

The ACS and COMPAS input format and part of the original code organization build on the artifact for [The Cost of Representation by Subset Repairs](https://github.com/louisja1/RS-repair). KaMIS is maintained by the KarlsruheMIS project. See [`THIRD_PARTY.md`](THIRD_PARTY.md) for pinned third-party revisions.
