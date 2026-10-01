#!/usr/bin/env bash
set -uo pipefail

# Reproduce the raw runs behind Experiments 1--4 in main-submission.pdf.
# Every configuration runs in a fresh process and writes an append-only status TSV.

ROOT="${BASE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="$(command -v python3 || true)"

TIMEOUT_SEC="${TIMEOUT_SEC:-86400}"
PROCESS_MEM_LIMIT_GB="${PROCESS_MEM_LIMIT_GB:-64}"
GUROBI_MEM_LIMIT_GB="${GUROBI_MEM_LIMIT_GB:-64}"
THREADS="${THREADS:-30}"
MEMORY_LOG_INTERVAL_SEC="${MEMORY_LOG_INTERVAL_SEC:-30}"
SEED="${SEED:-42}"
WEIGHT_SEED="${WEIGHT_SEED:-42}"
WEIGHT_MAX="${WEIGHT_MAX:-10}"
SIZES="${SIZES:-all}"
NOISE_RATES="${NOISE_RATES:-all}"
SOLVERS="${SOLVERS:-}"
FORCE="${FORCE:-0}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"
DRY_RUN=0
EXPERIMENT=""
KAMIS_DIR="${KAMIS_DIR:-${ROOT}/external/KaMIS}"

usage() {
    cat <<'EOF'
Usage: bash script/run_experiments.sh <1|2|3|4|all> [--dry-run]

Experiments in main-submission.pdf:
  1  End-to-end IPUMS scalability and real-data solution quality
  2  Model-size comparison on IPUMS, ACS, and COMPAS
  3  IPUMS folding ablation
  4  Controlled synthetic sensitivity analysis

Important environment overrides:
  PYTHON_BIN, TIMEOUT_SEC, PROCESS_MEM_LIMIT_GB, GUROBI_MEM_LIMIT_GB
  THREADS, SIZES, NOISE_RATES, SOLVERS, FORCE, ALLOW_PARTIAL, KAMIS_DIR

Examples:
  bash script/run_experiments.sh 4
  ALLOW_PARTIAL=1 SOLVERS=equiv_class_ilp_agg SIZES=4000 \
    NOISE_RATES=0.05 bash script/run_experiments.sh 2
  bash script/run_experiments.sh all --dry-run
EOF
}

[[ $# -gt 0 ]] || { usage >&2; exit 2; }
EXPERIMENT="$1"
shift
case "${EXPERIMENT}" in 1|2|3|4|all) ;; *) usage >&2; exit 2 ;; esac
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[[ -n "${PYTHON_BIN}" ]] || { echo "Python 3 was not found." >&2; exit 2; }
for tool in timeout awk date mkdir; do
    command -v "${tool}" >/dev/null 2>&1 || { echo "Missing command: ${tool}" >&2; exit 2; }
done

RESULT_ROOT="${RESULT_ROOT:-${ROOT}/result/reproduction}"
STATUS_FILE="${RESULT_ROOT}/run_status.tsv"
mkdir -p "${RESULT_ROOT}"
if [[ ! -f "${STATUS_FILE}" ]]; then
    printf '%s\n' $'timestamp\texperiment\tdataset\trelation\tweight_mode\tsolver\tstatus\texit_code\truntime_sec\tresult_dir\tlog' >"${STATUS_FILE}"
fi

now() { date +%Y-%m-%dT%H:%M:%S%z; }

selected_value() {
    local value="$1" selection="$2"
    [[ "${selection}" == all ]] && return 0
    case " ${selection//,/ } " in *" ${value} "*) return 0 ;; *) return 1 ;; esac
}

solver_list() {
    local defaults="$1"
    if [[ -n "${SOLVERS}" ]]; then printf '%s\n' "${SOLVERS}"; else printf '%s\n' "${defaults}"; fi
}

list_relations() {
    local input_dir="$1"
    "${PYTHON_BIN}" - "${input_dir}" "${SIZES}" "${NOISE_RATES}" <<'PY'
import glob
import os
import re
import sys

directory, sizes_raw, noise_raw = sys.argv[1:]
sizes = None if sizes_raw == "all" else {int(x) for x in sizes_raw.replace(",", " ").split()}
noise = None if noise_raw == "all" else {float(x) for x in noise_raw.replace(",", " ").split()}
items = []
for path in glob.glob(os.path.join(directory, "*_dirty.csv")):
    name = os.path.basename(path)
    match = re.fullmatch(r"(\d+)_([0-9.]+)_dirty\.csv", name)
    if not match:
        continue
    size, rate = int(match.group(1)), float(match.group(2))
    if sizes is not None and size not in sizes:
        continue
    if noise is not None and not any(abs(rate - x) < 1e-12 for x in noise):
        continue
    items.append((size, rate, name))
for _, _, name in sorted(items):
    print(name)
PY
}

already_ok() {
    local exp="$1" dataset="$2" relation="$3" weight="$4" solver="$5"
    awk -F '\t' -v e="${exp}" -v d="${dataset}" -v r="${relation}" -v w="${weight}" -v s="${solver}" \
        '$2==e && $3==d && $4==r && $5==w && $6==s && $7=="ok" {found=1} END {exit !found}' "${STATUS_FILE}"
}

append_status() {
    local exp="$1" dataset="$2" relation="$3" weight="$4" solver="$5"
    local status="$6" code="$7" runtime="$8" result_dir="$9" log_file="${10}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$(now)" "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}" \
        "${status}" "${code}" "${runtime}" "${result_dir}" "${log_file}" >>"${STATUS_FILE}"
}

run_one() {
    local exp="$1" dataset="$2" input_dir="$3" fdset="$4" rc="$5"
    local relation="$6" weight="$7" solver="$8"
    local tag="${relation%.csv}"
    local result_dir="${RESULT_ROOT}/exp${exp}/${dataset}/${weight}/${solver}/${tag}"
    local log_file="${result_dir}/execution.log"
    local start end elapsed code status
    local -a command driver_args kamis_args
    mkdir -p "${result_dir}"

    if [[ "${FORCE}" != 1 ]] && already_ok "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}"; then
        echo "[skip] exp=${exp} dataset=${dataset} relation=${relation} solver=${solver}"
        return 0
    fi

    if [[ "${solver}" == kamis || "${solver}" == kamis_agg ]]; then
        if [[ ! -x "${KAMIS_DIR}/deploy/weighted_branch_reduce" ]]; then
            status=unavailable_kamis
            append_status "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}" "${status}" 127 0 "${result_dir}" "${log_file}"
            echo "[unavailable] KaMIS binary not found under ${KAMIS_DIR}"
            return 1
        fi
        kamis_args=(
            --input_dir "${input_dir}/" --result_dir "${result_dir}"
            --relation "${relation}" --fdset "${fdset}" --rc "${rc}"
            --weight_mode "${weight}" --weight_seed "${WEIGHT_SEED}"
            --weight_max "${WEIGHT_MAX}" --seed "${SEED}"
            --timeout_sec "${TIMEOUT_SEC}" --mem_limit_gb "${PROCESS_MEM_LIMIT_GB}"
            --kamis_dir "${KAMIS_DIR}"
        )
        [[ "${solver}" == kamis_agg ]] && kamis_args+=(--aggregate_fd_projection)
        command=("${PYTHON_BIN}" "${ROOT}/script/kamis_weighted_osr.py" "${kamis_args[@]}")
    else
        driver_args=(
            --input_dir "${input_dir}/" --result_dir "${result_dir}/"
            --relation "${relation}" --fdset "${fdset}" --rc "${rc}"
            --solvers "${solver}" --seed "${SEED}" --weight_mode "${weight}"
            --weight_seed "${WEIGHT_SEED}" --weight_max "${WEIGHT_MAX}"
            --gurobi_mem_limit_gb "${GUROBI_MEM_LIMIT_GB}"
            --memory_log_interval_sec "${MEMORY_LOG_INTERVAL_SEC}"
            --strict_sanity --disable_rc --preserve_csv_na_tokens
        )
        command=("${PYTHON_BIN}" "${ROOT}/src/driver.py" "${driver_args[@]}")
    fi

    echo "[run] exp=${exp} dataset=${dataset} relation=${relation} weight=${weight} solver=${solver}"
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  '; printf '%q ' "${command[@]}"; printf '\n'
        append_status "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}" dry_run 0 0 "${result_dir}" "${log_file}"
        return 0
    fi

    start="$(date +%s)"
    env GUROBI_THREADS="${THREADS}" OMP_NUM_THREADS="${THREADS}" \
        OPENBLAS_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}" \
        NUMEXPR_NUM_THREADS="${THREADS}" \
        timeout --signal=TERM --kill-after=60s "${TIMEOUT_SEC}s" \
        bash -c 'ulimit -v "$1"; shift; exec "$@"' bash \
        "$((PROCESS_MEM_LIMIT_GB * 1024 * 1024))" "${command[@]}" >"${log_file}" 2>&1
    code=$?
    end="$(date +%s)"
    elapsed="$((end - start))"
    status=failed
    [[ "${code}" -eq 0 ]] && status=ok
    [[ "${code}" -eq 124 || "${code}" -eq 137 ]] && status=resource_stop
    append_status "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}" "${status}" "${code}" "${elapsed}" "${result_dir}" "${log_file}"
    echo "[${status}] exp=${exp} dataset=${dataset} relation=${relation} solver=${solver} elapsed=${elapsed}s"
    [[ "${status}" == ok ]]
}

run_dataset_matrix() {
    local exp="$1" dataset="$2" input_dir="$3" fdset="$4" rc="$5" defaults="$6"
    local weight="${7:-uniform}"
    local relations=() solvers=()
    mapfile -t relations < <(list_relations "${input_dir}")
    IFS=',' read -r -a solvers <<<"$(solver_list "${defaults}")"
    [[ "${#relations[@]}" -gt 0 ]] || { echo "No selected relations in ${input_dir}" >&2; return 1; }
    local solver relation stopped
    for solver in "${solvers[@]}"; do
        stopped=0
        for relation in "${relations[@]}"; do
            if [[ "${stopped}" == 1 ]]; then
                append_status "${exp}" "${dataset}" "${relation}" "${weight}" "${solver}" truncated_after_failure "" 0 \
                    "${RESULT_ROOT}/exp${exp}/${dataset}/${weight}/${solver}/${relation%.csv}" ""
                continue
            fi
            run_one "${exp}" "${dataset}" "${input_dir}" "${fdset}" "${rc}" "${relation}" "${weight}" "${solver}" || stopped=1
        done
    done
}

ipums_available() {
    [[ -f "${ROOT}/data/ipums_fd_cell_noise/acs_pums_fdset.txt" ]] && \
    compgen -G "${ROOT}/data/ipums_fd_cell_noise/*_dirty.csv" >/dev/null
}

require_or_skip_ipums() {
    if ipums_available; then return 0; fi
    if [[ "${ALLOW_PARTIAL}" == 1 ]]; then
        echo "[partial] IPUMS data absent; skipping the IPUMS portion."
        return 1
    fi
    cat >&2 <<EOF
IPUMS inputs are missing from ${ROOT}/data/ipums_fd_cell_noise.
The archive intentionally excludes them. Prepare them with script/prepare_ipums.py,
or set ALLOW_PARTIAL=1 to run only the packaged ACS/COMPAS portion.
EOF
    exit 2
}

run_exp1() {
    local defaults="equiv_class_ilp_agg,cc_lp_agg,te_lp,ilp_baseline,vc_approx_baseline,kamis_agg,kamis"
    if require_or_skip_ipums; then
        run_dataset_matrix 1 ipums "${ROOT}/data/ipums_fd_cell_noise" acs_pums_fdset.txt acs_pums_rc.txt "${defaults}"
    fi
    run_dataset_matrix 1 acs "${ROOT}/data/input_data_acs/non_chain_FD" non_chain_fdset.txt NATIVITY_rc.txt "${defaults}"
    run_dataset_matrix 1 compas "${ROOT}/data/input_data_compas/non_chain_FD" non_chain_fdset.txt SEX_rc.txt "${defaults}"
}

run_exp2() {
    local defaults="equiv_class_ilp_agg,ilp_baseline,te_lp,cc_lp_agg"
    if require_or_skip_ipums; then
        run_dataset_matrix 2 ipums "${ROOT}/data/ipums_fd_cell_noise" acs_pums_fdset.txt acs_pums_rc.txt "${defaults}"
    fi
    run_dataset_matrix 2 acs "${ROOT}/data/input_data_acs/non_chain_FD" non_chain_fdset.txt NATIVITY_rc.txt "${defaults}"
    run_dataset_matrix 2 compas "${ROOT}/data/input_data_compas/non_chain_FD" non_chain_fdset.txt SEX_rc.txt "${defaults}"
}

run_exp3() {
    local defaults="equiv_class_ilp,equiv_class_ilp_agg,ilp_baseline,ilp_baseline_agg"
    if require_or_skip_ipums; then
        run_dataset_matrix 3 ipums "${ROOT}/data/ipums_fd_cell_noise" acs_pums_fdset.txt acs_pums_rc.txt "${defaults}"
    fi
}

run_exp4() {
    local input_dir="${ROOT}/data/synthetic/exp4"
    local matrix="${input_dir}/experiment_matrix.tsv"
    local defaults="equiv_class_ilp_agg,ilp_baseline,vc_approx_baseline,te_lp,cc_lp,kamis"
    if [[ ! -f "${matrix}" ]]; then
        if [[ "${DRY_RUN}" == 1 ]]; then
            echo "[dry-run] Synthetic inputs are absent; would run:"
            printf '  %q %q --output-dir %q\n' "${PYTHON_BIN}" "${ROOT}/script/generate_synthetic.py" "${input_dir}"
            return 0
        fi
        echo "Generating Experiment 4 synthetic inputs..."
        "${PYTHON_BIN}" "${ROOT}/script/generate_synthetic.py" --output-dir "${input_dir}"
    fi
    local allowed_solvers
    allowed_solvers="$(solver_list "${defaults}")"
    while IFS=$'\t' read -r config_id axes relation fdset weight rows fd_count ndv noise; do
        noise="${noise%$'\r'}"
        [[ "${config_id}" == config_id ]] && continue
        selected_value "${rows}" "${SIZES}" || continue
        selected_value "${noise}" "${NOISE_RATES}" || continue
        local -a solvers=()
        IFS=',' read -r -a solvers <<<"${allowed_solvers}"
        local solver
        for solver in "${solvers[@]}"; do
            run_one 4 "${config_id}" "${input_dir}" "${fdset}" exp4_rc.txt "${relation}" "${weight}" "${solver}" || true
        done
    done <"${matrix}"
    if [[ "${DRY_RUN}" != 1 ]]; then
        "${PYTHON_BIN}" "${ROOT}/script/summarize_exp4.py" \
            --status "${STATUS_FILE}" --matrix "${matrix}" \
            --output "${RESULT_ROOT}/exp4/summary.csv" || true
    fi
}

echo "Project root: ${ROOT}"
echo "Results: ${RESULT_ROOT}"
echo "Status: ${STATUS_FILE}"
case "${EXPERIMENT}" in
    1) run_exp1 ;;
    2) run_exp2 ;;
    3) run_exp3 ;;
    4) run_exp4 ;;
    all) run_exp1; run_exp2; run_exp3; run_exp4 ;;
esac
echo "Finished. See ${STATUS_FILE}"
