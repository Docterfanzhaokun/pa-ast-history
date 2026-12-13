#!/usr/bin/env bash
set -euo pipefail
umask 077

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
psql_bin="${PSQL_BIN:-psql}"
data_dir="${JGAR_EXTRACT_DIR:-$project_dir/extraction/data}"
armd_database="${ARMD_DATABASE:-armd_mgb}"
mimic_database="${MIMIC_DATABASE:-mimiciv}"
mkdir -p "$data_dir"

if [[ -n "${RESEARCH_DB_PASSWORD:-}" ]]; then
    export PGPASSWORD="$RESEARCH_DB_PASSWORD"
fi

run_query() {
    local database="$1" query="$2" file="$3" temporary
    temporary="$(mktemp "$data_dir/.query.XXXXXX")"
    if ! PGOPTIONS='-c default_transaction_read_only=on -c statement_timeout=300000' \
        "$psql_bin" -X --no-password --set=ON_ERROR_STOP=1 --csv -q \
        --dbname="$database" --file="$project_dir/extraction/sql/$query" \
        --output="$temporary"; then
        rm -f -- "$temporary"
        return 1
    fi
    mv -f -- "$temporary" "$data_dir/$file"
}

run_query "$armd_database" 01_armd_events.sql events_armd.csv
run_query "$armd_database" 02_armd_outcomes.sql outcomes_armd.csv
run_query "$armd_database" 07_armd_prior_ast_features.sql prior_ast_armd.csv
run_query "$armd_database" 10_armd_prior_abx_features.sql prior_abx_armd.csv
run_query "$mimic_database" 03_mimic_events.sql events_mimic.csv
run_query "$mimic_database" 04_mimic_outcomes.sql outcomes_mimic.csv
run_query "$mimic_database" 08_mimic_prior_ast_features.sql prior_ast_mimic.csv
run_query "$mimic_database" 11_mimic_prior_abx_features.sql prior_abx_mimic.csv
