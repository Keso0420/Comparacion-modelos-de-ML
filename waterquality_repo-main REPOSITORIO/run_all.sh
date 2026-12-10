#!/usr/bin/env bash
# Punto de entrada único del pipeline corregido (sin generación de informes).
#   ./run_all.sh               EDA, 6 experimentos y figuras de resultados (≈ 28 min con GPU)
#   ./run_all.sh --baseline    además ejecuta antes los 8 scripts originales (≈ 40 min más) y parsea sus logs
# Cada paso guarda su log en resultados/logs/<paso>.log y muestra su duración.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
BASELINE=0
for a in "$@"; do
  case "$a" in
    --baseline) BASELINE=1 ;;
    *) echo "uso: $0 [--baseline]"; exit 2 ;;
  esac
done
mkdir -p resultados/logs

step() {  # step <nombre> <comando...>
  local name="$1"; shift
  local t0; t0=$(date +%s)
  printf '>> %-20s' "$name"
  if "$@" > "resultados/logs/${name}.log" 2>&1; then
    echo "ok  ($(( $(date +%s) - t0 )) s)"
  else
    echo "FALLO (ver resultados/logs/${name}.log)"; exit 1
  fi
}

if [ "$BASELINE" = "1" ]; then
  step baseline_run   bash baseline/run_baseline.sh       # scripts originales sin modificar
  step parse_baseline "$PY" -m src.parse_baseline           # logs -> resultados/baseline/*.csv
fi
step eda               "$PY" -m src.eda                     # F01-F13; exp_turbidez lee eda_stats.json
step exp_turbidez      "$PY" -m src.exp_turbidez
step exp_regresion     "$PY" -m src.exp_regresion
step exp_clasificacion "$PY" -m src.exp_clasificacion
step exp_fuga_temporal "$PY" -m src.exp_fuga_temporal       # lee los resultados de exp_turbidez
step exp_hparams       "$PY" -m src.exp_hparams
step exp_deriva        "$PY" -m src.exp_deriva
step figs_models       "$PY" -m src.figs_models             # F20-F32 (usa resultados/baseline/*.csv para F30-F31)
echo "Listo: métricas en resultados/metricas/ y figuras en resultados/figuras/"
