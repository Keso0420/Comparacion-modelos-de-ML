#!/usr/bin/env bash
# Ejecuta los scripts ORIGINALES aislados en baseline/<nombre>/ (symlinks a CSV + copia del script).
# Los scripts con modelo se ejecutan 3 veces (NRUNS); los de análisis, 1 vez.
# Los scripts originales están SIN MODIFICAR en "scripts-originales (con fallas)/"; aquí solo se copian a baseline/<nombre>/.
# Variables opcionales: NRUNS=1 (corridas por script) y SOLO="anaylisis clases" (ejecuta solo esos nombres).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
export MPLBACKEND=Agg
NRUNS="${NRUNS:-3}"
SOLO="${SOLO:-}"
ORIG="scripts-originales (con fallas)"

run_one () {  # nombre  script_relativo_a_ORIG  runs  csv1 csv2 ...
  local name="$1" script="$ORIG/$2" runs="$3"; shift 3
  if [ -n "$SOLO" ] && [[ " $SOLO " != *" $name "* ]]; then return 0; fi
  local dir="$ROOT/baseline/$name"
  mkdir -p "$dir"; cd "$dir" || exit 1
  for f in "$@"; do ln -sf "$ROOT/$f" "$(basename "$f")"; done
  cp "$ROOT/$script" "./$(basename "$script")"
  # Único cambio permitido en la COPIA: guardar la figura antes de plt.show()
  sed -i "s/^\(\s*\)plt\.show()/\1plt.savefig('figura_run' + __import__('os').environ.get('RUN','1') + '.png', dpi=120)\n\1plt.show()/" "$(basename "$script")"
  : > tiempos.txt
  for k in $(seq 1 "$runs"); do
    export RUN=$k
    local t0=$(date +%s.%N)
    "$PY" "$(basename "$script")" > "log_run${k}.txt" 2>&1
    local rc=$?
    local t1=$(date +%s.%N)
    echo "run${k} rc=${rc} segundos=$(echo "$t1 - $t0" | bc)" >> tiempos.txt
    for m in metrics_presence_by_contaminant.csv metrics_level_by_contaminant.csv; do
      [ -f "$m" ] && cp "$m" "${m%.csv}_run${k}.csv"
    done
  done
  cp log_run1.txt log.txt
  cd "$ROOT"
}

LAB="flume_mvx_reflectance.csv laboratory_measurements.csv laboratory_measurements_organic_chemicals.csv"
run_one regresion      regresion.py       $NRUNS $LAB
run_one clasification  clasification.py   $NRUNS $LAB
run_one clasification2 clasification2.py  $NRUNS $LAB
T="flume_mvx_reflectance.csv turbidez/flume_turbimax_turbidity.csv"   # CSV de la raíz (idéntico por sha256 al duplicado de turbidez/)
run_one v1_final       turbidez/v1_final.py $NRUNS $T
run_one v2_final       turbidez/v2_final.py $NRUNS $T
D="laboratory_measurements.csv laboratory_measurements_organic_chemicals.csv"   # CSV de la raíz (idénticos a los de data_anaylisis/)
run_one anaylisis      data_anaylisis/anaylisis.py 1 $D
run_one clases         data_anaylisis/clases.py    1 $D
if [ -f "$ROOT/$ORIG/data_anaylisis/graph.py" ]; then
  run_one graph          data_anaylisis/graph.py     1 $D
else
  echo "graph.py no existe (era una copia exacta de clases.py); se omite"
fi
echo "BASELINE TERMINADO"
