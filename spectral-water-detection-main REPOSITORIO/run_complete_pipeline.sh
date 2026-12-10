#!/usr/bin/env bash
# run_complete_pipeline.sh - Reproduce la Fase 4 del plan de trabajo (pipeline reparado).
# FIX P05: el README referencia este script pero no existia.
# Ejecutar desde la raiz del proyecto:   bash run_complete_pipeline.sh
set -u
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
PY=.venv/bin/python
LOG=logs/02_reparado
SEED=42
mkdir -p "$LOG" resultados/tablas resultados/figuras
FALLOS=0

paso() {  # paso <nombre-log> <comando...>
  local nombre="$1"; shift
  echo "=== $(date '+%F %T') :: $nombre :: $*"
  local t0=$(date +%s)
  "$@" 2>&1 | tee "$LOG/$nombre.log" > /dev/null
  local rc=${PIPESTATUS[0]}
  echo "exit=$rc  tiempo_s=$(( $(date +%s) - t0 ))" | tee -a "$LOG/$nombre.log"
  if [ "$rc" -ne 0 ]; then FALLOS=$((FALLOS+1)); echo "!!! FALLO en $nombre (rc=$rc)"; fi
}

# 1. (Version de entrega) Los pasos 01_test_environment y 01_debug usan scripts auxiliares
#    que no forman parte de este repositorio; se quitaron de esta copia.

# 2. Features espectrales (deben salir 97)
paso 02_spectral_analisis     $PY scripts/spectral_analisis.py

# 3. Generador de datasets (3 configuraciones)
paso 03_generador_spectral    $PY scripts/ML_dataset_generator_spectral_enhanced.py --seed $SEED

# 4. Entrenamiento V4: una corrida por estrategia, cada una en su propio directorio de salida
for E in raw_only spectral_only combined auto; do
  paso "04_train_V4_$E" $PY scripts/train_V4_spectral_enhanced.py \
      --datasets_dir spectral_enhanced_datasets_combined --estrategia "$E" \
      --output_dir "model_outputs_spectral_v4_$E" --seleccion 1 --si --seed $SEED
done

# 5. train.py (GridSearch)
paso 05_train_gridsearch      $PY scripts/train.py --datasets_dir spectral_enhanced_datasets_combined \
      --sufijo spectral_enhanced --prioridad all --output_dir training_results --seed $SEED

# 6. Pipeline v2 (split temporal) + trainer
paso 06_generador_v2          $PY scripts/ml_dataset_generator_v2.py --seed $SEED
paso 06_run_v2_trainer        $PY scripts/run_v2_trainer.py --data_dir ultra_strict_datasets --seed $SEED

echo "Fin. Pasos con fallo: $FALLOS"
exit $FALLOS
