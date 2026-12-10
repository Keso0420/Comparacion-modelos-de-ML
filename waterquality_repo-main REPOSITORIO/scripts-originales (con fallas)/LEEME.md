# Scripts originales (con fallas)

Copia **sin modificar** de los 8 scripts del repositorio original `waterquality_repo-main`, conservada solo para
trazabilidad. **No usar para obtener resultados**: tienen fallas metodológicas y de código documentadas en el informe
«Problemas detectados y soluciones aplicadas» (P01–P19), entre ellas:

- ceros artificiales por `merge(how='outer')` + `fillna(0)` (P04) y `<LOQ` tratado como 0 (P05);
- Transformer que proyecta todo el espectro a un solo token (P06);
- partición aleatoria sobre una serie de tiempo (fuga temporal, P07) y sin filtro de validez del espectro (P08);
- AUC calculado sobre etiquetas binarizadas (P10) y percentiles calculados con el test (P16);
- sin semillas en torch (P13), por lo que cada ejecución da resultados distintos.

| Script | Reemplazo corregido en `src/` |
|---|---|
| `regresion.py` | `exp_regresion.py` |
| `clasification.py` | `exp_clasificacion.py` (parte a) |
| `clasification2.py` | `exp_clasificacion.py` (parte b) |
| `turbidez/v1_final.py`, `turbidez/v2_final.py` | `exp_turbidez.py` (+ `exp_fuga_temporal.py`, `exp_deriva.py`) |
| `data_anaylisis/anaylisis.py`, `clases.py`, `graph.py` | `eda.py` (`graph.py` es una copia exacta de `clases.py`) |

Para reproducir su comportamiento (línea base) sin tocarlos: `./run_all.sh --baseline` (o `bash baseline/run_baseline.sh`),
que los copia a `baseline/<nombre>/`, enlaza los CSV de la raíz y los ejecuta.
