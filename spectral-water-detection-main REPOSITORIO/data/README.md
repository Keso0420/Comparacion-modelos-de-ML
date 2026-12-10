# Datos del proyecto

Esta carpeta contiene los datos de entrada del pipeline. Para la instalación, la ejecución y los resultados verificados, consulta el [README principal](../README.md); los informes están en la carpeta hermana `spectral-water-detection-main INFORME`.

## Fuente

*Open Dataset on Wastewater Quality Monitoring*, Swiss Federal Institute of Aquatic Science and Technology (Eawag), asociado a Lechevallier P, Villez K, Felsheim C, Rieckermann J. (2024), *Towards non-contact pollution monitoring in sewers with hyperspectral imaging*, Environmental Science: Water Research & Technology.
<https://opendata.eawag.ch/dataset/open-dataset-on-wastewater-quality-monitoring>

**Versión de entrega:** este repositorio **ya incluye** los archivos de `2_data` que usa el sistema (los de la estructura de abajo, ~22 MB). El resto del dataset (`3_sensor_data/`, imágenes hiperespectrales completas, ~50 GB) no lo usa el núcleo y se descarga desde Eawag si hace falta.

## Estructura esperada

```
data/raw/2_data/
├── 2_spectra_extracted_from_hyperspectral_acquisitions/
│   └── flume_mvx_reflectance.csv                 (~22 MB)
├── 3_sensor_data/                                 (solo para el control C6; no incluido)
└── 5_laboratory_reference_measurements/
    ├── laboratory_measurements_organic_chemicals.csv
    ├── laboratory_measurements.csv
    └── laboratory_measurements_loq_organic_chemicals.csv
```

```bash
mkdir -p data/raw/2_data/2_spectra_extracted_from_hyperspectral_acquisitions data/raw/2_data/5_laboratory_reference_measurements
```

## Contenido de los archivos

| Archivo | Contenido |
|---|---|
| `flume_mvx_reflectance.csv` | 5 799 espectros (8-may-2023 a 26-oct-2023) con 200 bandas `mvx_reflectance400_ … mvx_reflectance798_` (400–798 nm, cada 2 nm) y las columnas de validez `validity_test1_flume_working`, `validity_test2_flume_mvx_working`, `validity_test3_range_mvx_reflectance_600` y `valid_data` (5 544 válidos, 255 inválidos). **Ojo:** la columna `validity_test3_range_mvx_reflectance_600` contiene «reflectance» en el nombre pero **no es una banda** (es 0/1); hay que excluirla al detectar las bandas (P13). |
| `laboratory_measurements_organic_chemicals.csv` | 86 muestras de 20 químicos orgánicos (ng/L) tomadas en solo 4 eventos de lluvia (21-jun, 14-oct, 20-oct y 24-oct de 2023). Los valores bajo el límite de cuantificación figuran como `<LOQ`. |
| `laboratory_measurements_loq_organic_chemicals.csv` | 4 filas, un LOQ por evento. La columna de tiempo se llama `timestamp` (no `timestamp_iso`). |
| `laboratory_measurements.csv` | 529 muestras de 9 parámetros convencionales: turbidez, TSS, DOC, TOC, Nsol, Ntot, NH4, PO4 y SO4. |

El sensor mide reflectancia **VIS-NIR (400–798 nm)**; no cubre el UV.

## Verificación

En el proyecto de trabajo, los datos se verificaban con los scripts auxiliares `test_environment.py` y `debug.py`, que no se incluyen en esta versión de entrega. Una comprobación rápida con el núcleo:

```bash
.venv/bin/python scripts/spectral_analisis.py   # prueba sintética: debe informar 97 features
.venv/bin/python scripts/ML_dataset_generator_spectral_enhanced.py --configs combined --contaminantes caffeine --seed 42
```

## Resultados

Las cifras de «tasa de detección global 27,6 % (8 de 29)» y los «casos de éxito» que figuraban aquí provienen de la memoria de título y **no se reproducen** con el código de este repositorio: el criterio, el objetivo y la validación son distintos de los de la evaluación rigurosa. Con validación por eventos hay 11 de 29 variables consistentemente por encima del azar (turbidez, SO4, NH4, PO4, DOC y seis orgánico-objetivo, con señal indirecta). El detalle está en el README principal y en el informe de resultados (`01_informes/informe_resultados.pdf` de la carpeta `spectral-water-detection-main INFORME`); la correspondencia entre las cifras originales y las nuevas, en `05_tablas_resultados/mapa_original_vs_nuevo.csv` de esa misma carpeta.
