# Datos y mediciones de las pruebas

## Grabaciones PPG (`Grabaciones PPG/`)

Señal cruda del sensor MAX30102 grabada en el tótem. Columnas: `tiempo_s` (tiempo desde el inicio, en segundos), `rojo` e `ir` (cuentas del LED rojo e infrarrojo, 18 bits). Frecuencia de muestreo: 100 muestras/s promediadas de a 2 (50 muestras/s efectivas).

| Archivo | Prueba |
|---|---|
| `ppg_20261114_190547.csv` | Prueba corta inicial del sensor (14-11-2026) |
| `ppg_20261114_190836.csv` | Grabación con el dedo en reposo (14-11-2026) |
| `ppg_20261114_192909.csv` | Grabación de 90 s contrastada con un oxímetro comercial en otro dedo (ensayos E-06 y E-07) |
| `ppg_20261114_192909_vs_oximetro.csv` | Valores del oxímetro anotados cada 2 s (`spo2_ref`, `fc_ref`) junto a los del algoritmo preliminar (`fc_sis`, `R`, `spo2_sis`) |
| `fr10_20261124.csv`, `fr15_20261124.csv`, `fr20_20261124.csv`, `fr20b_20261124.csv` | Respiración guiada a 10, 15 y 20 rpm, 90 s cada una (ensayo E-08; dos grabaciones a 20 rpm) |
| `espontanea_20261124.csv` | Respiración espontánea, sin conteo de referencia (ensayo E-08b) |

Las grabaciones pueden reprocesarse con `signos.py` (carpeta `Software TRIAGE_V2/`) para reproducir los resultados del informe.

## Resultados (`Resultados/`)

| Archivo | Contenido |
|---|---|
| `validacion.json` | Resultados del reprocesamiento de las grabaciones con el algoritmo final: FC y SpO2 frente al oxímetro y FR con respiración guiada |
| `casos.json` | Los 14 casos de referencia evaluados con el sistema final |
| `tabla_comparacion_prueba.csv` | Exactitud, detección C1-C2, subtriage, sobretriage y kappa ponderado en los 254 pacientes de prueba (enfermeros del estudio y cada etapa del sistema) |
| `tabla_casos_referencia.csv` | Categoría esperada, del modelo, riesgo difuso y categoría final de los 14 casos |
| `tabla_oximetro_serie.csv` | Serie temporal de FC y SpO2 del oxímetro y del tótem (algoritmo preliminar y final) |

Las métricas completas del modelo de inteligencia artificial están en `Metricas entrenamiento IA/graficos/resultados.json`.
