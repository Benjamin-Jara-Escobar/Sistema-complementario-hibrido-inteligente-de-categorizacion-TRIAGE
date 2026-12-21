# Sistema complementario híbrido inteligente de categorización TRIAGE

Proyecto de título — Ingeniería en Electrónica y Sistemas Inteligentes, INACAP Santiago Sur (2026).
Autor: Benjamin Alejandro Jara Escobar · Académico guía: Leonardo Moya Romero.

Prototipo funcional de **apoyo a la decisión** para la categorización de pacientes adultos en servicios de urgencia (C1 a C5). Un tótem de sobremesa mide signos vitales con sensores propios, recibe los datos clínicos del operador y sugiere una categoría explicando su razonamiento. **No reemplaza al profesional de salud: la decisión final es siempre clínica.**

> ⚠️ Prototipo académico, **no certificado** como dispositivo médico. No debe usarse con pacientes reales sin verificacion.

## Cómo funciona

- **Hardware:** Orange Pi 5 Max (RK3588, 8 GB), sensor MAX30102 (señal PPG del dedo) y MLX90632 (temperatura sin contacto de la frente) por I²C, pantalla LCD de 15,6", carcasa de MDF de 5,5 mm cortada con láser.
- **Signos vitales:** frecuencia cardíaca, saturación de oxígeno y frecuencia respiratoria se calculan desde la señal PPG; la temperatura se mide en la frente. El operador ingresa dolor, conciencia (AVPU), edad, trauma y llegada en ambulancia.
- **IA híbrida:**
  - **Random Forest** de 200 árboles entrenado con el conjunto KTAS (1.267 pacientes; Moon et al., 2019), con una **matriz de costos** que prioriza no subestimar a pacientes graves.
  - **Lógica difusa Mamdani** basada en los umbrales de «zona de peligro» del ESI, que actúa como red de seguridad: **solo puede subir la categoría, nunca bajarla**.

## Resultados principales

| Indicador | Valor |
|---|---|
| Subtriage del sistema híbrido (254 pacientes de prueba) | 7,1 % (enfermeros del estudio: 9,8 %) |
| Detección de pacientes graves (C1-C2) | ≈ 66 % (63-69 % según la semilla) |
| Sobretriage | ≈ 42 % |
| FC frente a oxímetro comercial (error medio) | 1,9 lpm |
| SpO2 frente a oxímetro comercial (error medio) | 1,4 puntos |
| FR con respiración guiada (10, 15 y 20 rpm) | error 0 rpm |
| Consumo total del tótem | 7,6 – 8,0 W |

El detalle completo, las limitaciones y la validación externa (NHAMCS, EE. UU.) están en los informes.

## Informes

| Archivo | Contenido |
|---|---|
| `Informe Final - Sistema TRIAGE.pdf` | Informe de implementación y resultados (demostración de funcionamiento, diciembre de 2026) |
| `Informe de Operación y Mantenimiento - Sistema TRIAGE.pdf` | Informe final con formato institucional: ingeniería conceptual, básica y de detalle, factibilidad, evaluación económica, resultados e índices de desempeño, **plan de operación, plan de mantenimiento y mejora continua** |

## Contenido del repositorio

| Carpeta / archivo | Contenido |
|---|---|
| `Software TRIAGE_V2/` | Código del tótem: interfaz (PySide6), medición de signos, IA, drivers I²C, pantallas Qt Designer, modelo entrenado y script de entrenamiento |
| `TRIAGE_V2 version final.7z` | El mismo software comprimido |
| `Metricas entrenamiento IA/` | Documento de métricas del modelo, gráficos y scripts que los generan |
| `Datos de pruebas/` | Grabaciones crudas del sensor de pulso (validación con oxímetro y respiración guiada) y tablas de resultados (ver su `LEEME.md`) |
| `Placas finales (Proteus)/` | Proyectos de Proteus de las placas fabricadas (shield, sensor de temperatura y conectores USB) y capas para la transferencia de tóner |
| `diseño carcasa/` | Generador paramétrico de la carcasa, planos DXF para corte láser, visor 3D e instructivo de armado (HTML) |
| `Planos/` | Planos de placas, esquemas y carcasa del diseño (PDF y DWG) |
| `Documentación/` | Presentación de la defensa (PDF), diagramas del sistema (Draw.io y PNG) y programa de mantenimiento (Excel) |

El software corresponde a la versión V2 (30-11-2026). Las mejoras de interfaz posteriores (recuadro «¿Cómo se llegó a esta categoría?», botón «Tomar temperatura», avisos sonoros) se describen en el capítulo XII del informe de operación y mantenimiento; no modifican el cálculo de los signos vitales ni la inteligencia artificial.

## Ejecutar el software

Requiere Python 3.12 y las versiones exactas de `requirements.txt` (el modelo se guardó con scikit-learn 1.9.1).

```bash
cd "Software TRIAGE_V2"
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # en Windows: .venv\Scripts\pip
.venv/bin/python triage.py                        # ejemplos de clasificación, sin sensores
.venv/bin/python interfaz.py                      # interfaz completa (en el tótem, con sensores)
```

En un PC sin sensores, la interfaz puede probarse cambiando `MODO_SIMULADO = True` en `interfaz.py`.

## Referencias principales

- Moon, S.-H., Shim, J. L., Park, K.-S. y Park, C.-S. (2019). Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale. *PLoS ONE, 14*(9), e0216972.
- Gilboy, N., Tanabe, T., Travers, D. y Rosenau, A. M. (2012). *Emergency Severity Index (ESI), version 4*. AHRQ.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.
