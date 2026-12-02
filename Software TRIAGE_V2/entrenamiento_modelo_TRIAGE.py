"""
entrenamiento_modelo_TRIAGE.py
==============================
Entrenamiento del modelo de inteligencia artificial del sistema TRIAGE: SOLO el entrenamiento.

Es el mismo procedimiento con que se creó el modelo que funciona en el tótem
(modelo_triage.pkl, 11-10-2026), separado del resto de entrenar.py para estudiarlo.
Con los mismos datos y las mismas versiones de las librerías produce exactamente el mismo modelo.

Qué hace, en orden:
    1. Carga los datos del KTAS y los limpia.
    2. Arma las 9 variables que usa el modelo.
    3. Separa 80 % para entrenar y 20 % para la prueba final.
    4. Define cómo se castigan los errores (matriz de costos).
    5. Busca los mejores ajustes del bosque con validación cruzada.
    6. Entrena el modelo final y lo evalúa con la prueba.
    7. Guarda el modelo en un archivo .pkl, listo para la Orange Pi.

Qué NO está aquí (y dónde está):
    - Lógica difusa y regla híbrida: no se entrenan; son reglas escritas en triage.py.
    - Calibración de umbrales, experimentos, importancia de variables y validación con
      NHAMCS (EE.UU.): están en TRIAGE_ML/entrenar.py.
    - Gráficos y documento de métricas: carpeta "Metricas entrenamiento IA/scripts".

Cómo ejecutarlo (necesita scikit-learn 1.9.1 y numpy 2.5.3, iguales a la Orange Pi):
    python entrenamiento_modelo_TRIAGE.py
Tarda menos de 1 minuto y crea "modelo_triage_nuevo.pkl" en esta misma carpeta.
"""

import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score, make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline


# =========================================================================================
# BLOQUE 0 · CONFIGURACIÓN
# Todos los valores que se pueden ajustar están aquí arriba, con el motivo de cada uno.
# =========================================================================================

CARPETA = Path(__file__).resolve().parent                    # Escritorio/Proyecto de titulo
RUTA_DATOS = CARPETA.parent / "TRIAGE_ML" / "datos" / "ktas_moon2019.xlsx"
RUTA_SALIDA = CARPETA / "modelo_triage_nuevo.pkl"            # no reemplaza al modelo del tótem

# Semilla del azar. El bosque, la división de datos y la validación cruzada usan azar;
# fijar la semilla hace que cada ejecución dé EXACTAMENTE el mismo resultado.
# El número 42 no tiene nada especial: es una costumbre; cualquier número fijo sirve.
SEMILLA = 42

# Las 9 variables del modelo: nombre en el sistema -> nombre de la columna en el KTAS.
# Son solo datos que el tótem puede medir (sensores) o preguntar (operador) EN EL MOMENTO
# del triage. El ORDEN importa: el modelo guardado espera las columnas en este orden.
VARIABLES = {
    "edad": "Age",
    "fc": "HR",              # frecuencia cardíaca
    "fr": "RR",              # frecuencia respiratoria
    "temp": "BT",            # temperatura
    "spo2": "Saturation",    # saturación de oxígeno
    "dolor": "NRS_pain",     # escala de dolor 0-10
    "avpu": "Mental",        # conciencia: 1 = A, 2 = V, 3 = P, 4 = U
    "trauma": "Trauma",      # 1 = consulta por trauma o lesión (se crea en el bloque 1)
    "ambulancia": "Ambulancia",  # 1 = llegó en ambulancia (se crea en el bloque 1)
}
# Columnas del KTAS que NO se usan, a propósito:
#  - Diagnóstico, destino del paciente, tiempo de estadía, etc.: se conocen DESPUÉS del
#    triage. Usarlas sería "fuga de información": el modelo parecería excelente en las
#    pruebas pero en la vida real no tendría esos datos.
#  - Motivo de consulta (texto libre), presión arterial, sexo: el tótem no los registra.

# Respuesta correcta que el modelo debe aprender: la categoría revisada por expertos.
# (KTAS_RN, la que puso la enfermería en el momento, solo se usa para comparar.)
OBJETIVO = "KTAS_expert"

# Rangos fisiológicamente posibles (los mismos que valida triage.py). Un valor fuera de
# ellos es un error de registro y se trata como dato faltante.
RANGOS = {"fc": (20, 250), "fr": (4, 60), "spo2": (50, 100), "temp": (30, 43)}

# Cantidad de árboles del bosque. Las curvas del documento de métricas muestran que el
# error deja de bajar alrededor de 100-200 árboles: más árboles no mejoran, pero hacen el
# archivo más pesado (hoy 8,6 MB) y la predicción más lenta en la Orange Pi.
N_ARBOLES = 200

# Matriz de costos (la "perilla de seguridad"). Cuánto más grave es SUBESTIMAR que
# sobrestimar. Sobrestimar 1 nivel = 1 punto; subestimar 1 nivel = 2 puntos, y el doble
# (4 puntos) si el paciente era C1 o C2. Se eligió 2 y 2 porque es el "punto de inflexión"
# de la perilla: frente a "subestimar x3" detecta 11 puntos más de pacientes graves
# (63,5 % -> 74,6 %) a cambio de solo 1,8 puntos más de sobretriage. Subir más la perilla
# casi no detecta más graves y dispara las falsas alarmas. (Decidido el 11-10-2026.)
FACTOR_SUBTRIAGE = 2
FACTOR_GRAVE = 2

# Valores de ajuste (hiperparámetros) que se prueban en la validación cruzada (bloque 5):
#  - min_samples_leaf: pacientes mínimos en cada hoja del árbol. 1 = el árbol puede llegar
#    a memorizar pacientes uno a uno (sobreajuste); valores grandes = árboles simples.
#  - max_depth: cuántas preguntas seguidas puede hacer cada árbol (None = sin límite).
# Son 4 x 3 = 12 combinaciones. Resultado: sin límite de profundidad y 2 pacientes por hoja.
GRILLA = {"bosque__min_samples_leaf": [1, 2, 4, 8],
          "bosque__max_depth": [None, 6, 10]}


# =========================================================================================
# BLOQUE 1 · CARGAR Y LIMPIAR LOS DATOS
# Datos: KTAS de Moon et al. (2019), PLoS ONE. 1.267 pacientes adultos de dos servicios de
# urgencia de Corea del Sur. Cada fila es un paciente.
# =========================================================================================

def cargar_y_limpiar():
    df = pd.read_excel(RUTA_DATOS)

    # Convertir a número. En el registro coreano hay textos como "측불" ("no medible",
    # por ejemplo en un paro cardíaco): errors="coerce" los convierte en faltantes (NaN).
    for col in ["Age", "HR", "RR", "BT", "Saturation", "NRS_pain", "Mental", "Pain",
                OBJETIVO, "Injury", "Arrival mode"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Valores imposibles -> faltantes. En el KTAS hubo uno: una SpO2 de 20 %.
    for nombre, col in [("fc", "HR"), ("fr", "RR"), ("spo2", "Saturation"), ("temp", "BT")]:
        minimo, maximo = RANGOS[nombre]
        fuera_de_rango = df[col].notna() & ~df[col].between(minimo, maximo)
        df.loc[fuera_de_rango, col] = np.nan

    # Dolor: la escala 0-10 solo se anotó a quien tenía dolor (columna Pain = 1). En los
    # 553 pacientes SIN dolor quedó vacía. Lo correcto es 0, no rellenar con la mediana
    # (eso hacía el código del Informe N°2 y les inventaba un dolor de 3).
    df.loc[df["Pain"] == 0, "NRS_pain"] = 0

    # Las dos preguntas de sí/no del operador, a partir de los códigos del KTAS:
    #  Injury: 1 = no, 2 = sí (trauma o lesión).
    #  Arrival mode: 2 = ambulancia pública, 4 = ambulancia privada; el resto, otros medios.
    # Agregar estas dos variables fue lo que más mejoró al modelo (versión 3).
    df["Trauma"] = (df["Injury"] == 2).astype(int)
    df["Ambulancia"] = df["Arrival mode"].isin([2, 4]).astype(int)
    return df


# =========================================================================================
# BLOQUE 2 · CÓMO SE CASTIGAN LOS ERRORES (matriz de costos)
# El bosque no entrega una categoría: entrega una PROBABILIDAD para cada una (C1 a C5).
# Elegir "la más probable" trataría igual todos los errores. En triage no es así: dejar
# esperando a un grave es peor que adelantar a un leve. Por eso se elige la categoría con
# MENOR COSTO ESPERADO. (Copia exacta de triage.py: deben ser siempre iguales.)
# =========================================================================================

def matriz_costos(f_sub=FACTOR_SUBTRIAGE, f_grave=FACTOR_GRAVE):
    """costos[real-1, asignada-1] = puntos de error de asignar esa categoría."""
    costos = np.zeros((5, 5))
    for real in range(1, 6):
        for asignada in range(1, 6):
            if asignada > real:      # subtriage: menos urgente de lo real
                costos[real - 1, asignada - 1] = (asignada - real) * f_sub * (f_grave if real <= 2 else 1)
            else:                    # sobretriage (o acierto, que cuesta 0)
                costos[real - 1, asignada - 1] = real - asignada
    return costos


COSTOS = matriz_costos()
# Resultado (filas = categoría real, columnas = asignada):
#        C1  C2  C3  C4  C5
#   C1 [  0   4   8  12  16 ]
#   C2 [  1   0   4   8  12 ]
#   C3 [  2   1   0   2   4 ]
#   C4 [  3   2   1   0   2 ]
#   C5 [  4   3   2   1   0 ]


def decidir_categoria(probabilidades):
    """Costo esperado de cada categoría = suma de (probabilidad x costo). Elige la menor.
    Ejemplo: con P = [0,0 0,43 0,32 0,24 0,0], asignar C2 cuesta 0,82 y C3 cuesta 1,97 -> C2."""
    costo_esperado = np.asarray(probabilidades) @ COSTOS
    return costo_esperado.argmin(axis=-1) + 1


def costo_medio(real, asignada):
    """Promedio de puntos de error por paciente. Menor es mejor. Es la "nota" del modelo."""
    return float(COSTOS[np.asarray(real) - 1, np.asarray(asignada) - 1].mean())


# Para elegir los ajustes del bosque se usa ESTA misma nota (costo medio), y no la
# exactitud: así el modelo se ajusta para el mismo objetivo con que después decide.
# greater_is_better=False porque un costo más bajo es mejor.
def costo_desde_probabilidades(real, probabilidades):
    return costo_medio(real, decidir_categoria(probabilidades))


PUNTAJE_COSTO = make_scorer(costo_desde_probabilidades, greater_is_better=False,
                            response_method="predict_proba")


# =========================================================================================
# BLOQUE 3 · EL MODELO: rellenar faltantes + Random Forest
# Los dos pasos van juntos en un "Pipeline" y se guardan juntos en el .pkl, así la Orange
# Pi rellena los faltantes exactamente igual que en el entrenamiento.
# =========================================================================================

def crear_modelo(**ajustes):
    return Pipeline([
        # Faltantes -> MEDIANA de los datos de entrenamiento (la SpO2 falta en el 55 %).
        # La mediana no se deja arrastrar por valores extremos, a diferencia del promedio.
        # Se calcula dentro del pipeline, solo con los datos de entrenamiento: si se usara
        # la prueba, el modelo "espiaría" datos que no debería conocer.
        ("imputar", SimpleImputer(strategy="median")),
        # Random Forest: N_ARBOLES árboles; cada uno aprende con una muestra al azar de
        # pacientes y, en cada pregunta, con algunas variables al azar. Se promedian.
        # SIN class_weight="balanced": la versión 1 lo usaba y el modelo inventaba C1 y C5
        # (13 pacientes C2 terminaron en C5). Sin balanceo, las probabilidades reflejan la
        # realidad, y la preferencia por no subestimar la pone la matriz de costos.
        ("bosque", RandomForestClassifier(n_estimators=N_ARBOLES, random_state=SEMILLA,
                                          n_jobs=1, **ajustes)),
    ])


def main():
    # =====================================================================================
    # BLOQUE 4 · PREPARAR Y SEPARAR LOS DATOS
    # =====================================================================================
    df = cargar_y_limpiar()
    columnas = list(VARIABLES.values())
    X = df[columnas]          # lo que mira el modelo (9 columnas)
    y = df[OBJETIVO]          # la respuesta correcta (C1 a C5)
    print("Pacientes:", len(df), "| por categoría:", y.value_counts().sort_index().to_dict())

    # 80 % para entrenar (1.013) y 20 % para la prueba final (254).
    #  - 20 %: deja suficientes pacientes para evaluar (49 graves) sin quitarle demasiados
    #    al entrenamiento. Es la proporción más usada.
    #  - stratify=y: cada categoría queda en la misma proporción en ambas partes. Importante
    #    porque C1 tiene solo 26 pacientes: sin esto podrían quedar casi todos en un lado.
    #  - La prueba NO se toca hasta el bloque 6: es el "certamen" con preguntas nuevas.
    X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, stratify=y,
                                                  random_state=SEMILLA)
    print("Entrenamiento:", len(X_ent), "| prueba:", len(X_pru))

    # =====================================================================================
    # BLOQUE 5 · BUSCAR LOS MEJORES AJUSTES (validación cruzada)
    # Las 12 combinaciones de GRILLA se comparan SIN usar la prueba: el 80 % se divide en
    # 5 partes; se entrena con 4 y se mide con la quinta, rotando 5 veces. Gana la
    # combinación con menor costo medio promedio.
    #  - 5 partes: es lo habitual. Con 10, cada parte tendría solo ~2 pacientes C1.
    #  - shuffle=True: mezcla antes de dividir (el archivo podría venir ordenado).
    # =====================================================================================
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(crear_modelo(), GRILLA, scoring=PUNTAJE_COSTO, cv=validacion,
                            n_jobs=-1)          # n_jobs=-1: usa todos los núcleos del PC
    busqueda.fit(X_ent, y_ent)                  # 12 combinaciones x 5 rondas = 60 bosques

    print("\nCosto medio en validación cruzada (menor = mejor):")
    for ajustes, costo, desv in zip(busqueda.cv_results_["params"],
                                    busqueda.cv_results_["mean_test_score"],
                                    busqueda.cv_results_["std_test_score"]):
        print("  profundidad máx. %-5s | pacientes por hoja %d | costo %.3f ± %.3f" % (
            ajustes["bosque__max_depth"], ajustes["bosque__min_samples_leaf"], -costo, desv))
    mejores = {k.replace("bosque__", ""): v for k, v in busqueda.best_params_.items()}
    print("Elegido:", mejores)

    # GridSearchCV ya entrenó de nuevo el bosque ganador con TODO el 80 %: ese es el
    # modelo final. (Con 5 partes, cada ronda entrenaba con solo el 64 % de los datos.)
    modelo = busqueda.best_estimator_

    # =====================================================================================
    # BLOQUE 6 · EVALUAR CON LA PRUEBA (254 pacientes que el modelo nunca vio)
    # Se hace UNA sola vez, al final. Si se usara para ajustar, dejaría de ser una prueba
    # honesta.
    # =====================================================================================
    pred = decidir_categoria(modelo.predict_proba(X_pru))
    real = y_pru.to_numpy()
    graves = real <= 2
    metricas = {
        "costo": costo_medio(real, pred),
        "exactitud": (pred == real).mean() * 100,                # % de categorías exactas
        "sens_graves": (pred[graves] <= 2).mean() * 100,         # graves detectados (C1-C2)
        "subtriage": (pred > real).mean() * 100,                 # puestos MENOS urgentes
        "sobretriage": (pred < real).mean() * 100,               # puestos MÁS urgentes
        "recall_macro": recall_score(real, pred, labels=[1, 2, 3, 4, 5], average="macro",
                                     zero_division=0) * 100,
        "kappa": cohen_kappa_score(real, pred, weights="quadratic"),  # 0 = azar, 1 = perfecto
    }
    print("\nResultados en la prueba:")
    print("  exactitud %.1f %% | graves detectados %.1f %% | subtriage %.1f %% | "
          "sobretriage %.1f %% | kappa %.2f | costo medio %.2f" % (
              metricas["exactitud"], metricas["sens_graves"], metricas["subtriage"],
              metricas["sobretriage"], metricas["kappa"], metricas["costo"]))

    # =====================================================================================
    # BLOQUE 7 · GUARDAR EL MODELO
    # Se guarda un "paquete": el modelo + datos para verificarlo. triage.py, en la Orange
    # Pi, revisa las categorías y la versión de scikit-learn al cargarlo: el .pkl solo es
    # confiable si scikit-learn y numpy tienen la MISMA versión en el PC y en la placa.
    # Para usarlo en el tótem: renombrarlo a modelo_triage.pkl y copiarlo a
    # ~/triage/TRIAGE_V2/modelos/ en la Orange Pi.
    # =====================================================================================
    paquete = {
        "modelo": modelo,
        "variables": columnas,
        "clases": [int(c) for c in modelo.classes_],
        "parametros": mejores,
        "factores_costo": (FACTOR_SUBTRIAGE, FACTOR_GRAVE),
        "version_sklearn": sklearn.__version__,
        "version_numpy": np.__version__,
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "datos": "KTAS (Moon et al., 2019): %d entrenamiento / %d prueba" % (len(X_ent), len(X_pru)),
        "metricas_prueba": {k: round(float(v), 3) for k, v in metricas.items()},
    }
    joblib.dump(paquete, RUTA_SALIDA)
    print("\nModelo guardado en:", RUTA_SALIDA)


if __name__ == "__main__":
    main()
