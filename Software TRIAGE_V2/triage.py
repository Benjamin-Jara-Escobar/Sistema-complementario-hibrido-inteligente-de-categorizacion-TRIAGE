import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import skfuzzy as fuzz
from skfuzzy import control as ctrl

CARPETA = Path(__file__).resolve().parent
RUTA_MODELO = CARPETA / "modelos" / "modelo_triage.pkl"

VARIABLES = {
    "edad": "Age",
    "fc": "HR",
    "fr": "RR",
    "temp": "BT",
    "spo2": "Saturation",
    "dolor": "NRS_pain",
    "avpu": "Mental",
    "trauma": "Trauma",
    "ambulancia": "Ambulancia",
}
AVPU = {"A": 1, "V": 2, "P": 3, "U": 4}
SI_NO = ("trauma", "ambulancia")

RANGOS = {
    "fc": (20, 250),
    "fr": (4, 60),
    "spo2": (50, 100),
    "temp": (30, 43),
    "dolor": (0, 10),
    "edad": (15, 110),
}

FACTOR_SUBTRIAGE = 2
FACTOR_GRAVE = 2

UMBRAL_RIESGO_ALTO = 65
UMBRAL_RIESGO_MEDIO = 45


def validar_datos(datos):
    errores = []
    for nombre, (minimo, maximo) in RANGOS.items():
        valor = datos.get(nombre)
        if valor is None:
            errores.append("Falta el dato '%s'" % nombre)
        elif not minimo <= valor <= maximo:
            errores.append("'%s' = %s fuera de rango (%s - %s)" % (nombre, valor, minimo, maximo))
    if datos.get("avpu") not in AVPU:
        errores.append("AVPU debe ser A, V, P o U")
    for nombre in SI_NO:
        if datos.get(nombre) not in (0, 1):
            errores.append("'%s' debe ser 1 (sí) o 0 (no)" % nombre)
    return errores


fc = ctrl.Antecedent(np.arange(30, 201, 1), "fc")
fr = ctrl.Antecedent(np.arange(5, 51, 1), "fr")
spo2 = ctrl.Antecedent(np.arange(70, 101, 1), "spo2")
temp = ctrl.Antecedent(np.arange(34, 42.1, 0.1), "temp")
riesgo = ctrl.Consequent(np.arange(0, 101, 1), "riesgo")

fc["baja"] = fuzz.trapmf(fc.universe, [30, 30, 45, 55])
fc["normal"] = fuzz.trapmf(fc.universe, [50, 60, 90, 100])
fc["alta"] = fuzz.trapmf(fc.universe, [95, 105, 120, 130])
fc["critica"] = fuzz.trapmf(fc.universe, [120, 135, 200, 200])

fr["baja"] = fuzz.trapmf(fr.universe, [5, 5, 8, 11])
fr["normal"] = fuzz.trapmf(fr.universe, [10, 12, 18, 21])
fr["alta"] = fuzz.trapmf(fr.universe, [19, 22, 26, 29])
fr["critica"] = fuzz.trapmf(fr.universe, [27, 30, 50, 50])

spo2["critica"] = fuzz.trapmf(spo2.universe, [70, 70, 85, 89])
spo2["baja"] = fuzz.trapmf(spo2.universe, [87, 90, 92, 94])
spo2["normal"] = fuzz.trapmf(spo2.universe, [93, 95, 100, 100])

temp["hipotermia"] = fuzz.trapmf(temp.universe, [34, 34, 35, 35.8])
temp["normal"] = fuzz.trapmf(temp.universe, [35.5, 36, 37.5, 38])
temp["fiebre"] = fuzz.trapmf(temp.universe, [37.8, 38.3, 39.3, 39.8])
temp["alta"] = fuzz.trapmf(temp.universe, [39.5, 40, 42, 42])

riesgo["bajo"] = fuzz.trimf(riesgo.universe, [0, 0, 40])
riesgo["medio"] = fuzz.trimf(riesgo.universe, [25, 50, 75])
riesgo["alto"] = fuzz.trimf(riesgo.universe, [60, 100, 100])

critico = spo2["critica"] | fc["critica"] | fr["critica"] | temp["alta"]
combinado = spo2["baja"] & (fc["alta"] | fr["alta"])
grave = critico | combinado
alterado = (fc["alta"] | fc["baja"] | fr["alta"] | fr["baja"]
            | spo2["baja"] | temp["fiebre"] | temp["hipotermia"])
todo_normal = fc["normal"] & fr["normal"] & spo2["normal"] & temp["normal"]

reglas = [
    ctrl.Rule(grave, riesgo["alto"]),
    ctrl.Rule(alterado & ~grave, riesgo["medio"]),
    ctrl.Rule(todo_normal, riesgo["bajo"]),
]

sistema_difuso = ctrl.ControlSystem(reglas)

LIMITES_DIFUSO = {"fc": (30, 200), "fr": (5, 50), "spo2": (70, 100), "temp": (34, 42)}


def evaluar_riesgo(v_fc, v_fr, v_spo2, v_temp):
    sim = ctrl.ControlSystemSimulation(sistema_difuso)
    valores = {"fc": v_fc, "fr": v_fr, "spo2": v_spo2, "temp": v_temp}
    for nombre, valor in valores.items():
        minimo, maximo = LIMITES_DIFUSO[nombre]
        sim.input[nombre] = float(np.clip(valor, minimo, maximo))
    try:
        sim.compute()
        return round(float(sim.output["riesgo"]), 1)
    except (ValueError, KeyError):
        return None


def evaluar_riesgo_lote(v_fc, v_fr, v_spo2, v_temp, tamano_bloque=5000):
    valores = {"fc": v_fc, "fr": v_fr, "spo2": v_spo2, "temp": v_temp}
    valores = {nombre: np.clip(np.asarray(v, dtype=float), *LIMITES_DIFUSO[nombre])
               for nombre, v in valores.items()}
    resultado = []
    for inicio in range(0, len(valores["fc"]), tamano_bloque):
        sim = ctrl.ControlSystemSimulation(sistema_difuso, cache=False)
        for nombre, v in valores.items():
            sim.input[nombre] = v[inicio:inicio + tamano_bloque]
        sim.compute()
        resultado.append(np.round(sim.output["riesgo"], 1))
    return np.concatenate(resultado)


_paquete = None


def cargar_modelo(ruta=RUTA_MODELO):
    paquete = joblib.load(ruta)
    if paquete["clases"] != [1, 2, 3, 4, 5]:
        raise ValueError("El modelo no tiene las 5 categorías esperadas: %s" % paquete["clases"])
    if paquete["version_sklearn"] != sklearn.__version__:
        warnings.warn(
            "El modelo se entrenó con scikit-learn %s y aquí está instalada la %s: "
            "los resultados podrían no ser confiables."
            % (paquete["version_sklearn"], sklearn.__version__)
        )
    return paquete


def matriz_costos(factor_subtriage=FACTOR_SUBTRIAGE, factor_grave=FACTOR_GRAVE):
    costos = np.zeros((5, 5))
    for real in range(1, 6):
        for asignada in range(1, 6):
            if asignada > real:
                costos[real - 1, asignada - 1] = ((asignada - real) * factor_subtriage
                                                  * (factor_grave if real <= 2 else 1))
            else:
                costos[real - 1, asignada - 1] = real - asignada
    return costos


COSTOS = matriz_costos()


def decidir_categoria(probabilidades, costos=COSTOS):
    costo_esperado = np.asarray(probabilidades) @ costos
    return costo_esperado.argmin(axis=-1) + 1


def predecir_ml(paquete, datos):
    fila = {columna: datos[nombre] for nombre, columna in VARIABLES.items()}
    fila["Mental"] = AVPU[datos["avpu"]]
    entrada = pd.DataFrame([fila], columns=list(VARIABLES.values()))
    probabilidades = paquete["modelo"].predict_proba(entrada)[0]
    categoria = int(decidir_categoria(probabilidades))
    por_categoria = {c: round(float(p), 3) for c, p in zip(range(1, 6), probabilidades)}
    return categoria, por_categoria[categoria], por_categoria


def regla_decision(categoria_ml, valor_riesgo,
                   umbral_alto=UMBRAL_RIESGO_ALTO, umbral_medio=UMBRAL_RIESGO_MEDIO):
    if valor_riesgo is not None:
        if valor_riesgo >= umbral_alto and categoria_ml > 2:
            return 2, "Escalada a C2: signos vitales en zona de peligro"
        if valor_riesgo >= umbral_medio and categoria_ml > 3:
            return 3, "Escalada a C3: signos vitales alterados"
    return categoria_ml, None


def evaluar_paciente(datos, paquete=None):
    global _paquete
    errores = validar_datos(datos)
    if errores:
        raise ValueError("; ".join(errores))
    if paquete is None:
        if _paquete is None:
            _paquete = cargar_modelo()
        paquete = _paquete

    valor_riesgo = evaluar_riesgo(datos["fc"], datos["fr"], datos["spo2"], datos["temp"])
    categoria_ml, confianza, probabilidades = predecir_ml(paquete, datos)
    categoria_final, motivo = regla_decision(categoria_ml, valor_riesgo)
    if valor_riesgo is None:
        motivo = "Atención: no se pudo calcular el riesgo fisiológico"

    return {
        "categoria_ml": categoria_ml,
        "confianza": confianza,
        "probabilidades": probabilidades,
        "prob_grave": round(probabilidades[1] + probabilidades[2], 3),
        "riesgo": valor_riesgo,
        "categoria_final": categoria_final,
        "motivo": motivo,
    }


if __name__ == "__main__":
    ejemplos = {
        "Signos normales, dolor leve": {"fc": 78, "fr": 18, "spo2": 98, "temp": 36.6, "dolor": 2, "avpu": "A",
                                        "edad": 35, "trauma": 0, "ambulancia": 0},
        "Esguince de tobillo": {"fc": 84, "fr": 18, "spo2": 99, "temp": 36.5, "dolor": 5, "avpu": "A",
                                "edad": 24, "trauma": 1, "ambulancia": 0},
        "Fiebre y taquicardia": {"fc": 112, "fr": 22, "spo2": 95, "temp": 38.9, "dolor": 4, "avpu": "A",
                                 "edad": 58, "trauma": 0, "ambulancia": 0},
        "Hipoxemia y taquipnea": {"fc": 118, "fr": 28, "spo2": 86, "temp": 37.2, "dolor": 3, "avpu": "A",
                                  "edad": 74, "trauma": 0, "ambulancia": 1},
        "Responde solo al dolor": {"fc": 96, "fr": 20, "spo2": 94, "temp": 36.4, "dolor": 0, "avpu": "P",
                                   "edad": 81, "trauma": 0, "ambulancia": 1},
        "No responde": {"fc": 60, "fr": 12, "spo2": 92, "temp": 35.9, "dolor": 0, "avpu": "U",
                        "edad": 70, "trauma": 0, "ambulancia": 1},
    }
    for titulo, datos in ejemplos.items():
        r = evaluar_paciente(datos)
        print("%-28s ML: C%d (P grave %3.0f%%)  riesgo: %5s  ->  FINAL: C%d  %s" % (
            titulo, r["categoria_ml"], r["prob_grave"] * 100, r["riesgo"],
            r["categoria_final"], r["motivo"] or ""))
