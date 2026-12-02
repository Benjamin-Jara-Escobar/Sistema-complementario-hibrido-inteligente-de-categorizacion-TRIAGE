"""
generar_metricas.py - Métricas y gráficos del entrenamiento del modelo de IA del sistema TRIAGE.

Reutiliza entrenar.py (carpeta Escritorio/TRIAGE_ML): misma limpieza de datos, misma división
80/20 y misma semilla que el entrenamiento original. Evalúa el MISMO modelo que corre en el
tótem (TRIAGE_ML/modelos/modelo_triage.pkl).

Genera:  ../graficos/*.png           (gráficos del documento)
         ../graficos/resultados.json (todas las cifras del documento)

Ejecutar con un Python que tenga scikit-learn 1.9.1 y numpy 2.5.3 (iguales a la Orange Pi):
    python generar_metricas.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import plot_tree

CARPETA = Path(__file__).resolve().parent.parent           # carpeta del documento
GRAFICOS = CARPETA / "graficos"
TRIAGE_ML = CARPETA.parent.parent / "TRIAGE_ML"            # Escritorio/TRIAGE_ML
sys.path.insert(0, str(TRIAGE_ML))
import entrenar as E  # noqa: E402  (también define el estilo de los gráficos)
import triage         # noqa: E402

SEMILLA = E.SEMILLA
CATS = E.CATEGORIAS
COL = E.COLUMNAS
NOM = E.NOMBRES
# Colores (paleta validada: azul, naranjo y aqua son las 3 primeras series)
AZUL, NARANJO, AQUA, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SERIES = [AZUL, NARANJO, AQUA, AMARILLO]
TINTA, TINTA_2, TENUE, GRILLA, FONDO = E.TINTA, E.TINTA_2, E.TENUE, E.GRILLA, E.FONDO
AZUL_CLARO, AZUL_OSCURO = "#cde2fb", "#104281"
R = {}   # todas las cifras, para el documento


def coma(x, d=1):
    return ("%.*f" % (d, x)).replace(".", ",")


def guardar(fig, nombre):
    fig.savefig(GRAFICOS / nombre, dpi=200)
    plt.close(fig)
    print("  gráfico:", nombre)


def proba5(modelo, X):
    """Probabilidades de las 5 categorías aunque el modelo no haya visto alguna."""
    p = modelo.predict_proba(X)
    completa = np.zeros((len(p), 5))
    completa[:, np.asarray(modelo.classes_) - 1] = p
    return completa


def evaluar(modelo, Xa, ya, Xb, yb):
    """Entrena con (Xa, ya). Devuelve costo y exactitud en entrenamiento y en validación."""
    modelo.fit(Xa, ya)
    salida = []
    for X, y in ((Xa, ya), (Xb, yb)):
        pred = triage.decidir_categoria(proba5(modelo, X))
        salida += [E.costo_medio(y, pred), (pred == np.asarray(y)).mean() * 100]
    return salida  # costo_ent, exactitud_ent, costo_val, exactitud_val


def resumir(resultados, n_puntos):
    """resultados: lista (punto, pliegue, [4 valores]) -> medias y desviaciones por punto."""
    a = np.zeros((n_puntos, 5, 4))
    for punto, pliegue, valores in resultados:
        a[punto, pliegue] = valores
    claves = ["costo_ent", "exactitud_ent", "costo_val", "exactitud_val"]
    return {c: {"media": a[:, :, i].mean(1).tolist(), "desv": a[:, :, i].std(1).tolist()}
            for i, c in enumerate(claves)}


def grafico_curvas(x, curvas, xlabel, titulo, nombre, marca=None, xlog=False, ticks=None, texto_marca=""):
    """Dos paneles (costo y exactitud), cada uno con entrenamiento vs validación."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.9))
    paneles = [("costo", "Costo medio (puntos por paciente; menor = mejor)"),
               ("exactitud", "Exactitud (% de aciertos; mayor = mejor)")]
    for eje, (clave, ylabel) in zip(ejes, paneles):
        for parte, nombre_linea, color in (("ent", "Entrenamiento", AZUL), ("val", "Validación", NARANJO)):
            m = np.array(curvas["%s_%s" % (clave, parte)]["media"])
            s = np.array(curvas["%s_%s" % (clave, parte)]["desv"])
            eje.plot(x, m, color=color, linewidth=2, marker="o", markersize=5,
                     markeredgecolor=FONDO, markeredgewidth=1.5, label=nombre_linea)
            eje.fill_between(x, m - s, m + s, color=color, alpha=0.12, linewidth=0)
        if marca is not None:
            eje.axvline(marca, color=TENUE, linewidth=1, linestyle="--")
            eje.text(marca, 1.0, " " + texto_marca, transform=eje.get_xaxis_transform(), fontsize=8.5,
                     color=TINTA_2, va="top")
        if xlog:
            eje.set_xscale("log")
        if ticks is not None:
            eje.set_xticks(ticks, [str(t) for t in ticks])
            eje.minorticks_off()
        eje.grid(color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
        eje.set_xlabel(xlabel)
        eje.set_title(ylabel, fontsize=10)
        eje.margins(x=0.12)
    ejes[0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    guardar(fig, nombre)


# ===========================================================================================
def main():
    GRAFICOS.mkdir(exist_ok=True)
    print("Cargando datos...")
    df, info = E.cargar_datos()
    X, y = df[COL], df[E.OBJETIVO]
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(
        X, y, df, test_size=0.2, stratify=y, random_state=SEMILLA)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    pliegues = list(cv.split(X_tr, y_tr))
    paquete = triage.cargar_modelo()
    modelo = paquete["modelo"]
    mejores = paquete["parametros"]
    COSTOS = triage.COSTOS

    # ---------------------------------------------------------------- 1. Datos
    conteo = y.value_counts().sort_index()
    R["datos"] = {
        "pacientes": int(len(df)), "conteo": {int(k): int(v) for k, v in conteo.items()},
        "no_medible": info["no_medible"], "no_medible_c1": info["no_medible_c1"],
        "dolor_cero": info["dolor_cero"], "imposibles": info["imposibles"],
        "faltantes": {NOM[k]: v for k, v in info["faltantes"].items()},
        "division": {"entrenamiento": int(len(X_tr)), "prueba": int(len(X_te)),
                     "conteo_ent": {int(k): int(v) for k, v in y_tr.value_counts().sort_index().items()},
                     "conteo_pru": {int(k): int(v) for k, v in y_te.value_counts().sort_index().items()}},
    }
    medianas_cat = {}
    for c in ["Age", "HR", "RR", "Saturation", "BT", "NRS_pain"]:
        medianas_cat[NOM[c]] = {int(k): float(df.loc[y == k, c].median()) for k in CATS}
    R["datos"]["medianas"] = medianas_cat
    R["datos"]["binarias"] = {
        "AVPU distinto de A (%)": {int(k): float((df.loc[y == k, "Mental"] > 1).mean() * 100) for k in CATS},
        "Trauma (%)": {int(k): float(df.loc[y == k, "Trauma"].mean() * 100) for k in CATS},
        "Llegada en ambulancia (%)": {int(k): float(df.loc[y == k, "Ambulancia"].mean() * 100) for k in CATS},
    }

    fig, eje = plt.subplots(figsize=(7.5, 3.4))
    eje.bar(["C%d" % k for k in CATS], conteo.values, color=AZUL, width=0.6)
    for i, n in enumerate(conteo.values):
        eje.text(i, n + 8, "%d  (%s %%)" % (n, coma(n / len(df) * 100)), ha="center", fontsize=9, color=TINTA)
    eje.set_ylabel("Pacientes")
    eje.grid(axis="y", color=GRILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    eje.tick_params(length=0)
    eje.set_ylim(0, conteo.max() * 1.15)
    eje.set_title("Pacientes por categoría (KTAS, categoría asignada por expertos; n = %d)" % len(df))
    fig.tight_layout()
    guardar(fig, "fig02_distribucion_categorias.png")

    fig, ejes = plt.subplots(2, 3, figsize=(11, 6))
    for eje, c in zip(ejes.flat, ["Age", "HR", "RR", "Saturation", "BT", "NRS_pain"]):
        datos = [df.loc[y == k, c].dropna().to_numpy() for k in CATS]
        cajas = eje.boxplot(datos, patch_artist=True, widths=0.55, showfliers=True,
                            medianprops={"color": AZUL_OSCURO, "linewidth": 2},
                            whiskerprops={"color": TENUE}, capprops={"color": TENUE},
                            boxprops={"edgecolor": AZUL, "linewidth": 1},
                            flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": TENUE,
                                        "markeredgecolor": "none"})
        for caja in cajas["boxes"]:
            caja.set_facecolor(AZUL_CLARO)
        eje.set_xticks(range(1, 6), ["C%d" % k for k in CATS])
        eje.set_title(NOM[c] if c != "NRS_pain" else "Dolor (0-10)", fontsize=10)
        eje.grid(axis="y", color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
    fig.suptitle("Distribución de cada variable según la categoría real (caja = 50 % central; línea = mediana)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    guardar(fig, "fig03_variables_por_categoria.png")

    # ------------------------------------------------- 2. Búsqueda de hiperparámetros
    print("Búsqueda de hiperparámetros (validación cruzada)...")
    grilla = {"bosque__min_samples_leaf": [1, 2, 4, 8], "bosque__max_depth": [None, 6, 10]}
    busqueda = GridSearchCV(E.crear_modelo(), grilla, scoring=E.PUNTAJE_COSTO, cv=cv, n_jobs=-1,
                            return_train_score=True)
    busqueda.fit(X_tr, y_tr)
    res = busqueda.cv_results_
    filas = []
    for i, p in enumerate(res["params"]):
        filas.append({"max_depth": p["bosque__max_depth"], "min_samples_leaf": p["bosque__min_samples_leaf"],
                      "costo_val": -res["mean_test_score"][i], "desv_val": res["std_test_score"][i],
                      "costo_ent": -res["mean_train_score"][i]})
    mejor = {k.replace("bosque__", ""): v for k, v in busqueda.best_params_.items()}
    R["grilla"] = {"filas": filas, "mejor": mejor, "coincide_con_modelo": mejor == mejores}
    profundidades, hojas = [None, 6, 10], [1, 2, 4, 8]
    M = np.array([[next(f["costo_val"] for f in filas if f["max_depth"] == d and f["min_samples_leaf"] == h)
                   for h in hojas] for d in profundidades])
    mapa = LinearSegmentedColormap.from_list("azul_inv", ["#104281", "#3987e5", "#86b6ef", "#cde2fb", "#fcfcfb"])
    fig, eje = plt.subplots(figsize=(6.8, 3.4))
    eje.pcolormesh(M, cmap=mapa, edgecolors=FONDO, linewidth=2)
    for i, d in enumerate(profundidades):
        for j, h in enumerate(hojas):
            es_mejor = d == mejor["max_depth"] and h == mejor["min_samples_leaf"]
            eje.text(j + 0.5, i + 0.5, coma(M[i, j], 3) + ("\nelegido" if es_mejor else ""), ha="center",
                     va="center", fontsize=9, fontweight="bold" if es_mejor else "normal",
                     color="white" if M[i, j] < np.percentile(M, 40) else TINTA)
    eje.set_xticks(np.arange(4) + 0.5, [str(h) for h in hojas])
    eje.set_yticks(np.arange(3) + 0.5, ["sin límite", "6", "10"])
    eje.set_xlabel("min_samples_leaf (pacientes mínimos por hoja)")
    eje.set_ylabel("max_depth\n(profundidad máxima)")
    eje.tick_params(length=0)
    for lado in eje.spines.values():
        lado.set_visible(False)
    eje.set_title("Costo medio en validación cruzada para cada combinación (más oscuro = mejor)")
    fig.tight_layout()
    guardar(fig, "fig04_busqueda_hiperparametros.png")

    # ------------------------------------------------- 3. Curva de validación (sobreajuste)
    print("Curva de validación (min_samples_leaf)...")
    hojas_vc = [1, 2, 4, 8, 16, 32, 64]
    tareas = [(i, f, h) for i, h in enumerate(hojas_vc) for f in range(5)]
    salida = Parallel(n_jobs=-1)(delayed(evaluar)(
        E.crear_modelo(max_depth=None, min_samples_leaf=h), X_tr.iloc[pliegues[f][0]], y_tr.iloc[pliegues[f][0]],
        X_tr.iloc[pliegues[f][1]], y_tr.iloc[pliegues[f][1]]) for i, f, h in tareas)
    R["curva_validacion"] = {"x": hojas_vc, **resumir([(i, f, s) for (i, f, _), s in zip(tareas, salida)], len(hojas_vc))}
    grafico_curvas(hojas_vc, R["curva_validacion"], "min_samples_leaf (pacientes mínimos por hoja; escala logarítmica)",
                   "Sobreajuste: entrenamiento vs validación según la complejidad del bosque",
                   "fig05_curva_validacion.png", marca=mejores["min_samples_leaf"], xlog=True,
                   ticks=hojas_vc, texto_marca="elegido")

    # ------------------------------------------------- 4. Curva de aprendizaje
    print("Curva de aprendizaje...")
    fracciones = [0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0]

    def subconjunto(idx, frac, f):
        if frac >= 1:
            return idx
        sub, _ = train_test_split(idx, train_size=frac, stratify=y_tr.iloc[idx], random_state=SEMILLA + f)
        return sub

    tareas = [(i, f, fr) for i, fr in enumerate(fracciones) for f in range(5)]
    salida = Parallel(n_jobs=-1)(delayed(evaluar)(
        E.crear_modelo(**mejores), X_tr.iloc[subconjunto(pliegues[f][0], fr, f)],
        y_tr.iloc[subconjunto(pliegues[f][0], fr, f)], X_tr.iloc[pliegues[f][1]], y_tr.iloc[pliegues[f][1]])
        for i, f, fr in tareas)
    n_ent = [int(round(len(pliegues[0][0]) * fr)) for fr in fracciones]
    R["curva_aprendizaje"] = {"x": n_ent, **resumir([(i, f, s) for (i, f, _), s in zip(tareas, salida)], len(fracciones))}
    grafico_curvas(n_ent, R["curva_aprendizaje"], "Pacientes usados para entrenar",
                   "Curva de aprendizaje: rendimiento según la cantidad de pacientes de entrenamiento",
                   "fig06_curva_aprendizaje.png")

    # ------------------------------------------------- 5. Error según número de árboles
    print("Error según el número de árboles...")
    n_arboles = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
    resultados = []
    for f, (i_a, i_b) in enumerate(pliegues):
        imp = SimpleImputer(strategy="median").fit(X_tr.iloc[i_a])
        Xa, Xb = imp.transform(X_tr.iloc[i_a]), imp.transform(X_tr.iloc[i_b])
        ya, yb = y_tr.iloc[i_a].to_numpy(), y_tr.iloc[i_b].to_numpy()
        bosque = RandomForestClassifier(n_estimators=1, warm_start=True, random_state=SEMILLA, n_jobs=-1, **mejores)
        for i, n in enumerate(n_arboles):
            bosque.n_estimators = n
            bosque.fit(Xa, ya)                       # agrega árboles a los que ya tenía
            valores = []
            for Xs, ys in ((Xa, ya), (Xb, yb)):
                pred = triage.decidir_categoria(proba5(bosque, Xs))
                valores += [E.costo_medio(ys, pred), (pred == ys).mean() * 100]
            resultados.append((i, f, valores))
    R["curva_arboles"] = {"x": n_arboles, **resumir(resultados, len(n_arboles))}
    grafico_curvas(n_arboles, R["curva_arboles"], "Número de árboles del bosque (escala logarítmica)",
                   "Entrenamiento progresivo: el error al ir agregando árboles al bosque",
                   "fig07_curva_arboles.png", marca=200, xlog=True,
                   ticks=[1, 2, 5, 10, 20, 50, 100, 200], texto_marca="usado: 200")

    # ------------------------------------------------- 6. Resultados en el conjunto de prueba
    print("Evaluación en el conjunto de prueba...")
    proba_te = modelo.predict_proba(X_te)
    pred_costo = triage.decidir_categoria(proba_te)
    pred_prob = proba_te.argmax(axis=1) + 1
    medianas = X_tr.median()
    riesgo_te = E.calcular_riesgos(df_te, medianas)
    actuales = (triage.UMBRAL_RIESGO_ALTO, triage.UMBRAL_RIESGO_MEDIO)
    pred_hib = E.aplicar_hibrido(pred_costo, riesgo_te, *actuales)
    pred_rn = df_te["KTAS_RN"].to_numpy()
    yt = y_te.to_numpy()
    sistemas = {"Responder siempre C3": np.full(len(yt), 3),
                "Enfermeros del estudio": pred_rn,
                "Modelo: categoría más probable": pred_prob,
                "Modelo con matriz de costos (actual)": pred_costo,
                "Híbrido: modelo + lógica difusa (actual)": pred_hib}
    R["prueba"] = {k: {m: float(v) for m, v in E.metricas(yt, p).items()} for k, p in sistemas.items()}
    guardado = paquete["metricas_prueba"]
    R["verificacion_pkl"] = {"metricas_guardadas": guardado,
                             "coinciden": all(abs(R["prueba"]["Modelo con matriz de costos (actual)"][k] - v) < 0.01
                                              for k, v in guardado.items())}
    por_clase = {}
    for nombre, p in [("Modelo con matriz de costos (actual)", pred_costo),
                      ("Modelo: categoría más probable", pred_prob), ("Enfermeros del estudio", pred_rn)]:
        pr, rc, f1, sop = precision_recall_fscore_support(yt, p, labels=CATS, zero_division=0)
        por_clase[nombre] = {"precision": (pr * 100).tolist(), "recall": (rc * 100).tolist(),
                             "f1": (f1 * 100).tolist(), "soporte": sop.tolist()}
    R["por_clase"] = por_clase

    E.grafico_matrices([("Modelo: categoría más probable", yt, pred_prob),
                        ("Modelo con matriz de costos (actual)", yt, pred_costo)],
                       "Efecto de la matriz de costos en la prueba (n = %d)" % len(yt),
                       GRAFICOS / "fig09_matrices_costo.png")
    E.grafico_matrices([("Enfermeros del estudio", yt, pred_rn), ("Modelo (actual)", yt, pred_costo),
                        ("Híbrido: modelo + difuso", yt, pred_hib)],
                       "Matrices de confusión en el conjunto de prueba (n = %d)" % len(yt),
                       GRAFICOS / "fig10_matrices_prueba.png")

    pc = por_clase["Modelo con matriz de costos (actual)"]
    fig, eje = plt.subplots(figsize=(8.5, 3.8))
    ancho = 0.26
    for i, (clave, nombre, color) in enumerate([("precision", "Precisión", AZUL), ("recall", "Sensibilidad (recall)", NARANJO),
                                                ("f1", "F1", AQUA)]):
        xs = np.arange(5) + (i - 1) * ancho
        eje.bar(xs, pc[clave], width=ancho - 0.03, color=color, label=nombre)
        for xx, v in zip(xs, pc[clave]):
            eje.text(xx, v + 1.5, "%.0f" % v, ha="center", fontsize=8, color=TINTA_2)
    eje.set_xticks(range(5), ["C%d\n(n=%d)" % (k, s) for k, s in zip(CATS, pc["soporte"])])
    eje.set_ylim(0, 105)
    eje.set_ylabel("%")
    eje.grid(axis="y", color=GRILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    eje.tick_params(length=0)
    eje.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    eje.set_title("Métricas por categoría del modelo actual (conjunto de prueba)", pad=26)
    fig.tight_layout()
    guardar(fig, "fig11_metricas_por_categoria.png")

    # Distribución del error: categoría asignada - categoría real
    def colores_error(d):
        if d < 0:
            return ["#86b6ef", "#2a78d6", "#104281", "#0d366b"][min(-d, 4) - 1]
        if d > 0:
            return ["#f0a3a2", "#e34948", "#b02f2f", "#7d1f1f"][min(d, 4) - 1]
        return "#b4b2a9"

    difs = list(range(-4, 5))
    R["error"] = {}
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for eje, (nombre, p) in zip(ejes, [("Enfermeros del estudio", pred_rn), ("Modelo con matriz de costos (actual)", pred_costo)]):
        d = p - yt
        pct = [float((d == k).mean() * 100) for k in difs]
        R["error"][nombre] = dict(zip([str(k) for k in difs], pct))
        eje.bar(difs, pct, color=[colores_error(k) for k in difs], width=0.75)
        for k, v in zip(difs, pct):
            if v >= 0.4:
                eje.text(k, v + 1.2, coma(v), ha="center", fontsize=8.5, color=TINTA)
        eje.set_xticks(difs, [("%+d" % k) if k else "0" for k in difs])
        eje.set_title(nombre, fontsize=10)
        eje.set_xlabel("Niveles de diferencia (asignada - real)")
        eje.grid(axis="y", color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
        eje.text(-4.4, 88, "← más urgente de lo real\n(sobretriage)", fontsize=8.5, color="#1c5cab", va="top")
        eje.text(4.4, 88, "menos urgente de lo real →\n(subtriage)", fontsize=8.5, color="#b02f2f", va="top", ha="right")
    ejes[0].set_ylabel("% de pacientes de prueba")
    ejes[0].set_ylim(0, 95)
    fig.suptitle("¿Cuánto se aleja la decisión de la respuesta correcta? (conjunto de prueba)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    guardar(fig, "fig12_distribucion_error.png")

    # Curva ROC para detectar pacientes graves (C1-C2)
    graves = yt <= 2
    score_ml = proba_te[:, 0] + proba_te[:, 1]
    fpr_ml, tpr_ml, _ = roc_curve(graves, score_ml)
    fpr_d, tpr_d, _ = roc_curve(graves, riesgo_te)

    def punto(p):
        return float(((p <= 2) & ~graves).sum() / (~graves).sum() * 100), float(((p <= 2) & graves).sum() / graves.sum() * 100)

    R["roc"] = {"auc_ml": float(roc_auc_score(graves, score_ml)), "auc_difuso": float(roc_auc_score(graves, riesgo_te)),
                "graves_prueba": int(graves.sum()), "no_graves_prueba": int((~graves).sum()),
                "punto_modelo": punto(pred_costo), "punto_hibrido": punto(pred_hib), "punto_enfermeros": punto(pred_rn)}
    fig, eje = plt.subplots(figsize=(6.2, 5.2))
    eje.plot([0, 100], [0, 100], color=TENUE, linewidth=1, linestyle="--")
    eje.text(62, 55, "azar (AUC 0,50)", fontsize=8.5, color=TENUE, rotation=38)
    eje.plot(fpr_ml * 100, tpr_ml * 100, color=AZUL, linewidth=2,
             label="Modelo: P(C1)+P(C2)  ·  AUC %s" % coma(R["roc"]["auc_ml"], 2))
    eje.plot(fpr_d * 100, tpr_d * 100, color=NARANJO, linewidth=2,
             label="Lógica difusa: riesgo  ·  AUC %s" % coma(R["roc"]["auc_difuso"], 2))
    for clave, texto, marcador in [("punto_modelo", "Decisión actual del modelo", "o"),
                                   ("punto_enfermeros", "Enfermeros del estudio", "s")]:
        px, py = R["roc"][clave]
        eje.scatter(px, py, s=70, marker=marcador, color=AZUL_OSCURO if marcador == "o" else FONDO,
                    edgecolors=AZUL_OSCURO if marcador == "o" else TINTA_2, linewidths=1.5, zorder=3)
        eje.annotate(texto, (px, py), xytext=(8, -12), textcoords="offset points", fontsize=8.5, color=TINTA)
    eje.set_xlim(0, 100)
    eje.set_ylim(0, 102)
    eje.set_xlabel("% de NO graves marcados como graves (falsas alarmas)")
    eje.set_ylabel("% de graves detectados (sensibilidad)")
    eje.grid(color=GRILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    eje.tick_params(length=0)
    eje.legend(frameon=False, fontsize=8.5, loc="lower right")
    eje.set_title("Curva ROC: separar pacientes graves (C1-C2) del resto")
    fig.tight_layout()
    guardar(fig, "fig13_curva_roc.png")

    # ------------------------------------------------- 7. Perilla de seguridad (matriz de costos)
    print("Perilla de seguridad (validación cruzada)...")
    oof_proba = cross_val_predict(E.crear_modelo(**mejores), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)
    perillas = [("Elegir la más probable (sin matriz)", None), ("Error simétrico (subestimar x1)", triage.matriz_costos(1, 1)),
                ("Subestimar x2", triage.matriz_costos(2, 1)), ("Subestimar x2, grave x2", triage.matriz_costos(2, 2)),
                ("Subestimar x3", triage.matriz_costos(3, 1)), ("Subestimar x3, grave x2", triage.matriz_costos(3, 2))]
    R["perilla"], puntos = [], []
    for nombre, costos in perillas:
        pred = oof_proba.argmax(axis=1) + 1 if costos is None else triage.decidir_categoria(oof_proba, costos)
        m = E.metricas(y_tr, pred)
        actual = costos is not None and np.array_equal(costos, COSTOS)
        R["perilla"].append({"nombre": nombre, "actual": actual, **{k: float(v) for k, v in m.items()}})
        if not nombre.startswith("Error simétrico"):
            puntos.append((nombre, m["sobretriage"], m["sens_graves"], actual))
    m_rn_tr = E.metricas(y_tr, df_tr["KTAS_RN"])
    R["perilla_enfermeros"] = {k: float(v) for k, v in m_rn_tr.items()}
    E.grafico_perilla(sorted(puntos, key=lambda p: p[1]), (m_rn_tr["sobretriage"], m_rn_tr["sens_graves"]),
                      GRAFICOS / "fig08_perilla_seguridad.png")
    R["matriz_costos"] = COSTOS.tolist()

    # ------------------------------------------------- 8. Cómo decide el modelo
    print("Importancia por permutación...")
    perm = permutation_importance(modelo, X_te, y_te, scoring=E.PUNTAJE_COSTO, n_repeats=30,
                                  random_state=SEMILLA, n_jobs=-1)
    import pandas as pd
    importancia = pd.DataFrame({"media": perm.importances_mean, "desv": perm.importances_std}, index=COL)
    R["importancia"] = {NOM[c]: {"media": float(f.media), "desv": float(f.desv)}
                        for c, f in importancia.sort_values("media", ascending=False).iterrows()}
    E.grafico_importancia(importancia, GRAFICOS / "fig14_importancia_variables.png")

    print("Dependencia parcial...")
    continuas = [("Saturation", np.arange(80, 100.1, 1)), ("HR", np.arange(40, 161, 6)), ("RR", np.arange(8, 41, 2)),
                 ("BT", np.arange(35, 40.01, 0.25)), ("Age", np.arange(15, 96, 5)), ("NRS_pain", np.arange(0, 11, 1))]
    categoricas = [("Mental", [1, 2, 3, 4], ["A", "V", "P", "U"]), ("Trauma", [0, 1], ["No", "Sí"]),
                   ("Ambulancia", [0, 1], ["No", "Sí"])]

    def p_grave(col, v):
        Xc = X.copy()
        Xc[col] = v
        return float(modelo.predict_proba(Xc)[:, :2].sum(axis=1).mean() * 100)

    R["dependencia"] = {}
    fig, ejes = plt.subplots(3, 3, figsize=(11, 8.4), sharey=True)
    for eje, (col, valores) in zip(ejes.flat[:6], continuas):
        ps = [p_grave(col, v) for v in valores]
        R["dependencia"][NOM[col]] = {"x": valores.tolist(), "p": ps}
        eje.plot(valores, ps, color=AZUL, linewidth=2)
        eje.set_title(NOM[col] if col != "NRS_pain" else "Dolor (0-10)", fontsize=10)
    for eje, (col, valores, etiquetas) in zip(ejes.flat[6:], categoricas):
        ps = [p_grave(col, v) for v in valores]
        R["dependencia"][NOM[col]] = {"x": etiquetas, "p": ps}
        eje.bar(etiquetas, ps, color=AZUL, width=0.55)
        for i, v in enumerate(ps):
            eje.text(i, v + 1.5, "%.0f %%" % v, ha="center", fontsize=8.5, color=TINTA_2)
        eje.set_title(NOM[col], fontsize=10)
    for eje in ejes.flat:
        eje.grid(axis="y", color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
    for eje in ejes[:, 0]:
        eje.set_ylabel("P(grave) promedio, %")
    ejes[0, 0].set_ylim(0, 100)
    fig.suptitle("Dependencia parcial: probabilidad promedio de paciente grave (C1-C2) al cambiar UNA variable",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    guardar(fig, "fig15_dependencia_parcial.png")

    print("Un árbol del bosque...")
    bosque = modelo.named_steps["bosque"]
    profs = [a.get_depth() for a in bosque.estimators_]
    hojas_n = [a.get_n_leaves() for a in bosque.estimators_]
    R["bosque"] = {"arboles": len(bosque.estimators_), "prof_media": float(np.mean(profs)), "prof_min": int(min(profs)),
                   "prof_max": int(max(profs)), "hojas_media": float(np.mean(hojas_n))}
    fig, eje = plt.subplots(figsize=(11, 6.2))
    plot_tree(bosque.estimators_[0], max_depth=2, feature_names=[NOM[c] for c in COL],
              class_names=["C%d" % k for k in CATS], filled=False, impurity=False, proportion=True,
              rounded=True, precision=2, fontsize=10, ax=eje)
    eje.set_title("Primeros 3 niveles del árbol N° 1 de %d (los niveles siguientes se omiten: \"(...)\")"
                  % len(bosque.estimators_))
    fig.tight_layout()
    guardar(fig, "fig16_arbol_ejemplo.png")

    print("Caso de ejemplo...")
    caso = {"fc": 70, "spo2": 100, "fr": 15, "temp": 36.6, "dolor": 6, "avpu": "A", "edad": 67,
            "trauma": 0, "ambulancia": 1}
    cat, _, probs = triage.predecir_ml(paquete, caso)
    p = np.array([probs[k] for k in CATS])
    costo_esp = p @ COSTOS
    riesgo_caso = triage.evaluar_riesgo(caso["fc"], caso["fr"], caso["spo2"], caso["temp"])
    R["caso"] = {"datos": caso, "prob": p.tolist(), "costo_esperado": costo_esp.tolist(), "categoria": int(cat),
                 "mas_probable": int(p.argmax() + 1), "riesgo": riesgo_caso,
                 "final": triage.evaluar_paciente(caso)["categoria_final"]}
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.6))
    ejes[0].bar(["C%d" % k for k in CATS], p * 100, color=AZUL, width=0.6)
    for i, v in enumerate(p * 100):
        ejes[0].text(i, v + 1.5, "%.0f %%" % v, ha="center", fontsize=9, color=TINTA)
    ejes[0].set_title("1) Probabilidad que da el bosque", fontsize=10)
    ejes[0].set_ylim(0, max(p * 100) * 1.25)
    colores = [AZUL_OSCURO if k == cat else "#86b6ef" for k in CATS]
    ejes[1].bar(["C%d" % k for k in CATS], costo_esp, color=colores, width=0.6)
    for i, v in enumerate(costo_esp):
        ejes[1].text(i, v + 0.05, coma(v, 2) + ("  ← menor" if CATS[i] == cat else ""), ha="center", fontsize=9, color=TINTA)
    ejes[1].set_title("2) Costo esperado de asignar cada categoría (menor = elegida)", fontsize=10)
    ejes[1].set_ylim(0, max(costo_esp) * 1.2)
    for eje in ejes:
        eje.grid(axis="y", color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
    fig.suptitle("Caso: 67 años, signos normales, dolor 6, alerta, sin trauma, llega en ambulancia → C%d" % cat,
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    guardar(fig, "fig17_caso_ejemplo.png")

    ejemplos = {
        "Signos normales, dolor leve": {"fc": 78, "fr": 18, "spo2": 98, "temp": 36.6, "dolor": 2, "avpu": "A", "edad": 35, "trauma": 0, "ambulancia": 0},
        "Esguince de tobillo": {"fc": 84, "fr": 18, "spo2": 99, "temp": 36.5, "dolor": 5, "avpu": "A", "edad": 24, "trauma": 1, "ambulancia": 0},
        "Fiebre y taquicardia": {"fc": 112, "fr": 22, "spo2": 95, "temp": 38.9, "dolor": 4, "avpu": "A", "edad": 58, "trauma": 0, "ambulancia": 0},
        "Hipoxemia y taquipnea": {"fc": 118, "fr": 28, "spo2": 86, "temp": 37.2, "dolor": 3, "avpu": "A", "edad": 74, "trauma": 0, "ambulancia": 1},
        "Responde solo al dolor": {"fc": 96, "fr": 20, "spo2": 94, "temp": 36.4, "dolor": 0, "avpu": "P", "edad": 81, "trauma": 0, "ambulancia": 1},
        "No responde": {"fc": 60, "fr": 12, "spo2": 92, "temp": 35.9, "dolor": 0, "avpu": "U", "edad": 70, "trauma": 0, "ambulancia": 1},
    }
    R["ejemplos"] = []
    for nombre, d in ejemplos.items():
        r = triage.evaluar_paciente(d)
        R["ejemplos"].append({"nombre": nombre, "ml": int(r["categoria_ml"]), "p_grave": float(r["prob_grave"]),
                              "riesgo": r["riesgo"], "final": int(r["categoria_final"]), "motivo": r["motivo"]})

    # ------------------------------------------------- 9. Lógica difusa
    print("Lógica difusa...")
    variables = [("Frecuencia cardíaca (lpm)", triage.fc), ("Frecuencia respiratoria (rpm)", triage.fr),
                 ("Saturación de oxígeno, SpO2 (%)", triage.spo2), ("Temperatura (°C)", triage.temp),
                 ("Salida: riesgo fisiológico (0-100)", triage.riesgo)]
    fig, ejes = plt.subplots(2, 3, figsize=(11.5, 6))
    for eje, (titulo, var) in zip(ejes.flat, variables):
        for i, (nombre, termino) in enumerate(var.terms.items()):
            eje.plot(var.universe, termino.mf, color=SERIES[i], linewidth=2, label=nombre)
        eje.set_title(titulo, fontsize=10)
        eje.set_ylim(0, 1.18)
        eje.set_ylabel("Pertenencia (0 a 1)")
        eje.grid(color=GRILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        eje.tick_params(length=0)
        eje.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   handlelength=1.2, columnspacing=0.8)
    ejes.flat[5].axis("off")
    ejes.flat[5].text(0, 0.5, "Cómo leerlo: un valor puede pertenecer\na dos conjuntos a la vez. Ejemplo:\n"
                      "FC 98 lpm es \"normal\" en 0,2 y \"alta\" en 0,3.\nLas reglas combinan estas pertenencias\n"
                      "y el resultado se convierte en un número\nde riesgo (centroide).",
                      fontsize=9.5, color=TINTA_2, va="center")
    fig.suptitle("Lógica difusa: funciones de pertenencia de las entradas y de la salida", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    guardar(fig, "fig18_funciones_pertenencia.png")

    sp = np.arange(80, 100.01, 0.5)
    fcs = np.arange(40, 181, 2)
    G_sp, G_fc = np.meshgrid(sp, fcs)
    Z = E.evaluar_riesgo_lote(G_fc.ravel(), np.full(G_fc.size, 16), G_sp.ravel(), np.full(G_fc.size, 36.6)).reshape(G_fc.shape)
    fig, eje = plt.subplots(figsize=(7.5, 4.8))
    mapa_r = LinearSegmentedColormap.from_list("azul", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"])
    malla = eje.pcolormesh(sp, fcs, Z, cmap=mapa_r, vmin=0, vmax=100, shading="nearest")
    lineas = eje.contour(sp, fcs, Z, levels=[triage.UMBRAL_RIESGO_MEDIO, triage.UMBRAL_RIESGO_ALTO],
                         colors=[TINTA_2, TINTA], linewidths=1.2)
    eje.clabel(lineas, fmt={triage.UMBRAL_RIESGO_MEDIO: "45: sube a C3", triage.UMBRAL_RIESGO_ALTO: "65: sube a C2"},
               fontsize=8.5)
    barra = fig.colorbar(malla, ax=eje, shrink=0.85)
    barra.set_label("Riesgo fisiológico (0-100)")
    barra.outline.set_visible(False)
    eje.set_xticks(range(80, 101, 2))
    eje.set_xlabel("SpO2 (%)")
    eje.set_ylabel("Frecuencia cardíaca (lpm)")
    eje.tick_params(length=0)
    eje.set_title("Superficie de riesgo difuso (FR = 16 rpm y temperatura = 36,6 °C fijas)")
    fig.tight_layout()
    guardar(fig, "fig19_superficie_riesgo.png")

    riesgo_todos = E.calcular_riesgos(df, medianas)
    graves_todos = y.to_numpy() <= 2
    R["difuso"] = {"auc_todos": float(roc_auc_score(graves_todos, riesgo_todos)),
                   "umbrales": list(actuales)}
    for u in actuales:
        marcado = riesgo_todos >= u
        R["difuso"]["u%d" % u] = {"marca_graves": float(marcado[graves_todos].mean() * 100),
                                  "no_marca_no_graves": float((~marcado[~graves_todos]).mean() * 100)}
    E.grafico_riesgo(df, riesgo_todos, *actuales, GRAFICOS / "fig20_riesgo_por_categoria.png")

    # ------------------------------------------------- 10. Validación externa NHAMCS
    print("Validación externa NHAMCS (81 mil visitas, puede tardar)...")
    nh = E.preparar_nhamcs()
    y_nh = nh["Nivel"].to_numpy()
    proba_nh = modelo.predict_proba(nh[COL])
    pred_nh = triage.decidir_categoria(proba_nh)
    riesgo_nh = E.calcular_riesgos(nh, medianas)
    pred_nh_hib = E.aplicar_hibrido(pred_nh, riesgo_nh, *actuales)
    R["nhamcs"] = {"visitas": int(len(nh)),
                   "reparto": {int(k): float(v) for k, v in (nh["Nivel"].value_counts(normalize=True) * 100).sort_index().items()},
                   "reparto_ktas": {int(k): float(v) for k, v in (y.value_counts(normalize=True) * 100).sort_index().items()},
                   "siempre_c3": {k: float(v) for k, v in E.metricas(y_nh, np.full(len(y_nh), 3)).items()},
                   "modelo": {k: float(v) for k, v in E.metricas(y_nh, pred_nh).items()},
                   "hibrido": {k: float(v) for k, v in E.metricas(y_nh, pred_nh_hib).items()},
                   "auc_ml": float(roc_auc_score(y_nh <= 2, proba_nh[:, 0] + proba_nh[:, 1])),
                   "auc_difuso": float(roc_auc_score(y_nh <= 2, riesgo_nh))}
    E.grafico_matrices([("Modelo (actual)", y_nh, pred_nh), ("Híbrido: modelo + difuso", y_nh, pred_nh_hib)],
                       "Validación externa NHAMCS, EE.UU. (n = %d visitas)" % len(nh),
                       GRAFICOS / "fig21_matrices_nhamcs.png", eje_real="Nivel asignado en EE.UU. (enfermería)")

    # ------------------------------------------------- 11. Diagrama del proceso
    pasos = [("1. Datos", "KTAS (Moon et al., 2019)\n%d pacientes, 9 variables" % len(df)),
             ("2. Limpieza", "valores imposibles → faltantes\ndolor vacío → 0"),
             ("3. División 80 / 20", "estratificada por categoría\n%d entrenamiento · %d prueba" % (len(X_tr), len(X_te))),
             ("4. Búsqueda de\nhiperparámetros", "validación cruzada (5 partes)\ncriterio: costo medio"),
             ("5. Entrenamiento final", "Random Forest, 200 árboles\ncon todo el 80 %"),
             ("6. Evaluación", "%d pacientes de prueba\nnunca vistos" % len(X_te)),
             ("7. Validación externa", "NHAMCS (EE.UU.)\n%d visitas" % len(nh)),
             ("8. Despliegue", "modelo_triage.pkl\n→ Orange Pi 5 Max")]
    fig, eje = plt.subplots(figsize=(12, 4.2))
    eje.set_xlim(0, 4)
    eje.set_ylim(0, 2)
    eje.axis("off")
    for i, (titulo, texto) in enumerate(pasos):
        fila, colu = divmod(i, 4)
        x0, y0 = colu + 0.06, 1.12 - fila * 1.05
        eje.add_patch(FancyBboxPatch((x0, y0), 0.84, 0.72, boxstyle="round,pad=0.02,rounding_size=0.06",
                                     facecolor=AZUL_CLARO if i not in (4,) else AZUL, edgecolor="none"))
        color_txt = "white" if i == 4 else TINTA
        eje.text(x0 + 0.42, y0 + 0.52, titulo, ha="center", va="center", fontsize=10, fontweight="bold", color=color_txt)
        eje.text(x0 + 0.42, y0 + 0.2, texto, ha="center", va="center", fontsize=8.5, color=color_txt if i == 4 else TINTA_2)
        if colu < 3:
            eje.annotate("", (x0 + 0.95, y0 + 0.36), (x0 + 0.86, y0 + 0.36),
                         arrowprops={"arrowstyle": "-|>", "color": TENUE, "lw": 1.5})
    eje.annotate("", (0.48, 0.86), (3.48, 1.1), arrowprops={"arrowstyle": "-|>", "color": TENUE, "lw": 1.5,
                                                             "connectionstyle": "angle,angleA=-90,angleB=180,rad=8"})
    eje.set_title("Proceso de entrenamiento y evaluación del modelo (entrenar.py)")
    fig.tight_layout()
    guardar(fig, "fig01_proceso_entrenamiento.png")

    R["versiones"] = {"sklearn": paquete["version_sklearn"], "numpy": paquete["version_numpy"],
                      "fecha_modelo": paquete["fecha"], "parametros": mejores, "semilla": SEMILLA,
                      "umbrales": list(actuales), "factores_costo": list(paquete["factores_costo"])}
    (GRAFICOS / "resultados.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float),
                                              encoding="utf-8")
    print("Listo. Verificación del modelo guardado:", R["verificacion_pkl"]["coinciden"],
          "| hiperparámetros reproducidos:", R["grilla"]["coincide_con_modelo"])


if __name__ == "__main__":
    main()
