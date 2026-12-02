"""
crear_documento.py - Arma el documento Word con las métricas y gráficos del entrenamiento.

Lee ../graficos/resultados.json y ../graficos/*.png (generados por generar_metricas.py) y crea
../Metricas_entrenamiento_IA_TRIAGE.docx. Luego, abrirlo en Word y actualizar el índice
(clic derecho sobre el índice -> Actualizar campos).
"""

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CARPETA = Path(__file__).resolve().parent.parent
GRAF = CARPETA / "graficos"
R = json.loads((GRAF / "resultados.json").read_text(encoding="utf-8"))
SALIDA = CARPETA / "Metricas_entrenamiento_IA_TRIAGE.docx"

AZUL = RGBColor(0x1E, 0x3A, 0x8A)
GRIS = RGBColor(0x52, 0x51, 0x4E)
CATS = ["1", "2", "3", "4", "5"]


def c(x, d=1):
    return ("%.*f" % (d, x)).replace(".", ",")


def pct(x, d=1):
    return c(x, d) + " %"


def miles(n):
    return "{:,}".format(int(n)).replace(",", ".")


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.59), Cm(27.94)          # tamaño carta
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin, sec.bottom_margin = Cm(2.3), Cm(2.2)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.1
for nivel, tam in [(1, 16), (2, 13), (3, 11.5)]:
    st = doc.styles["Heading %d" % nivel]
    st.font.name = "Calibri"
    fuentes = st.element.rPr.rFonts                   # quitar la fuente del tema para que use Calibri
    for atributo in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fuentes.get(qn(atributo)) is not None:
            del fuentes.attrib[qn(atributo)]
    st.font.size = Pt(tam)
    st.font.bold = True
    st.font.color.rgb = AZUL
    st.paragraph_format.space_before = Pt(16 if nivel == 1 else 10)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True

n_fig = n_tab = 0


def campo(parrafo, instruccion, texto="1"):
    """Inserta un campo de Word (número de página, índice...)."""
    for tipo, contenido in (("begin", None), ("instr", instruccion), ("separate", None), ("texto", texto), ("end", None)):
        run = parrafo.add_run()
        if tipo == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = contenido
            run._r.append(el)
        elif tipo == "texto":
            run.text = contenido
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tipo)
            run._r.append(el)


def p(texto="", negrita_inicio=None, tam=None, color=None, cursiva=False, alinear=None, despues=None):
    par = doc.add_paragraph()
    if negrita_inicio:
        r = par.add_run(negrita_inicio)
        r.bold = True
    r = par.add_run(texto)
    r.italic = cursiva
    if tam:
        for run in par.runs:
            run.font.size = Pt(tam)
    if color:
        for run in par.runs:
            run.font.color.rgb = color
    if alinear:
        par.alignment = alinear
    if despues is not None:
        par.paragraph_format.space_after = Pt(despues)
    return par


def viñeta(texto, negrita_inicio=None):
    par = doc.add_paragraph(style="List Bullet")
    if negrita_inicio:
        par.add_run(negrita_inicio).bold = True
    par.add_run(texto)
    par.paragraph_format.space_after = Pt(3)
    return par


def sombrear(celda, color):
    tcPr = celda._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def tabla(titulo, encabezados, filas, anchos, nota=None, resaltar=None, tam=9.5, centrar=True):
    """Tabla numerada con encabezado sombreado. resaltar: índices de filas en negrita.
    centrar=False deja todas las columnas alineadas a la izquierda (tablas de texto)."""
    global n_tab
    n_tab += 1
    cap = doc.add_paragraph()
    cap.add_run("Tabla %d. " % n_tab).bold = True
    cap.add_run(titulo)
    cap.paragraph_format.keep_with_next = True
    cap.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1 + len(filas), cols=len(encabezados))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, fila in enumerate([encabezados] + filas):
        for j, valor in enumerate(fila):
            celda = t.cell(i, j)
            celda.width = Cm(anchos[j])
            par = celda.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.space_before = Pt(0)
            run = par.add_run(str(valor))
            run.font.size = Pt(tam if i else tam - 1)
            if i == 0:
                run.bold = True
                sombrear(celda, "DBEAFE")
            elif resaltar and (i - 1) in resaltar:
                run.bold = True
                sombrear(celda, "F3F4F6")
            if j > 0 and centrar:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if i < len(filas):                       # mantener la tabla completa en una página
                par.paragraph_format.keep_with_next = True
        fila_xml = t.rows[i]._tr.get_or_add_trPr()
        fila_xml.append(OxmlElement("w:cantSplit"))
    if nota:
        n = doc.add_paragraph()
        r = n.add_run(nota)
        r.font.size = Pt(9)
        r.italic = True
        r.font.color.rgb = GRIS
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figura(archivo, titulo, muestra=None, leer=None, resultado=None, ancho=16.0):
    """Figura numerada con tres textos cortos: qué muestra, cómo leerla y qué resultado da."""
    global n_fig
    n_fig += 1
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True
    par.add_run().add_picture(str(GRAF / archivo), width=Cm(ancho))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run("Figura %d. " % n_fig)
    r.bold = True
    r.font.size = Pt(9.5)
    r = cap.add_run(titulo)
    r.font.size = Pt(9.5)
    r.font.color.rgb = GRIS
    for etiqueta, texto in (("Qué muestra: ", muestra), ("Cómo leerlo: ", leer), ("Resultado: ", resultado)):
        if texto:
            p(texto, negrita_inicio=etiqueta, despues=4)
    return n_fig


def fila_metricas(nombre, m, auc=None):
    return [nombre, pct(m["exactitud"]), pct(m["sens_graves"]), pct(m["subtriage"]), pct(m["sobretriage"]),
            c(m["kappa"], 2), c(m["costo"], 2)]


ENC_M = ["Sistema", "Exactitud", "Detección C1-C2", "Subtriage", "Sobretriage", "Kappa pond.", "Costo medio"]
ANCHO_M = [4.2, 1.85, 2.0, 1.95, 2.2, 1.75, 1.75]

pr = R["prueba"]
ML = pr["Modelo con matriz de costos (actual)"]
RN = pr["Enfermeros del estudio"]
HIB = pr["Híbrido: modelo + lógica difusa (actual)"]
MP = pr["Modelo: categoría más probable"]
D = R["datos"]
CV = R["curva_validacion"]
CA = R["curva_aprendizaje"]
CT = R["curva_arboles"]
ROC = R["roc"]
CASO = R["caso"]
NH = R["nhamcs"]
DIF = R["difuso"]

# ============================================================================== Portada
for _ in range(5):
    doc.add_paragraph()
p("SISTEMA TRIAGE", tam=13, color=GRIS, alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=4)
t = p("Entrenamiento y evaluación del modelo de inteligencia artificial", tam=24, color=AZUL,
      alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=10)
t.runs[0].bold = True
p("Métricas, datos y gráficos del proceso de entrenamiento", tam=14, color=GRIS,
  alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=40)
p("Proyecto de título", tam=12, alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=2)
p("Benjamin Alejandro Jara Escobar", tam=12, alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=2)
p("28 de noviembre de 2026", tam=12, alinear=WD_ALIGN_PARAGRAPH.CENTER, despues=60)
p("Todas las cifras de este documento se calcularon sobre el modelo que funciona en el tótem "
  "(modelo_triage.pkl, entrenado el 11-10-2026, scikit-learn %s), con los mismos datos, la misma "
  "división y la misma semilla (%d) que su entrenamiento original. Las métricas recalculadas coinciden con "
  "las guardadas dentro del modelo." % (R["versiones"]["sklearn"], R["versiones"]["semilla"]),
  tam=9.5, color=GRIS, cursiva=True, alinear=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ============================================================================== Índice
p("Índice", tam=16, color=AZUL).runs[0].bold = True
campo(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Clic derecho → Actualizar campos para ver el índice.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# encabezado y pie (no se muestran en la portada)
sec.different_first_page_header_footer = True
cab = sec.header.paragraphs[0]
r = cab.add_run("Sistema TRIAGE · Entrenamiento y evaluación del modelo de IA")
r.font.size = Pt(8.5)
r.font.color.rgb = GRIS
pie = sec.footer.paragraphs[0]
pie.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = pie.add_run("Página ")
r.font.size = Pt(8.5)
campo(pie, "PAGE")

# ============================================================================== 1. Resumen
doc.add_heading("1. Resumen", 1)
p("El módulo de inteligencia artificial de TRIAGE sugiere una categoría de urgencia (C1 a C5) a partir de "
  "9 datos del paciente. Su núcleo es un modelo Random Forest entrenado con %s pacientes reales del estudio "
  "KTAS, cuya categoría correcta fue asignada por expertos. Este documento muestra con qué datos se entrenó, "
  "cómo se entrenó, qué tan bien funciona y cómo toma sus decisiones." % miles(D["pacientes"]))
tabla("Indicadores principales en el conjunto de prueba (%d pacientes que el modelo nunca vio)." % D["division"]["prueba"],
      ["Indicador", "Modelo actual", "Híbrido (modelo + difuso)", "Enfermeros del estudio"],
      [["Exactitud (categoría exacta)", pct(ML["exactitud"]), pct(HIB["exactitud"]), pct(RN["exactitud"])],
       ["Detección de pacientes graves (C1-C2)", pct(ML["sens_graves"]), pct(HIB["sens_graves"]), pct(RN["sens_graves"])],
       ["Subtriage (menos urgente de lo real)", pct(ML["subtriage"]), pct(HIB["subtriage"]), pct(RN["subtriage"])],
       ["Sobretriage (más urgente de lo real)", pct(ML["sobretriage"]), pct(HIB["sobretriage"]), pct(RN["sobretriage"])],
       ["Kappa ponderado (0 = azar, 1 = perfecto)", c(ML["kappa"], 2), c(HIB["kappa"], 2), c(RN["kappa"], 2)],
       ["AUC para separar graves de no graves", c(ROC["auc_ml"], 2), "—", "—"]],
      [6.6, 3.0, 3.6, 3.4],
      nota="Los enfermeros del estudio conocían el motivo de consulta y examinaron al paciente; el modelo no.")
p("Lo más importante:", negrita_inicio=None).runs[0].bold = True
viñeta(" el modelo está diseñado para no subestimar la gravedad. Su subtriage (%s) es menor que el de los enfermeros "
       "(%s), a cambio de sobrecategorizar al %s de los pacientes." % (pct(ML["subtriage"]), pct(RN["subtriage"]),
                                                                       pct(ML["sobretriage"])), "Prioriza la seguridad:")
viñeta(" en entrenamiento acierta ~%s %% y en validación ~%s %%. Agregar más pacientes o más árboles mejora poco "
       "(sección 4): el límite está en la información que entregan las 9 variables, sin el motivo de consulta."
       % (c(CV["exactitud_ent"]["media"][1], 0), c(CV["exactitud_val"]["media"][1], 0)), "Aprende, pero con un techo:")
viñeta(" nivel de conciencia (AVPU), trauma, llegada en ambulancia y dolor concentran lo que usa el modelo (sección 7).",
       "Variables decisivas:")
viñeta(" en %s visitas de urgencias de EE.UU. la exactitud baja a %s y la detección de graves a %s (sección 9)."
       % (miles(NH["visitas"]), pct(NH["modelo"]["exactitud"]), pct(NH["modelo"]["sens_graves"])),
       "Validación externa:")

# ============================================================================== 2. Qué se entrenó
doc.add_heading("2. Qué se entrenó y cómo", 1)
doc.add_heading("2.1 Componentes del módulo de IA", 2)
p("El módulo tiene cuatro piezas. Solo una, el Random Forest, aprende de los datos; las otras tres son reglas "
  "diseñadas y luego ajustadas con los mismos datos.")
tabla("Componentes del módulo de inteligencia artificial (archivo triage.py).",
      ["Componente", "¿Se entrena?", "Qué hace"],
      [["Random Forest (200 árboles de decisión)", "Sí, con datos", "Con los 9 datos del paciente entrega la probabilidad de cada categoría C1 a C5."],
       ["Matriz de costos", "No (regla)", "Elige la categoría con menor costo esperado: subestimar se castiga más que sobrestimar."],
       ["Lógica difusa (Mamdani)", "No (reglas expertas)", "Con FC, FR, SpO2 y temperatura calcula un riesgo fisiológico de 0 a 100."],
       ["Regla híbrida", "No (umbrales ajustados)", "Si el riesgo es ≥ 65 sube la categoría al menos a C2; si es ≥ 45, al menos a C3. Nunca la baja."]],
      [4.6, 2.6, 9.4], centrar=False)
doc.add_heading("2.2 Variables de entrada", 2)
tabla("Las 9 variables del modelo y de dónde salen en el tótem.",
      ["Variable", "Origen en el tótem", "Columna del KTAS"],
      [["Edad (años)", "Operador", "Age"],
       ["Frecuencia cardíaca, FC (lpm)", "Sensor MAX30102 (dedo)", "HR"],
       ["Frecuencia respiratoria, FR (rpm)", "Estimada de la señal del pulso (MAX30102)", "RR"],
       ["Temperatura (°C)", "Sensor MLX90632 (frente)", "BT"],
       ["Saturación de oxígeno, SpO2 (%)", "Sensor MAX30102 (dedo)", "Saturation"],
       ["Dolor (0 a 10)", "Operador", "NRS_pain"],
       ["Conciencia AVPU (A=1, V=2, P=3, U=4)", "Operador", "Mental"],
       ["Trauma o lesión (sí / no)", "Operador", "Injury (2 = sí)"],
       ["Llegada en ambulancia (sí / no)", "Operador", "Arrival mode (2 o 4 = sí)"]],
      [6.2, 6.4, 4.0], centrar=False)
doc.add_heading("2.3 Proceso de entrenamiento", 2)
figura("fig01_proceso_entrenamiento.png", "Etapas del entrenamiento y la evaluación (programa entrenar.py).",
       muestra="el camino desde los datos crudos hasta el archivo del modelo que se copia a la Orange Pi.",
       leer="las etapas 1 a 5 construyen el modelo; las etapas 6 y 7 lo evalúan con pacientes que nunca vio. "
            "El 20 % de prueba se separa al inicio y no se usa para nada más hasta la evaluación final.")
doc.add_heading("2.4 Configuración final del modelo", 2)
v = R["versiones"]
b = R["bosque"]
tabla("Configuración del modelo que funciona en el tótem.",
      ["Parámetro", "Valor"],
      [["Algoritmo", "Random Forest (scikit-learn %s), 200 árboles" % v["sklearn"]],
       ["Profundidad máxima (max_depth)", "Sin límite (elegido por validación cruzada)"],
       ["Mínimo de pacientes por hoja (min_samples_leaf)", "%d (elegido por validación cruzada)" % v["parametros"]["min_samples_leaf"]],
       ["Tamaño real de los árboles", "Profundidad media %s (entre %d y %d); %s hojas en promedio"
        % (c(b["prof_media"]), b["prof_min"], b["prof_max"], c(b["hojas_media"], 0))],
       ["Datos faltantes", "Se reemplazan por la mediana del entrenamiento"],
       ["Criterio de entrenamiento", "Costo medio (ver sección 5)"],
       ["Matriz de costos", "Subestimar x%d; x%d adicional si el paciente es C1-C2" % tuple(v["factores_costo"])],
       ["Umbrales de la regla híbrida", "Riesgo ≥ %d → C2; riesgo ≥ %d → C3" % tuple(v["umbrales"])],
       ["Semilla del azar", "%d (mismos resultados en cada ejecución)" % v["semilla"]],
       ["Fecha de entrenamiento", "11-10-2026, 03:18"]],
      [6.6, 10.0], centrar=False)

# ============================================================================== 3. Datos
doc.add_heading("3. Datos de entrenamiento", 1)
doc.add_heading("3.1 Origen y distribución", 2)
p("Se usó el conjunto de datos publicado como material suplementario del estudio de Moon et al. (2019, PLoS ONE) "
  "sobre la escala coreana de triage KTAS: %s pacientes adultos de urgencias. Para cada paciente trae los "
  "signos vitales, los datos de ingreso y dos categorías: la asignada por un panel de expertos (KTAS_expert, "
  "usada como respuesta correcta) y la asignada por la enfermería en el momento (KTAS_RN, usada solo como "
  "referencia de comparación)." % miles(D["pacientes"]))
figura("fig02_distribucion_categorias.png", "Cantidad de pacientes por categoría experta.",
       resultado="las categorías están desbalanceadas: C3 y C4 suman el %s de los pacientes, y C1 tiene solo %d "
                 "(%s). Por eso las métricas de C1 son las más inciertas del documento."
                 % (pct((D["conteo"]["3"] + D["conteo"]["4"]) / D["pacientes"] * 100), D["conteo"]["1"],
                    pct(D["conteo"]["1"] / D["pacientes"] * 100)))
doc.add_heading("3.2 Limpieza y datos faltantes", 2)
viñeta(" %d pacientes tenían signos vitales \"no medibles\" (paro, reanimación); %d de ellos eran C1. Se tratan como faltantes."
       % (D["no_medible"], D["no_medible_c1"]), "Signos no medibles:")
viñeta(" %d valor de SpO2 fuera del rango posible se convirtió en faltante." % D["imposibles"]["Saturation"],
       "Valores imposibles:")
viñeta(" %d pacientes sin dolor tenían la escala vacía; se registraron como 0." % D["dolor_cero"], "Dolor:")
viñeta(" todos los faltantes se reemplazan por la mediana calculada solo con el 80 % de entrenamiento.",
       "Relleno:")
f = D["faltantes"]
tabla("Porcentaje de datos faltantes por variable, después de la limpieza.",
      ["Edad", "FC", "FR", "Temp.", "SpO2", "Dolor", "AVPU", "Trauma", "Ambulancia"],
      [[pct(f[k]) for k in ["Edad", "FC", "FR", "Temperatura", "SpO2", "Dolor", "Conciencia (AVPU)", "Trauma",
                            "Llegada en ambulancia"]]],
      [1.7] * 7 + [1.8, 2.2], nota="La SpO2 falta en más de la mitad de los pacientes: el modelo aprende poco de ella.")
doc.add_heading("3.3 Cómo se diferencian las categorías en los datos", 2)
figura("fig03_variables_por_categoria.png", "Distribución de cada variable numérica según la categoría experta.",
       leer="cada caja contiene al 50 % central de los pacientes de esa categoría y la línea interior es la mediana. "
            "Si las cajas de dos categorías se superponen mucho, esa variable no sirve para distinguirlas.",
       resultado="solo C1 se separa con claridad (FR más alta, SpO2 más baja, mayor edad). Entre C2 y C5 los "
                 "signos vitales son casi iguales; esto explica por qué el modelo no puede acertar más con ellos.")
m = D["medianas"]
bi = D["binarias"]
filas = [[nombre] + [c(m[nombre][k], 1 if nombre in ("Temperatura",) else 0) for k in CATS]
         for nombre in ["Edad", "FC", "FR", "SpO2", "Temperatura", "Dolor"]]
filas += [[nombre] + [pct(bi[nombre][k], 0) for k in CATS] for nombre in bi]
tabla("Mediana de cada variable numérica y porcentaje de las variables sí/no, por categoría experta.",
      ["Variable", "C1", "C2", "C3", "C4", "C5"], filas, [6.1, 2.1, 2.1, 2.1, 2.1, 2.1],
      nota="Las variables sí/no sí separan las categorías: el %s de los C1 no está alerta y el %s llega en "
           "ambulancia, frente al %s y %s de los C4." % (pct(bi["AVPU distinto de A (%)"]["1"], 0),
                                                         pct(bi["Llegada en ambulancia (%)"]["1"], 0),
                                                         pct(bi["AVPU distinto de A (%)"]["4"], 0),
                                                         pct(bi["Llegada en ambulancia (%)"]["4"], 0)))
doc.add_heading("3.4 División en entrenamiento y prueba", 2)
dv = D["division"]
p("Antes de entrenar, el %s se separó como conjunto de prueba. La división es estratificada: cada categoría "
  "mantiene la misma proporción en ambos grupos." % "20 %")
tabla("Pacientes por categoría en cada conjunto.",
      ["Conjunto", "C1", "C2", "C3", "C4", "C5", "Total"],
      [["Entrenamiento (80 %)"] + [dv["conteo_ent"][k] for k in CATS] + [dv["entrenamiento"]],
       ["Prueba (20 %)"] + [dv["conteo_pru"][k] for k in CATS] + [dv["prueba"]]],
      [4.6, 1.9, 1.9, 1.9, 1.9, 1.9, 2.5],
      nota="Con solo 5 pacientes C1 y 49 graves (C1-C2) en prueba, las cifras de detección tienen un margen "
           "de error de unos ±13 puntos porcentuales.")

# ============================================================================== 4. Proceso de entrenamiento
doc.add_heading("4. Cómo aprendió el modelo", 1)
p("Una red neuronal (por ejemplo, en TensorFlow) aprende de a poco: recorre los datos muchas veces (épocas) y "
  "se grafica cómo baja su error en cada pasada. Un Random Forest no aprende por épocas: construye árboles de "
  "decisión y los combina. Los gráficos equivalentes son las cuatro curvas de esta sección, que muestran el "
  "error en entrenamiento y en validación al cambiar la complejidad del bosque, la cantidad de pacientes y la "
  "cantidad de árboles.")
p("Todas usan validación cruzada de 5 partes: el 80 % de entrenamiento se divide en 5 grupos; se entrena con 4 y "
  "se mide con el quinto, 5 veces. La línea es el promedio y la banda sombreada, la variación entre las 5 "
  "repeticiones. El criterio principal es el costo medio (puntos de error por paciente; sección 5).")
doc.add_heading("4.1 Búsqueda de hiperparámetros", 2)
g = R["grilla"]
mejor = next(x for x in g["filas"] if x["max_depth"] is None and x["min_samples_leaf"] == 2)
figura("fig04_busqueda_hiperparametros.png", "Costo medio en validación cruzada de las 12 combinaciones probadas.",
       muestra="los hiperparámetros son ajustes que se fijan antes de entrenar. Se probaron 12 combinaciones de "
               "profundidad máxima de los árboles y de mínimo de pacientes por hoja.",
       resultado="la mejor combinación fue sin límite de profundidad y 2 pacientes por hoja, con costo medio "
                 "%s ± %s. Las diferencias entre las mejores opciones son menores que esa variación, por lo que "
                 "varias configuraciones habrían funcionado parecido." % (c(mejor["costo_val"], 3), c(mejor["desv_val"], 3)))
doc.add_heading("4.2 Sobreajuste: entrenamiento frente a validación", 2)
figura("fig05_curva_validacion.png", "Error en entrenamiento y en validación según el mínimo de pacientes por hoja.",
       muestra="el equivalente a la curva de error de TensorBoard. Con pocas personas por hoja los árboles son "
               "muy detallados; con muchas, son simples.",
       leer="la línea azul es el error con los mismos pacientes con que se entrenó; la naranja, con pacientes que "
            "no vio. Cuando la azul es mucho mejor que la naranja, el modelo está memorizando (sobreajuste).",
       resultado="con 1 paciente por hoja el modelo acierta el %s de los pacientes que ya vio, pero solo el %s de los "
                 "nuevos: memoriza. Con 2 por hoja se logra el mejor costo en validación (%s). Con hojas más grandes "
                 "empeoran ambas curvas: el modelo se vuelve demasiado simple (subajuste)."
                 % (pct(CV["exactitud_ent"]["media"][0]), pct(CV["exactitud_val"]["media"][0]), c(CV["costo_val"]["media"][1], 3)))
doc.add_heading("4.3 Curva de aprendizaje", 2)
figura("fig06_curva_aprendizaje.png", "Error según la cantidad de pacientes usados para entrenar.",
       muestra="qué pasa si el modelo se entrena con menos pacientes (desde %d hasta %d)." % (CA["x"][0], CA["x"][-1]),
       resultado="el costo en validación baja de %s a %s y la exactitud sube de %s a %s. La mejora es rápida hasta unos "
                 "250 pacientes y después se aplana, mientras la distancia con entrenamiento se mantiene. Conseguir más "
                 "pacientes del mismo tipo mejoraría poco; mejoraría más agregar información nueva, como el motivo de consulta."
                 % (c(CA["costo_val"]["media"][0], 2), c(CA["costo_val"]["media"][-1], 2),
                    pct(CA["exactitud_val"]["media"][0]), pct(CA["exactitud_val"]["media"][-1])))
doc.add_heading("4.4 Entrenamiento progresivo: número de árboles", 2)
i50, i200 = CT["x"].index(50), CT["x"].index(200)
figura("fig07_curva_arboles.png", "Error al ir agregando árboles al bosque, de 1 a 300.",
       muestra="es lo más parecido a ver \"entrenar\" el bosque: se agregan árboles de a poco y se mide el error.",
       resultado="un solo árbol tiene costo %s en validación; con 50 árboles baja a %s y con 200 a %s. De 200 a 300 "
                 "casi no cambia (%s), por lo que 200 árboles es suficiente."
                 % (c(CT["costo_val"]["media"][0], 2), c(CT["costo_val"]["media"][i50], 2),
                    c(CT["costo_val"]["media"][i200], 2), c(CT["costo_val"]["media"][-1], 2)))
doc.add_heading("4.5 Evolución del modelo durante el proyecto", 2)
tabla("Versiones del modelo y su rendimiento en el conjunto de prueba (modelo ML solo).",
      ["Versión", "Cambio", "Exactitud", "Detección C1-C2", "Subtriage", "Sobretriage", "Kappa"],
      [["1", "7 variables; clases balanceadas; elegir la categoría más probable", "33,5 %", "44,9 %", "40,2 %", "26,4 %", "0,32"],
       ["2", "Sin balanceo; matriz de costos; ajuste por costo medio", "39,8 %", "63,3 %", "7,1 %", "53,1 %", "0,24"],
       ["3 (actual)", "+ trauma y llegada en ambulancia (9 variables)", pct(ML["exactitud"]), pct(ML["sens_graves"]),
        pct(ML["subtriage"]), pct(ML["sobretriage"]), c(ML["kappa"], 2)]],
      [1.6, 5.6, 1.7, 1.9, 1.8, 2.1, 1.3], resaltar=[2],
      nota="Versiones 1 y 2: Documento técnico del módulo de IA (12-10-2026), sección 9.2. Las 7 variables "
           "iniciales eran edad, FC, FR, temperatura, SpO2, dolor y AVPU.")

# ============================================================================== 5. Matriz de costos
doc.add_heading("5. La regla de decisión: matriz de costos", 1)
p("El bosque no entrega una categoría, sino una probabilidad para cada una. Elegir simplemente la más probable "
  "trata igual todos los errores, pero en triage no es lo mismo: subestimar a un paciente grave es mucho peor "
  "que sobrestimar a uno leve. Por eso se asigna un costo a cada tipo de error y se elige la categoría de menor "
  "costo esperado:")
p("costo esperado de asignar Cj = Σ  P(el paciente es Ci) × costo(Ci → Cj)", alinear=WD_ALIGN_PARAGRAPH.CENTER,
  cursiva=True)
mc = R["matriz_costos"]
tabla("Matriz de costos actual: puntos de error de asignar cada categoría (columnas) a un paciente de cada categoría real (filas).",
      ["Real \\ Asignada", "C1", "C2", "C3", "C4", "C5"],
      [["C%d" % (i + 1)] + [c(x, 0) for x in fila] for i, fila in enumerate(mc)],
      [3.6, 2.4, 2.4, 2.4, 2.4, 2.4],
      nota="Sobrestimar 1 nivel = 1 punto. Subestimar 1 nivel = 2 puntos, y 4 si el paciente era C1-C2. "
           "El costo medio es el promedio de estos puntos en todos los pacientes: es la métrica con que se entrenó el modelo.")
doc.add_heading("5.1 La perilla de seguridad", 2)
figura("fig08_perilla_seguridad.png", "Detección de graves frente a sobretriage para distintas matrices de costos (validación cruzada).",
       muestra="cada punto es una forma distinta de castigar los errores. Moverse a la derecha y arriba detecta "
               "más graves, pero sobrecategoriza a más pacientes.",
       resultado="la matriz actual detecta el %s de los graves con %s de sobretriage. Castigar más (subestimar x3, "
                 "grave x2) llega al %s de detección, pero sobrecategoriza a más de la mitad (%s)."
                 % (pct(next(x for x in R["perilla"] if x["actual"])["sens_graves"]),
                    pct(next(x for x in R["perilla"] if x["actual"])["sobretriage"]),
                    pct(R["perilla"][-1]["sens_graves"]), pct(R["perilla"][-1]["sobretriage"])))
filas = [fila_metricas(x["nombre"] + ("  ← actual" if x["actual"] else ""), x) for x in R["perilla"]]
filas.append(fila_metricas("Referencia: enfermeros del estudio", R["perilla_enfermeros"]))
tabla("Métricas de cada matriz de costos en validación cruzada (1.013 pacientes de entrenamiento).",
      ENC_M, filas, ANCHO_M, resaltar=[3])
doc.add_heading("5.2 Efecto de la matriz en el conjunto de prueba", 2)
figura("fig09_matrices_costo.png", "Matrices de confusión del mismo bosque: eligiendo la más probable y con la matriz de costos.",
       leer="filas = categoría real; columnas = categoría asignada. La diagonal son los aciertos; a la derecha de "
            "la diagonal, pacientes puestos menos urgentes de lo real (subtriage); a la izquierda, más urgentes (sobretriage).",
       resultado="eligiendo la más probable, la exactitud es mayor (%s) pero el %s de los pacientes queda subestimado "
                 "y solo se detecta el %s de los graves. Con la matriz, el subtriage baja a %s y la detección sube a "
                 "%s, a cambio de menos exactitud (%s)."
                 % (pct(MP["exactitud"]), pct(MP["subtriage"]), pct(MP["sens_graves"]), pct(ML["subtriage"]),
                    pct(ML["sens_graves"]), pct(ML["exactitud"])))

# ============================================================================== 6. Resultados
doc.add_heading("6. Resultados en el conjunto de prueba", 1)
p("Estas son las cifras más importantes para evaluar el modelo, porque se miden con %d pacientes que no "
  "participaron en ninguna etapa del entrenamiento." % D["division"]["prueba"])
tabla("Métricas en el conjunto de prueba.", ENC_M,
      [fila_metricas(k, v) for k, v in pr.items()], ANCHO_M, resaltar=[3, 4],
      nota="\"Responder siempre C3\" es una referencia mínima: un sistema que no mira al paciente.")
doc.add_heading("6.1 Matrices de confusión", 2)
figura("fig10_matrices_prueba.png", "Matrices de confusión de los enfermeros, del modelo y del sistema híbrido.",
       resultado="los enfermeros concentran casi todo en la diagonal. El modelo detecta 4 de los 5 C1 y 29 de los "
                 "44 C2, pero desplaza a muchos C3 y C4 hacia categorías más urgentes. La lógica difusa cambia "
                 "muy pocos casos en estos datos.")
doc.add_heading("6.2 Métricas por categoría", 2)
pcl = R["por_clase"]["Modelo con matriz de costos (actual)"]
rn = R["por_clase"]["Enfermeros del estudio"]
figura("fig11_metricas_por_categoria.png", "Precisión, sensibilidad y F1 del modelo para cada categoría.",
       leer="precisión: de los que el modelo puso en esa categoría, % que realmente lo era. Sensibilidad: de los que "
            "realmente eran de esa categoría, % que el modelo encontró. F1: promedio armónico de ambas.",
       resultado="C2 tiene buena sensibilidad (%s) pero baja precisión (%s): el modelo pone en C2 a muchos que no lo "
                 "son. C4 es lo contrario. El modelo nunca asigna C5: la matriz de costos siempre prefiere una "
                 "categoría más urgente cuando hay duda." % (pct(pcl["recall"][1], 0), pct(pcl["precision"][1], 0)))
tabla("Precisión y sensibilidad por categoría: modelo actual y enfermeros del estudio.",
      ["Categoría", "Pacientes", "Precisión modelo", "Sensibilidad modelo", "Precisión enfermeros", "Sensibilidad enfermeros"],
      [["C%d" % (i + 1), pcl["soporte"][i], pct(pcl["precision"][i], 0), pct(pcl["recall"][i], 0),
        pct(rn["precision"][i], 0), pct(rn["recall"][i], 0)] for i in range(5)],
      [2.0, 2.0, 3.1, 3.2, 3.1, 3.2])
doc.add_heading("6.3 Cuánto se aleja la decisión de la respuesta correcta", 2)
e = R["error"]["Modelo con matriz de costos (actual)"]
figura("fig12_distribucion_error.png", "Distribución de la diferencia entre la categoría asignada y la real.",
       muestra="para cada paciente se resta la categoría real a la asignada: 0 es acierto; los negativos (azul) son "
               "pacientes puestos más urgentes; los positivos (rojo), menos urgentes.",
       resultado="el modelo acierta el %s; se equivoca hacia más urgente en el %s (casi siempre por 1 nivel: %s) y "
                 "hacia menos urgente en el %s. Sus errores se cargan al lado seguro, al revés que los enfermeros, "
                 "que aciertan más pero cuyos errores van más hacia el subtriage."
                 % (pct(e["0"]), pct(e["-1"] + e["-2"] + e["-3"] + e["-4"]), pct(e["-1"]), pct(e["1"] + e["2"] + e["3"] + e["4"])))
doc.add_heading("6.4 Curva ROC para pacientes graves", 2)
pm = ROC["punto_modelo"]
pe = ROC["punto_enfermeros"]
figura("fig13_curva_roc.png", "Curva ROC: capacidad de separar pacientes graves (C1-C2) del resto.",
       leer="cada punto de la curva es un umbral distinto. Arriba a la izquierda es mejor: detecta muchos graves "
            "con pocas falsas alarmas. El AUC resume la curva: 0,5 es azar y 1 es perfecto.",
       resultado="el modelo tiene AUC %s. Su punto de operación actual detecta el %s de los graves con %s de falsas "
                 "alarmas; los enfermeros, el %s con %s. La lógica difusa sola separa poco (AUC %s en prueba; %s "
                 "en el KTAS completo)." % (c(ROC["auc_ml"], 2), pct(pm[1]), pct(pm[0]), pct(pe[1]), pct(pe[0]),
                                            c(ROC["auc_difuso"], 2), c(DIF["auc_todos"], 2)))

# ============================================================================== 7. Cómo decide
doc.add_heading("7. Cómo toma las decisiones el modelo", 1)
doc.add_heading("7.1 Importancia de cada variable", 2)
imp = R["importancia"]
figura("fig14_importancia_variables.png", "Importancia por permutación en el conjunto de prueba.",
       muestra="cuánto empeora el modelo si se desordena al azar una variable (30 repeticiones). Si empeora "
               "mucho, el modelo depende de ella.",
       resultado="AVPU, trauma, llegada en ambulancia y dolor son las que más usa. FC, FR y temperatura casi no "
                 "aportan al modelo en estos datos (efecto cercano a cero); por eso la lógica difusa es la encargada "
                 "de reaccionar ante signos vitales en zona de peligro.")
tabla("Aumento del costo medio al desordenar cada variable (mayor = más importante).",
      ["Variable", "Aumento del costo medio"],
      [[k, "%s ± %s" % (c(x["media"], 3), c(x["desv"], 3))] for k, x in imp.items()], [7, 5])
doc.add_heading("7.2 Efecto de cada variable sobre la probabilidad de gravedad", 2)
dp = R["dependencia"]
figura("fig15_dependencia_parcial.png", "Dependencia parcial: probabilidad promedio de paciente grave al cambiar una sola variable.",
       muestra="a los %s pacientes se les fija una variable en un valor (por ejemplo, todos con SpO2 = 85) sin "
               "cambiar lo demás, y se promedia la probabilidad de C1 + C2 que da el modelo." % miles(D["pacientes"]),
       resultado="pasar de alerta (A) a no responde (U) sube la probabilidad de gravedad de %s a %s; llegar en "
                 "ambulancia, de %s a %s; una FR de 28 o más, de %s a %s; un dolor de 8 o más, a más del %s. "
                 "Haber sufrido trauma la baja (de %s a %s), porque en el KTAS los traumas eran sobre todo C4."
                 % (pct(dp["Conciencia (AVPU)"]["p"][0], 0), pct(dp["Conciencia (AVPU)"]["p"][3], 0),
                    pct(dp["Llegada en ambulancia"]["p"][0], 0), pct(dp["Llegada en ambulancia"]["p"][1], 0),
                    pct(dp["FR"]["p"][3], 0), pct(dp["FR"]["p"][10], 0), pct(dp["Dolor"]["p"][8], 0),
                    pct(dp["Trauma"]["p"][0], 0), pct(dp["Trauma"]["p"][1], 0)))
doc.add_heading("7.3 Un árbol del bosque", 2)
figura("fig16_arbol_ejemplo.png", "Los 3 primeros niveles del árbol N° 1 de los 200 del bosque.",
       leer="cada caja es una pregunta (por ejemplo, \"Edad <= 47,05\"); si la respuesta es sí (True) se sigue a la "
            "izquierda. samples = % de pacientes que llegan a esa caja; value = proporción de C1, C2, C3, C4 y C5 "
            "entre ellos; class = la categoría más frecuente. AVPU <= 1,5 significa \"alerta\".",
       resultado="cada árbol hace en promedio %s preguntas seguidas hasta llegar a una respuesta. El bosque "
                 "promedia las probabilidades de sus 200 árboles; por eso ningún árbol por sí solo explica la "
                 "decisión final." % c(R["bosque"]["prof_media"]))
doc.add_heading("7.4 Un caso explicado paso a paso", 2)
pc_ = CASO["prob"]
ce = CASO["costo_esperado"]
figura("fig17_caso_ejemplo.png", "Decisión del modelo para un paciente de prueba en el tótem.",
       muestra="el caso que se observó al probar la interfaz: 67 años, FC 70, SpO2 100 %, FR 15, temperatura 36,6 °C, "
               "dolor 6, alerta, sin trauma y llegada en ambulancia.",
       leer="1) el bosque reparte la probabilidad entre las categorías; 2) con la matriz de costos se calcula el "
            "costo esperado de asignar cada una, y se elige la de menor costo.",
       resultado="el bosque da C2 %s, C3 %s y C4 %s. El menor costo esperado es C2 (%s, frente a %s de C3), así que "
                 "asigna C2. Aquí C2 es también la más probable: el bosque aprendió que llegar en ambulancia, tener "
                 "más de 60 años y dolor moderado se asocia a C2 (en el KTAS, el %s de los C2 llegó en ambulancia). "
                 "La lógica difusa da riesgo %s (signos normales) y no cambia nada. Como el modelo no conoce el motivo "
                 "de consulta, este caso probablemente sea sobretriage."
                 % (pct(pc_[1] * 100, 0), pct(pc_[2] * 100, 0), pct(pc_[3] * 100, 0), c(ce[1], 2), c(ce[2], 2),
                    pct(bi["Llegada en ambulancia (%)"]["2"], 0), c(CASO["riesgo"])))
tabla("Seis pacientes de ejemplo (banco de pruebas de triage.py).",
      ["Caso", "Categoría del modelo", "P(grave)", "Riesgo difuso", "Categoría final"],
      [[x["nombre"], "C%d" % x["ml"], pct(x["p_grave"] * 100, 0), c(x["riesgo"]), "C%d" % x["final"]] for x in R["ejemplos"]],
      [5.6, 3.2, 2.3, 2.6, 2.9])
doc.add_heading("7.5 El bosque por dentro: el mismo caso visto árbol por árbol", 2)
p("Un bosque de 200 árboles no cabe en un solo dibujo. Las cuatro figuras siguientes lo muestran por partes, "
  "con el mismo paciente de la figura anterior (67 años, dolor 6, llegada en ambulancia). Se generan con el "
  "programa Visualizacion bosque\\ver_bosque.py, que abre el modelo del tótem sin reentrenarlo.")
figura("fig17a_votos_arboles.png", "Respuesta de cada uno de los 200 árboles para el paciente de ejemplo.",
       muestra="cada cuadrito es un árbol, pintado con la categoría a la que le da más probabilidad.",
       leer="el bosque no cuenta votos: promedia las probabilidades de los 200 árboles. Ese promedio (derecha) es "
            "lo que recibe la matriz de costos.",
       resultado="94 árboles prefieren C2, 63 prefieren C3 y 43 prefieren C4; ninguno C1 ni C5. Los árboles no "
                 "están de acuerdo, y eso es lo buscado: los errores de unos se compensan con los aciertos de otros.")
figura("fig17b_recorrido_paciente.png", "Preguntas que el árbol N° 1 le hace al paciente de ejemplo.", ancho=12.5,
       leer="es una cadena de condiciones de sí o no, como un if/else; el programa las armó solo a partir de los datos.",
       resultado="tras 7 preguntas (edad, conciencia, FC, dos de SpO2, edad otra vez y ambulancia) el paciente llega a "
                 "una hoja donde todos los pacientes de entrenamiento eran C2. Este árbol nunca le preguntó por el dolor; "
                 "otros árboles sí lo hacen.")
figura("fig17c_arbol_completo.png", "Forma completa del árbol N° 1: 208 hojas y 20 niveles.",
       muestra="cada punto es una pregunta o una hoja, coloreado según la categoría que predomina en ese punto. La "
               "línea negra es el recorrido del paciente de la figura anterior.",
       resultado="un solo árbol ya es demasiado grande para leerlo; el modelo tiene 200 de este tamaño. Por eso, para "
                 "explicar sus decisiones se usan la importancia de variables y los casos de ejemplo, no los árboles.")
figura("fig17d_como_son_arboles.png", "Primera pregunta, cantidad de hojas y niveles de los 200 árboles.",
       muestra="cada árbol se entrena con una muestra al azar de pacientes (con repetición) y en cada pregunta solo "
               "puede elegir entre 3 de las 9 variables, sorteadas. Así se obtienen árboles distintos entre sí.",
       resultado="64 árboles parten preguntando por trauma, 44 por ambulancia, 32 por dolor y 25 por conciencia; "
                 "solo 1 parte por la FC. Los árboles tienen entre 158 y 227 hojas (205 en promedio) y entre 14 y "
                 "29 niveles.")

# ============================================================================== 8. Lógica difusa
doc.add_heading("8. Lógica difusa", 1)
p("La lógica difusa no se entrena: sus conjuntos y reglas se definieron con los umbrales de \"zona de peligro\" "
  "del ESI para adultos (FC > 100, FR > 20, SpO2 < 92 %). Usa tres reglas: si algún signo es crítico, o hay "
  "SpO2 baja junto con FC o FR alta, el riesgo es alto; si algún signo está alterado (y no hay gravedad), "
  "medio; si todos son normales, bajo.")
figura("fig18_funciones_pertenencia.png", "Funciones de pertenencia de las cuatro entradas y de la salida.",
       leer="cada curva indica cuánto pertenece un valor a un conjunto, de 0 a 1. En los bordes un valor pertenece "
            "a dos conjuntos a la vez; eso evita los saltos bruscos de una regla con umbral fijo.")
figura("fig19_superficie_riesgo.png", "Riesgo difuso según la SpO2 y la frecuencia cardíaca.",
       leer="el color es el riesgo (más oscuro = mayor). Las líneas marcan los umbrales de la regla híbrida: "
            "sobre 45 el paciente sube al menos a C3 y sobre 65, al menos a C2.",
       resultado="con SpO2 sobre 94 % y FC entre 60 y 95 lpm el riesgo es bajo. Una SpO2 menor de 88 % o una FC "
                 "mayor de 125 lpm llevan el riesgo sobre 65 por sí solas. La zona oscura central (SpO2 89-92 % con "
                 "FC 105-120) corresponde a la regla combinada: SpO2 baja junto con FC alta.",
       muestra="el riesgo que calcula la lógica difusa para cada combinación de SpO2 y FC, con FR y temperatura normales.")
figura("fig20_riesgo_por_categoria.png", "Proporción de pacientes en cada tramo de riesgo difuso, por categoría real.",
       resultado="un riesgo ≥ 65 marca solo al %s de los graves, pero casi nunca se equivoca con los no graves "
                 "(deja sin marcar al %s). Con ≥ 45 marca al %s de los graves. En el KTAS la mayoría de los graves "
                 "tiene signos vitales normales: la lógica difusa funciona como red de seguridad para valores "
                 "extremos, no como detector principal."
                 % (pct(DIF["u65"]["marca_graves"]), pct(DIF["u65"]["no_marca_no_graves"]), pct(DIF["u45"]["marca_graves"])))

# ============================================================================== 9. NHAMCS
doc.add_heading("9. Validación externa (NHAMCS, Estados Unidos)", 1)
p("Para saber si el modelo funciona fuera de los datos con que se entrenó, se probó sin reentrenar en %s visitas "
  "de adultos a urgencias de EE.UU. (encuesta NHAMCS del CDC, 2015-2022). Allí la respuesta correcta es el nivel "
  "que asignó la enfermería de cada hospital, y no se registra el AVPU, así que se asumió \"alerta\" para todos."
  % miles(NH["visitas"]))
tabla("Reparto de categorías en ambos conjuntos de datos.",
      ["Conjunto", "C1", "C2", "C3", "C4", "C5"],
      [["NHAMCS (EE.UU.)"] + [pct(NH["reparto"][k]) for k in CATS],
       ["KTAS (entrenamiento)"] + [pct(NH["reparto_ktas"][k]) for k in CATS]],
      [4.6, 2.4, 2.4, 2.4, 2.4, 2.4])
tabla("Métricas en NHAMCS.", ENC_M,
      [fila_metricas("Responder siempre C3", NH["siempre_c3"]), fila_metricas("Modelo (actual)", NH["modelo"]),
       fila_metricas("Híbrido: modelo + difuso", NH["hibrido"]), fila_metricas("Mismo modelo en la prueba KTAS", ML)],
      ANCHO_M, resaltar=[1])
figura("fig21_matrices_nhamcs.png", "Matrices de confusión en NHAMCS.",
       resultado="el rendimiento cae: la detección de graves baja de %s a %s y el kappa de %s a %s (AUC %s). Las "
                 "causas probables son la falta de AVPU, que es la variable más importante, y que cada hospital "
                 "categoriza con su propio criterio. La lógica difusa se comporta igual que en el KTAS (AUC %s)."
                 % (pct(ML["sens_graves"]), pct(NH["modelo"]["sens_graves"]), c(ML["kappa"], 2),
                    c(NH["modelo"]["kappa"], 2), c(NH["auc_ml"], 2), c(NH["auc_difuso"], 2)))

# ============================================================================== 10. Limitaciones
doc.add_heading("10. Limitaciones", 1)
viñeta(" solo %d pacientes C1 (5 en prueba) y 49 graves en prueba: las cifras de detección tienen un margen de unos ±13 puntos."
       % D["conteo"]["1"], "Pocos pacientes graves:")
viñeta(" la SpO2 falta en el %s de los pacientes del KTAS." % pct(f["SpO2"]), "Datos faltantes:")
viñeta(" el modelo no conoce el motivo de consulta ni examina al paciente; los enfermeros del estudio sí.",
       "Información limitada:")
viñeta(" el %s de sobretriage es el precio de priorizar la seguridad; en un servicio real significaría más pacientes "
       "en categorías urgentes." % pct(ML["sobretriage"]), "Sobretriage alto:")
viñeta(" el rendimiento baja en datos de otro país y otros hospitales (sección 9).", "Generalización:")
viñeta(" todas las métricas son retrospectivas, con datos de otros estudios; aún no se mide el rendimiento del tótem "
       "con pacientes reales ni el efecto de que la FR y la temperatura se midan con sus propios sensores.",
       "Sin evaluación clínica:")

# ============================================================================== Anexos
doc.add_heading("Anexo A. Glosario de métricas", 1)
tabla("Definición de cada métrica usada en el documento.",
      ["Término", "Definición"],
      [["Exactitud", "% de pacientes a los que se asignó exactamente su categoría real."],
       ["Detección C1-C2", "De los pacientes realmente graves (C1 o C2), % que el sistema puso en C1 o C2."],
       ["Subtriage", "% de pacientes con categoría asignada menos urgente que la real (el error más peligroso)."],
       ["Sobretriage", "% de pacientes con categoría asignada más urgente que la real."],
       ["Precisión", "De los pacientes puestos en una categoría, % que realmente pertenecía a ella."],
       ["Sensibilidad (recall)", "De los pacientes de una categoría, % que el sistema encontró."],
       ["F1", "Promedio armónico de precisión y sensibilidad: alto solo si ambas lo son."],
       ["Kappa ponderado", "Concordancia con los expertos corregida por azar, que castiga más los errores de "
                           "varios niveles (pesos cuadráticos). 0 = azar; 1 = acuerdo perfecto."],
       ["Costo medio", "Promedio de los puntos de error de la matriz de costos. Menor es mejor. Es el criterio de entrenamiento."],
       ["AUC", "Área bajo la curva ROC: probabilidad de que un grave elegido al azar reciba mayor puntaje que un no grave. 0,5 = azar."],
       ["Validación cruzada", "Dividir los datos de entrenamiento en 5 partes, entrenar con 4 y medir con la quinta, 5 veces."],
       ["Sobreajuste", "El modelo memoriza los pacientes de entrenamiento y rinde mucho peor con pacientes nuevos."],
       ["Hiperparámetro", "Ajuste que se fija antes de entrenar (por ejemplo, el número de árboles)."],
       ["Matriz de confusión", "Tabla de categoría real (filas) frente a categoría asignada (columnas)."],
       ["Importancia por permutación", "Cuánto empeora el modelo al desordenar al azar una variable."],
       ["Dependencia parcial", "Probabilidad promedio que da el modelo al fijar una variable en distintos valores."]],
      [4.2, 12.4], centrar=False)
doc.add_heading("Anexo B. Cómo reproducir estas cifras", 1)
p("Los gráficos y las cifras se generan con dos programas de la carpeta scripts, que reutilizan el código del "
  "entrenamiento original (Escritorio\\TRIAGE_ML\\entrenar.py) y el modelo del tótem:")
viñeta(" calcula todas las métricas y gráficos (carpeta graficos y archivo resultados.json). Tarda menos de 1 minuto.",
       "generar_metricas.py:")
viñeta(" arma este documento a partir de esos resultados.", "crear_documento.py:")
viñeta(" dibuja las figuras de la sección 7.5 (carpeta Proyecto de titulo\\Visualizacion bosque).",
       "ver_bosque.py:")
p("Se necesita Python 3.12 con las mismas versiones de la Orange Pi: scikit-learn %s y numpy %s (lista en "
  "TRIAGE_ML\\requirements.txt). Con otras versiones el modelo puede no cargar o dar resultados distintos."
  % (R["versiones"]["sklearn"], R["versiones"]["numpy"]))

doc.save(SALIDA)
print("Documento creado:", SALIDA, "| figuras:", n_fig, "| tablas:", n_tab)
