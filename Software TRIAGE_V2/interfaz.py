import os
import random
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QLibraryInfo, QObject, Qt, QTranslator, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox, QPushButton, QStackedWidget

import signos
from triage import RANGOS, cargar_modelo, evaluar_paciente

MODO_SIMULADO = False
CARPETA = Path(__file__).resolve().parent

CATEGORIAS = {
    1: ("Atención inmediata", "#B91C1C", "white"),
    2: ("Emergencia", "#EA580C", "white"),
    3: ("Urgencia", "#FACC15", "#1F2937"),
    4: ("Urgencia leve", "#16A34A", "white"),
    5: ("No urgente", "#2563EB", "white"),
}

ESTILO_SALIR = ("QPushButton { font-size: 22px; font-weight: bold; color: #6B7280; background-color: transparent;"
                " border: none; border-radius: 20px; }"
                "QPushButton:hover { color: white; background-color: #DC2626; }")

A_MANO = {
    "fc": ("Frecuencia cardíaca (lpm)", "Tome el pulso en la muñeca 30 s y multiplíquelo por 2."),
    "spo2": ("Saturación de oxígeno (%)", "Mídala con un oxímetro de dedo."),
    "fr": ("Frecuencia respiratoria (rpm)", "Cuente las respiraciones 30 s y multiplíquelas por 2."),
    "temp": ("Temperatura (°C)", "Mídala con un termómetro."),
}


class Interfaz(QObject):
    aviso = Signal(str)
    progreso = Signal(object)
    terminado = Signal(object)
    error = Signal(str)

    def __init__(self, sensores):
        super().__init__()
        self.sensores = sensores
        self.hilo = None
        self.cancelado = False
        self.signos = None
        self.temp_manual = None
        self.a_mano = []

        self.ventana = QStackedWidget()
        self.ventana.setWindowTitle("Sistema TRIAGE V2")
        self.p = {}
        for nombre in ("inicio", "medicion", "datos", "resultado"):
            self.p[nombre] = QUiLoader().load(str(CARPETA / "pantallas" / (nombre + ".ui")))
            self.ventana.addWidget(self.p[nombre])
        if MODO_SIMULADO:
            self.p["inicio"].lbl_estado.setText("Modo simulado: sin sensores")

        self.boton_salir = QPushButton("✕", self.ventana)
        self.boton_salir.setToolTip("Salir del sistema (Ctrl+Q)")
        self.boton_salir.setFixedSize(40, 40)
        self.boton_salir.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.boton_salir.setStyleSheet(ESTILO_SALIR)
        self.boton_salir.clicked.connect(self.salir)
        self.ventana.installEventFilter(self)

        self.p["inicio"].boton_nuevo_paciente.clicked.connect(self.empezar_medicion)
        self.p["medicion"].boton_cancelar.clicked.connect(self.cancelar)
        self.p["medicion"].boton_temp_manual.clicked.connect(self.temperatura_a_mano)
        self.p["datos"].boton_repetir.clicked.connect(self.empezar_medicion)
        self.p["datos"].boton_calcular.clicked.connect(self.calcular)
        self.p["datos"].slider_dolor.valueChanged.connect(self.mostrar_dolor)
        self.p["resultado"].boton_nuevo.clicked.connect(self.empezar_medicion)
        QShortcut(QKeySequence("Ctrl+Q"), self.ventana).activated.connect(QApplication.quit)

        self.aviso.connect(self.p["medicion"].lbl_instruccion.setText)
        self.progreso.connect(self.mostrar_progreso)
        self.terminado.connect(self.medicion_terminada)
        self.error.connect(self.error_sensor)

    def mostrar(self, nombre):
        self.ventana.setCurrentWidget(self.p[nombre])
        self.boton_salir.raise_()

    def eventFilter(self, objeto, evento):
        if evento.type() == QEvent.Type.Resize:
            self.boton_salir.move(self.ventana.width() - 48, 8)
            self.boton_salir.raise_()
        return False

    def salir(self):
        respuesta = QMessageBox.question(self.ventana, "Salir", "¿Desea cerrar el sistema TRIAGE?")
        if respuesta == QMessageBox.StandardButton.Yes:
            self.cancelado = True
            QApplication.quit()

    def empezar_medicion(self):
        m = self.p["medicion"]
        for etiqueta in (m.lbl_temp, m.lbl_fc, m.lbl_spo2, m.lbl_fr):
            etiqueta.setText("--")
        for etiqueta in (m.lbl_temp_detalle, m.lbl_fc_detalle, m.lbl_spo2_detalle, m.lbl_fr_detalle, m.lbl_calidad):
            etiqueta.setText("")
        m.barra_progreso.setValue(0)
        m.barra_temp.setMaximum(signos.LECTURAS_TEMP)
        m.barra_temp.setValue(0)
        m.barra_temp.setFormat("%v de %m lecturas")
        m.lbl_aviso.hide()
        self.cancelado = False
        self.temp_manual = None
        self.a_mano = []
        self.mostrar("medicion")
        self.hilo = threading.Thread(target=self.medir_en_segundo_plano, daemon=True)
        self.hilo.start()

    def medir_en_segundo_plano(self):
        try:
            if MODO_SIMULADO:
                time.sleep(2)
                resultado = {"fc": random.randint(55, 140), "spo2": random.randint(86, 100),
                             "fr": random.randint(10, 30), "temp": round(random.uniform(35.5, 40.0), 1)}
            else:
                resultado = signos.medir(*self.sensores, avisar=self.aviso.emit, progreso=self.enviar_progreso,
                                         detener=self.fue_cancelada, temp_manual=self.leer_temp_manual)
            if not self.cancelado:
                self.terminado.emit(resultado)
        except OSError as error:
            self.error.emit(str(error))

    def enviar_progreso(self, segundos, r, temp):
        self.progreso.emit(dict(r, segundos=segundos, temp=temp))

    def fue_cancelada(self):
        return self.cancelado

    def leer_temp_manual(self):
        return self.temp_manual

    def temperatura_a_mano(self):
        minimo, maximo = RANGOS["temp"]
        valor, ok = QInputDialog.getDouble(self.ventana, "Temperatura a mano", "Mida la temperatura con un "
                                           "termómetro clínico y escríbala.\n\nTemperatura (°C):",
                                           36.5, minimo, maximo, 1)
        if ok:
            self.temp_manual = valor
            m = self.p["medicion"]
            m.lbl_temp.setText("%.1f °C" % valor)
            m.lbl_temp_detalle.setText("ingresada a mano")
            m.barra_temp.setValue(m.barra_temp.maximum())
            m.barra_temp.setFormat("sin sensor")

    def mostrar_progreso(self, d):
        m = self.p["medicion"]
        provisorio = "provisorio" if d["buenos"] < signos.LATIDOS_MINIMOS else ""
        m.lbl_temp.setText(signos.texto(d["temp"], "%.1f °C"))
        if self.temp_manual is not None:
            m.barra_temp.setValue(m.barra_temp.maximum())
            m.lbl_temp_detalle.setText("ingresada a mano")
        else:
            m.barra_temp.setValue(d["lecturas_temp"])
            if d["temp"]:
                m.lbl_temp_detalle.setText("")
            elif d["lecturas_temp"]:
                m.lbl_temp_detalle.setText("midiendo: mantenga la frente cerca")
            else:
                m.lbl_temp_detalle.setText("acerque la frente al sensor")
        m.lbl_fc.setText(signos.texto(d["fc"], "%d lpm"))
        m.lbl_fc_detalle.setText(provisorio)
        m.lbl_spo2.setText(signos.texto(d["spo2"], "%d %%"))
        m.lbl_spo2_detalle.setText(provisorio)
        m.lbl_fr.setText(signos.texto(d["fr"], "%d rpm"))
        if d["fr"] is not None:
            m.lbl_fr_detalle.setText("")
        elif d["segundos_fr"] < signos.SEGUNDOS_FR:
            m.lbl_fr_detalle.setText("calculando (%d de %d s)" % (d["segundos_fr"], signos.SEGUNDOS_FR))
        else:
            m.lbl_fr_detalle.setText("señal poco clara, sigo intentando")
        avance = (min(d["buenos"] / signos.LATIDOS_MINIMOS, 1) + min(d["segundos_fr"] / signos.SEGUNDOS_FR, 1)
                  + (1 if d["temp"] else d["lecturas_temp"] / signos.LECTURAS_TEMP)) / 3
        m.barra_progreso.setValue(round(100 * avance))
        calidad = 100 * d["buenos"] // d["total"] if d["total"] else 0
        m.lbl_calidad.setText("Latidos buenos: %d  ·  calidad: %d %%" % (d["buenos"], calidad))
        m.lbl_aviso.setText(d["aviso"])
        m.lbl_aviso.setVisible(bool(d["aviso"]))

    def cancelar(self):
        self.cancelado = True
        self.hilo.join()
        self.mostrar("inicio")

    def error_sensor(self, texto):
        QMessageBox.critical(self.ventana, "Sensor sin respuesta", "Se perdió la comunicación con un "
                             "sensor (%s).\nRevise los cables y vuelva a intentarlo." % texto)
        self.mostrar("inicio")

    def medicion_terminada(self, resultado):
        if self.temp_manual is not None:
            resultado["temp"] = self.temp_manual
            self.a_mano.append("temp")
        for clave, (nombre, como) in A_MANO.items():
            if resultado[clave] is None:
                minimo, maximo = RANGOS[clave]
                valor, ok = QInputDialog.getDouble(
                    self.ventana, "Medición manual", "No se logró medir con confianza: %s.\n%s\n\n%s:"
                    % (nombre, como, nombre), minimo, minimo, maximo, 1)
                if not ok:
                    self.mostrar("inicio")
                    return
                resultado[clave] = valor
                self.a_mano.append(clave)
        self.signos = resultado
        d = self.p["datos"]
        d.lbl_signos.setText("Signos medidos:  FC %d lpm  ·  SpO2 %d %%  ·  FR %d rpm  ·  Temp %.1f °C%s" % (
            resultado["fc"], resultado["spo2"], resultado["fr"], resultado["temp"], self.texto_a_mano("   ·   ")))
        d.slider_dolor.setValue(0)
        d.combo_avpu.setCurrentIndex(0)
        d.spin_edad.setValue(d.spin_edad.minimum())
        d.combo_trauma.setCurrentIndex(0)
        d.combo_ambulancia.setCurrentIndex(0)
        d.lbl_error.setText("")
        self.mostrar("datos")

    def texto_a_mano(self, separador):
        if not self.a_mano:
            return ""
        nombres = [A_MANO[clave][0].split(" (")[0].lower() for clave in self.a_mano]
        return separador + "ingresado a mano: " + ", ".join(nombres)

    def mostrar_dolor(self, valor):
        self.p["datos"].lbl_dolor.setText(str(valor))

    def calcular(self):
        d = self.p["datos"]
        faltan = []
        if d.combo_avpu.currentIndex() == 0:
            faltan.append("nivel de conciencia")
        if d.spin_edad.value() == d.spin_edad.minimum():
            faltan.append("edad")
        if d.combo_trauma.currentIndex() == 0:
            faltan.append("trauma")
        if d.combo_ambulancia.currentIndex() == 0:
            faltan.append("ambulancia")
        if faltan:
            d.lbl_error.setText("Falta indicar: " + ", ".join(faltan))
            return
        datos = dict(self.signos, dolor=d.slider_dolor.value(), avpu="-AVPU"[d.combo_avpu.currentIndex()],
                     edad=d.spin_edad.value(), trauma=int(d.combo_trauma.currentIndex() == 2),
                     ambulancia=int(d.combo_ambulancia.currentIndex() == 2))
        try:
            r = evaluar_paciente(datos)
        except ValueError as error:
            d.lbl_error.setText("No se pudo evaluar: %s" % error)
            return
        self.mostrar_resultado(datos, r)

    def mostrar_resultado(self, datos, r):
        p = self.p["resultado"]
        nombre, fondo, letra = CATEGORIAS[r["categoria_final"]]
        p.lbl_categoria.setText("C%d  ·  %s" % (r["categoria_final"], nombre.upper()))
        p.lbl_categoria.setStyleSheet("background-color: %s; color: %s;" % (fondo, letra))
        p.lbl_motivo.setText(r["motivo"] or "")
        p.lbl_datos.setText(
            "Frecuencia cardíaca:  %d lpm\nSaturación de oxígeno:  %d %%\nFrecuencia respiratoria:  %d rpm\n"
            "Temperatura:  %.1f °C\nDolor:  %d de 10\nConciencia (AVPU):  %s\nEdad:  %d años\n"
            "Trauma o lesión:  %s\nLlegó en ambulancia:  %s%s" % (
                datos["fc"], datos["spo2"], datos["fr"], datos["temp"], datos["dolor"], datos["avpu"],
                datos["edad"], "sí" if datos["trauma"] else "no", "sí" if datos["ambulancia"] else "no",
                self.texto_a_mano("\n\nNota: ")))
        for categoria, probabilidad in r["probabilidades"].items():
            getattr(p, "barra_c%d" % categoria).setValue(round(100 * probabilidad))
        mas_probable = max(r["probabilidades"], key=r["probabilidades"].get)
        if mas_probable == r["categoria_ml"]:
            sugerencia = "Sugerencia del modelo: C%d (la más probable)" % r["categoria_ml"]
        else:
            sugerencia = ("Más probable: C%d  ·  Sugerencia del modelo: C%d, elegida por seguridad "
                          "(subestimar a un paciente grave es el error más peligroso)" % (mas_probable, r["categoria_ml"]))
        p.lbl_ml.setText("%s\nProbabilidad de paciente grave (C1-C2): %d %%" % (sugerencia, round(100 * r["prob_grave"])))
        riesgo = "no disponible" if r["riesgo"] is None else "%.0f de 100" % r["riesgo"]
        p.lbl_riesgo.setText("Lógica difusa: riesgo fisiológico " + riesgo)
        self.mostrar("resultado")


def main():
    if sys.platform.startswith("linux") and not os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("DISPLAY"):
        os.environ["WAYLAND_DISPLAY"] = "wayland-0"
        os.environ["XDG_RUNTIME_DIR"] = "/run/user/%d" % os.getuid()
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland.textinput=false")

    app = QApplication(sys.argv)
    app.setStyleSheet("QInputDialog *, QMessageBox * { font-size: 20px; }")
    traductor = QTranslator()
    traductor.load("qtbase_es", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath))
    app.installTranslator(traductor)
    cargar_modelo()
    sensores = None
    if not MODO_SIMULADO:
        from max30102 import MAX30102
        from mlx90632 import MLX90632
        try:
            sensores = (MAX30102(promedio=2), MLX90632())
        except (OSError, RuntimeError) as error:
            QMessageBox.critical(None, "Sensores", "No responden los sensores (%s).\nRevise que los "
                                 "cables estén conectados y vuelva a iniciar el programa." % error)
            return

    interfaz = Interfaz(sensores)
    if MODO_SIMULADO:
        interfaz.ventana.resize(1366, 768)
        interfaz.ventana.show()
    else:
        interfaz.ventana.showFullScreen()
    app.exec()

    interfaz.cancelado = True
    if interfaz.hilo:
        interfaz.hilo.join()
    if sensores:
        sensores[0].apagar()
        sensores[1].cerrar()


if __name__ == "__main__":
    main()
