import csv
import sys
import time

import numpy as np
from scipy.signal import butter, detrend, filtfilt, find_peaks

FS = 50
UMBRAL_DEDO = 50000
LATIDOS_MINIMOS = 15
SEGUNDOS_FR = 30
TIEMPO_MAXIMO = 60
TEMP_MINIMA = 32.0
LECTURAS_TEMP = 5

MENSAJE_MOVIMIENTO = "La mano se está moviendo: pida al paciente que la relaje y no apriete el sensor."
MENSAJE_SENAL_DEBIL = "Señal débil o irregular: revise que la yema del dedo cubra todo el sensor."
MENSAJE_INICIO = ("Paso 1: pida al paciente que acerque la frente al sensor de temperatura (a 2-3 cm) "
                  "hasta que se complete la barra de temperatura.\n"
                  "Paso 2: después, que apoye la yema del dedo índice sobre el sensor de pulso y lo mantenga quieto.")
MENSAJE_TEMP_LISTA = ("Temperatura lista. Ahora pida al paciente que apoye la yema del dedo índice "
                      "sobre el sensor de pulso y lo mantenga quieto.")


def normalizar(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def curva_spo2(r):
    r = max(r, 0.337)
    return min(100.0, -45.060 * r * r + 30.354 * r + 94.845)


def separar_latidos(rojo, ir):
    b, a = butter(2, [0.5, 4.0], btype="band", fs=FS)
    ir_f, rojo_f = filtfilt(b, a, ir), filtfilt(b, a, rojo)
    ruido = np.median(np.abs(ir_f - np.median(ir_f)))
    inicios, _ = find_peaks(-ir_f, distance=FS // 3, prominence=1.2 * ruido)

    latidos = []
    for p0, p1 in zip(inicios[:-1], inicios[1:]):
        tramo = slice(p0, p1 + 1)
        nivel_ir, nivel_rojo = ir[tramo].mean(), rojo[tramo].mean()
        pulso_ir, pulso_rojo = np.ptp(ir_f[tramo]), np.ptp(rojo_f[tramo])
        forma = np.interp(np.linspace(p0, p1, 32), np.arange(p0, p1 + 1), ir_f[tramo])
        latido = {"t": (p0 + p1) / 2 / FS, "dur": (p1 - p0) / FS, "nivel": nivel_ir,
                  "amp": pulso_ir, "R": (pulso_rojo / nivel_rojo) / (pulso_ir / nivel_ir),
                  "forma": normalizar(forma), "motivo": ""}
        if not 0.3 <= latido["dur"] <= 2.0 or ir[tramo].min() < UMBRAL_DEDO:
            latido["motivo"] = "señal"
        elif np.ptp(ir[tramo]) / nivel_ir > 0.05:
            latido["motivo"] = "movimiento"
        latidos.append(latido)

    buenos = [l for l in latidos if not l["motivo"]]
    if len(buenos) >= 3:
        amp = np.median([l["amp"] for l in buenos])
        dur = np.median([l["dur"] for l in buenos])
        tipico = normalizar(np.median([l["forma"] for l in buenos], axis=0))
        for l in buenos:
            if not 0.5 * amp <= l["amp"] <= 2 * amp:
                l["motivo"] = "movimiento"
            elif np.mean(l["forma"] * tipico) < 0.7:
                l["motivo"] = "movimiento"
            elif not 0.6 * dur <= l["dur"] <= 1.6 * dur:
                l["motivo"] = "señal"
            elif not 0.2 <= l["R"] <= 1.3:
                l["motivo"] = "señal"
    return latidos


def estimar_fr(buenos, total):
    t = np.array([l["t"] for l in buenos])
    if len(buenos) < LATIDOS_MINIMOS or t[-1] - t[0] < SEGUNDOS_FR or len(buenos) < 0.6 * total:
        return None
    tiempo = np.arange(t[0], t[-1], 0.25)
    b, a = butter(2, [8 / 60, 36 / 60], btype="band", fs=4)
    estimaciones = []
    for clave in ("nivel", "amp", "dur"):
        onda = filtfilt(b, a, detrend(np.interp(tiempo, t, [l[clave] for l in buenos])))
        potencia = np.abs(np.fft.rfft(onda * np.hanning(len(onda)), 4096)) ** 2
        frec = np.fft.rfftfreq(4096, 0.25)
        banda = (frec >= 8 / 60) & (frec <= 36 / 60)
        pico = frec[banda][np.argmax(potencia[banda])]
        cerca = banda & (np.abs(frec - pico) <= 0.03)
        if potencia[cerca].sum() >= 0.25 * potencia[banda].sum():
            estimaciones.append(pico * 60)
    if len(estimaciones) < 2:
        return None
    medio = np.median(estimaciones)
    parecidas = [e for e in estimaciones if abs(e - medio) <= 3]
    return round(float(np.mean(parecidas))) if len(parecidas) >= 2 else None


def calcular(rojo, ir):
    latidos = separar_latidos(np.array(rojo, float), np.array(ir, float)) if len(ir) >= 3 * FS else []
    buenos = [l for l in latidos if not l["motivo"]]
    r = {"buenos": len(buenos), "total": len(latidos), "fc": None, "spo2": None, "fr": None,
         "segundos_fr": buenos[-1]["t"] - buenos[0]["t"] if buenos else 0, "aviso": ""}
    if len(buenos) >= 5:
        ultimos = buenos[-30:]
        r["fc"] = round(60 / np.median([l["dur"] for l in ultimos]))
        r["spo2"] = round(curva_spo2(np.median([l["R"] for l in ultimos])))
        r["fr"] = estimar_fr(buenos, len(latidos))
    recientes = [l["motivo"] for l in latidos[-5:] if l["motivo"]]
    if len(recientes) >= 2:
        r["aviso"] = MENSAJE_MOVIMIENTO if "movimiento" in recientes else MENSAJE_SENAL_DEBIL
    return r


def texto(valor, formato, vacio="--"):
    return formato % valor if valor is not None else vacio


def linea_progreso(segundos, r, temp):
    if r["fr"] is not None:
        fr = "%d rpm" % r["fr"]
    elif r["segundos_fr"] < SEGUNDOS_FR:
        fr = "calculando (%d de %d s)" % (r["segundos_fr"], SEGUNDOS_FR)
    else:
        fr = "señal poco clara, sigo intentando"
    provisorio = "" if r["buenos"] >= LATIDOS_MINIMOS else " (provisorio)"
    calidad = 100 * r["buenos"] // r["total"] if r["total"] else 0
    return "[%2d s] Temp %s | FC %s | SpO2 %s%s | FR %s | latidos buenos %d/%d (calidad %d %%)" % (
        segundos, texto(temp, "%.1f °C", "-- (acerque la frente)"), texto(r["fc"], "%d lpm"),
        texto(r["spo2"], "%d %%"), provisorio, fr, min(r["buenos"], LATIDOS_MINIMOS),
        LATIDOS_MINIMOS, calidad)


def medir(oximetro, termometro, avisar=print, progreso=None, detener=None, temp_manual=None):
    oximetro.leer_muestras()
    rojo, ir, temps = [], [], []
    con_dedo = sin_dedo = 0
    temp, proximo = None, time.time() + 1
    temp_avisada = False
    avisar(MENSAJE_INICIO)
    while True:
        time.sleep(0.1)
        if detener and detener():
            return None
        for rojo_i, ir_i in oximetro.leer_muestras():
            if ir_i < UMBRAL_DEDO:
                sin_dedo += 1
                if con_dedo and sin_dedo > FS:
                    avisar("Se retiró el dedo antes de terminar. La medición empieza de nuevo.")
                    rojo, ir, con_dedo = [], [], 0
                continue
            sin_dedo = 0
            con_dedo += 1
            if con_dedo == 1:
                avisar("Dedo detectado. Midiendo (toma unos 40 segundos)...")
            if con_dedo > FS:
                rojo.append(rojo_i)
                ir.append(ir_i)

        lectura = termometro.medir_si_hay() if termometro else None
        if lectura and lectura[1] >= TEMP_MINIMA:
            temps.append(lectura[1])
            temp = round(float(np.median(temps[-LECTURAS_TEMP:])), 1) if len(temps) >= LECTURAS_TEMP else None
        if temp_manual and temp_manual() is not None:
            temp = temp_manual()
        if temp is not None and not con_dedo and not temp_avisada:
            avisar(MENSAJE_TEMP_LISTA)
            temp_avisada = True

        if time.time() < proximo:
            continue
        proximo = time.time() + 1
        r = calcular(rojo, ir)
        r["lecturas_temp"] = min(len(temps), LECTURAS_TEMP)
        if progreso:
            progreso(con_dedo // FS, r, temp)
        else:
            avisar(linea_progreso(con_dedo // FS, r, temp))
            if r["aviso"]:
                avisar("   >> " + r["aviso"])
        listo = r["buenos"] >= LATIDOS_MINIMOS and r["fr"] is not None and temp is not None
        if listo or con_dedo >= TIEMPO_MAXIMO * FS:
            break

    if r["buenos"] < LATIDOS_MINIMOS:
        r["fc"] = r["spo2"] = None
    avisar("Medición terminada: %d de %d latidos buenos." % (r["buenos"], r["total"]))
    return {"fc": r["fc"], "spo2": r["spo2"], "fr": r["fr"], "temp": temp}


def procesar_grabacion(archivo):
    filas = list(csv.DictReader(open(archivo)))
    rojo = np.array([float(f["rojo"]) for f in filas])
    ir = np.array([float(f["ir"]) for f in filas])
    if float(filas[1]["tiempo_s"]) < 0.015:
        n = len(ir) // 2 * 2
        rojo, ir = rojo[:n].reshape(-1, 2).mean(1), ir[:n].reshape(-1, 2).mean(1)
    con_dedo = np.flatnonzero(ir > UMBRAL_DEDO)
    if len(con_dedo) < 3 * FS:
        print("%s: la grabación casi no tiene el dedo sobre el sensor" % archivo)
        return
    tramo = slice(con_dedo[0] + FS, con_dedo[-1])
    r = calcular(rojo[tramo], ir[tramo])
    print("%s: %d s con dedo | FC %s | SpO2 %s | FR %s | latidos buenos %d de %d" % (
        archivo, len(ir[tramo]) // FS, texto(r["fc"], "%d lpm"), texto(r["spo2"], "%d %%"),
        texto(r["fr"], "%d rpm"), r["buenos"], r["total"]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for archivo in sys.argv[1:]:
            procesar_grabacion(archivo)
    else:
        from max30102 import MAX30102
        from mlx90632 import MLX90632
        oximetro, termometro = MAX30102(promedio=2), MLX90632()
        try:
            while True:
                print(medir(oximetro, termometro))
                input("\nEnter para medir de nuevo (Ctrl+C para salir) ")
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            oximetro.apagar()
            termometro.cerrar()
