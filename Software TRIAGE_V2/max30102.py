import csv
import sys
import time

from smbus2 import SMBus, i2c_msg

BUS_I2C = 2
DIRECCION = 0x57

REG_FIFO_WR = 0x04
REG_OVF = 0x05
REG_FIFO_RD = 0x06
REG_FIFO_DATA = 0x07
REG_FIFO_CONFIG = 0x08
REG_MODO = 0x09
REG_SPO2_CONFIG = 0x0A
REG_LED_ROJO = 0x0C
REG_LED_IR = 0x0D
REG_PART_ID = 0xFF


class MAX30102:
    def __init__(self, bus=BUS_I2C, direccion=DIRECCION, corriente_led=0x24, promedio=4):
        self.bus = SMBus(bus)
        self.direccion = direccion
        if self.leer(REG_PART_ID) != 0x15:
            raise RuntimeError("No se encontró un MAX30102 (Part ID distinto de 0x15)")
        self.muestras_por_s = 100 // promedio
        self.configurar(corriente_led, promedio)

    def leer(self, registro):
        return self.bus.read_byte_data(self.direccion, registro)

    def escribir(self, registro, valor):
        self.bus.write_byte_data(self.direccion, registro, valor)

    def configurar(self, corriente_led, promedio):
        self.escribir(REG_MODO, 0x40)
        time.sleep(0.1)
        while self.leer(REG_MODO) & 0x40:
            time.sleep(0.01)
        for reg in (REG_FIFO_WR, REG_OVF, REG_FIFO_RD):
            self.escribir(reg, 0x00)
        codigo_promedio = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}[promedio]
        self.escribir(REG_FIFO_CONFIG, (codigo_promedio << 5) | 0x1F)
        self.escribir(REG_SPO2_CONFIG, 0x27)
        self.escribir(REG_LED_ROJO, corriente_led)
        self.escribir(REG_LED_IR, corriente_led)
        self.escribir(REG_MODO, 0x03)

    def leer_muestras(self):
        n = (self.leer(REG_FIFO_WR) - self.leer(REG_FIFO_RD)) & 0x1F
        if self.leer(REG_OVF) > 0:
            n = 32
        if n == 0:
            return []
        escribir = i2c_msg.write(self.direccion, [REG_FIFO_DATA])
        leer = i2c_msg.read(self.direccion, 6 * n)
        self.bus.i2c_rdwr(escribir, leer)
        datos = list(leer)
        muestras = []
        for i in range(n):
            b = datos[6 * i: 6 * i + 6]
            rojo = ((b[0] << 16) | (b[1] << 8) | b[2]) & 0x3FFFF
            ir = ((b[3] << 16) | (b[4] << 8) | b[5]) & 0x3FFFF
            muestras.append((rojo, ir))
        return muestras

    def muestras_perdidas(self):
        return self.leer(REG_OVF)

    def apagar(self):
        self.escribir(REG_MODO, 0x80)
        self.bus.close()


def grabar(segundos):
    sensor = MAX30102(promedio=1)
    archivo = time.strftime("ppg_%Y%m%d_%H%M%S.csv")
    fs = sensor.muestras_por_s
    datos, perdidas = [], 0
    print("Grabando %d s a %d muestras/s. Mantén el dedo quieto..." % (segundos, fs))
    inicio = time.time()
    ultimo_segundo = -1
    try:
        while time.time() - inicio < segundos:
            time.sleep(0.1)
            perdidas += sensor.muestras_perdidas()
            datos.extend(sensor.leer_muestras())
            segundo = len(datos) // fs
            if datos and segundo != ultimo_segundo:
                ultimo_segundo = segundo
                print("  t = %3d s | IR %6d" % (segundo, datos[-1][1]))
    finally:
        sensor.apagar()
    with open(archivo, "w", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["tiempo_s", "rojo", "ir"])
        for i, (rojo, ir) in enumerate(datos):
            escritor.writerow(["%.2f" % (i / fs), rojo, ir])
    print("Listo: %d muestras guardadas en %s (perdidas: %d)" % (len(datos), archivo, perdidas))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "grabar":
        grabar(int(sys.argv[2]) if len(sys.argv) >= 3 else 60)
        sys.exit()
    sensor = MAX30102()
    print("MAX30102 listo. Pon el dedo sobre el sensor (Ctrl+C para detener).")
    print("Cada línea resume 1 segundo (~25 muestras).")
    try:
        while True:
            time.sleep(1.0)
            m = sensor.leer_muestras()
            if not m:
                continue
            rojo = [r for r, _ in m]
            ir = [i for _, i in m]
            dedo = "DEDO DETECTADO" if sum(ir) / len(ir) > 50000 else "sin dedo"
            print("n=%2d | IR prom %6d (var %5d) | Rojo prom %6d (var %5d) | %s" % (
                len(m), sum(ir) // len(ir), max(ir) - min(ir),
                sum(rojo) // len(rojo), max(rojo) - min(rojo), dedo))
    except KeyboardInterrupt:
        pass
    finally:
        sensor.apagar()
