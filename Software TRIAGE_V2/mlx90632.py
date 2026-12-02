import math
import time

from smbus2 import SMBus, i2c_msg

BUS_I2C = 2
DIRECCION = 0x3A

REG_ESTADO = 0x3FFF
BIT_DATO_NUEVO = 0x0001
EE_VERSION = 0x240B
EE_32 = {"P_R": 0x240C, "P_G": 0x240E, "P_T": 0x2410, "P_O": 0x2412, "Ea": 0x2424,
         "Eb": 0x2426, "Fa": 0x2428, "Fb": 0x242A, "Ga": 0x242C}
EE_16 = {"Gb": 0x242E, "Ka": 0x242F, "Ha": 0x2481, "Hb": 0x2482}
REF = 12.0


def _ram(medicion, posicion):
    return 0x4000 + 3 * medicion + (posicion - 1)


def _con_signo(valor, bits):
    return valor - (1 << bits) if valor & (1 << (bits - 1)) else valor


class MLX90632:
    def __init__(self, bus=BUS_I2C, direccion=DIRECCION, emisividad=1.0):
        self.bus = SMBus(bus)
        self.direccion = direccion
        self.emisividad = emisividad
        self.cal = self._leer_calibracion()

    def leer(self, registro):
        escribir = i2c_msg.write(self.direccion, [registro >> 8, registro & 0xFF])
        leer = i2c_msg.read(self.direccion, 2)
        self.bus.i2c_rdwr(escribir, leer)
        alto, bajo = list(leer)
        return (alto << 8) | bajo

    def escribir(self, registro, valor):
        datos = [registro >> 8, registro & 0xFF, valor >> 8, valor & 0xFF]
        self.bus.i2c_rdwr(i2c_msg.write(self.direccion, datos))

    def _leer_calibracion(self):
        cal = {}
        for nombre, reg in EE_32.items():
            cal[nombre] = _con_signo((self.leer(reg + 1) << 16) | self.leer(reg), 32)
        for nombre, reg in EE_16.items():
            cal[nombre] = _con_signo(self.leer(reg), 16)
        cal["version"] = self.leer(EE_VERSION)
        return cal

    def _esperar_medicion(self, tiempo_max=2.0):
        self.escribir(REG_ESTADO, self.leer(REG_ESTADO) & ~BIT_DATO_NUEVO)
        limite = time.time() + tiempo_max
        while time.time() < limite:
            estado = self.leer(REG_ESTADO)
            if estado & BIT_DATO_NUEVO:
                return (estado & 0x007C) >> 2
            time.sleep(0.01)
        raise TimeoutError("El MLX90632 no entregó una medición nueva")

    def medir(self):
        return self._calcular(self._esperar_medicion())

    def medir_si_hay(self):
        estado = self.leer(REG_ESTADO)
        if not estado & BIT_DATO_NUEVO:
            return None
        resultado = self._calcular((estado & 0x007C) >> 2)
        self.escribir(REG_ESTADO, estado & ~BIT_DATO_NUEVO)
        return resultado

    def _calcular(self, ciclo):
        nuevo, viejo = (1, 2) if ciclo == 1 else (2, 1)
        crudo = lambda reg: _con_signo(self.leer(reg), 16)
        amb_nuevo, amb_viejo = crudo(_ram(1, 3)), crudo(_ram(2, 3))
        obj_nuevo = (crudo(_ram(nuevo, 1)) + crudo(_ram(nuevo, 2))) / 2
        obj_viejo = (crudo(_ram(viejo, 1)) + crudo(_ram(viejo, 2))) / 2
        c = self.cal

        vr_ta = amb_viejo + c["Gb"] / 1024.0 * (amb_nuevo / REF)
        amb = (amb_nuevo / REF) / vr_ta * 524288.0
        b_sub = amb - c["P_R"] / 256.0
        t_amb = (c["P_T"] / 17592186044416.0) * b_sub ** 2 + (b_sub / c["P_G"]) * 1048576.0 + c["P_O"] / 256.0

        vr_ir = amb_viejo + c["Ka"] / 1024.0 * (amb_nuevo / REF)
        objeto = int(((obj_nuevo + obj_viejo) / 2 / REF) / vr_ir * 524288.0)
        t_adut = (int(amb) - c["Eb"] / 256.0) / (c["Ea"] / 65536.0) + 25
        t_adut4 = (t_adut + 273.15) ** 4
        t_obj = 25.0
        for _ in range(5):
            ga = c["Ga"] * (t_obj - 25) / 68719476736.0
            gb = c["Fb"] * (t_adut - 25) / 68719476736.0
            alfa = c["Fa"] * (c["Ha"] / 16384.0) * (1 + ga + gb) / 70368744177664.0
            t_obj = math.sqrt(math.sqrt(objeto / (self.emisividad * alfa) + t_adut4)) - 273.15 - c["Hb"] / 1024.0
        return round(t_amb, 2), round(t_obj, 2)

    def cerrar(self):
        self.bus.close()


if __name__ == "__main__":
    sensor = MLX90632()
    print("Calibración leída (EEPROM). Versión: 0x%04X" % sensor.cal["version"])
    print("Midiendo (Ctrl+C para detener)...")
    try:
        while True:
            t_amb, t_obj = sensor.medir()
            print("Ambiente (sensor): %6.2f °C   |   Objeto: %6.2f °C" % (t_amb, t_obj))
    except KeyboardInterrupt:
        pass
    finally:
        sensor.cerrar()
