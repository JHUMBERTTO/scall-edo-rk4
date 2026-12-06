"""
scall_rk4.py
============
Simulación del Sistema de Captación y Almacenamiento de Agua de Lluvia (SCALL)
con el método de Runge-Kutta de cuarto orden (RK4).

Modelo (balance de masa en dos tanques conectados):

    dV1/dt = Qin - k1*V1            (Ec. 2)
    dV2/dt = k1*V1 - k2*V2          (Ec. 3)

    con Qin = eta * Ac * P          (Ec. 1)

Qué hace el programa
--------------------
1. Integra el sistema con RK4 (implementación propia, sin librerías de EDO).
2. Genera una tabla con los valores numéricos (CSV y tabla LaTeX).
3. Grafica V1(t) y V2(t) con título, ejes y unidades.
4. Verifica la implementación contra la solución analítica y el estado
   estacionario, y estima el orden de convergencia (debe ser ~4).

Cómo cambiar parámetros
-----------------------
* Edita el diccionario PARAMETROS de abajo, o
* pásalos por línea de comandos, por ejemplo:

      python scall_rk4.py --k1 0.35 --k2 0.12 --V10 0 --V20 0 --tf 60 --h 0.25

El programa es independiente de las unidades: si se usan k en 1/min y t en
min (prototipo), basta con ser consistente. Para el prototipo puede darse el
caudal de entrada directamente con --Qin (L/min, por ejemplo).

Dependencias: numpy, matplotlib (pip install numpy matplotlib)
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import numpy as np
import matplotlib

matplotlib.use("Agg")  # permite generar figuras sin ventana
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. PARÁMETROS (edítalos aquí)
# ---------------------------------------------------------------------------
# k1 y k2 son ILUSTRATIVOS hasta que el equipo los estime con el prototipo
# (Fase 4). V10, V20 y tf los define el equipo.
PARAMETROS = dict(
    Ac=200.0,     # área efectiva de captación [m^2]               (dato)
    eta=0.85,     # eficiencia de captación [-]                    (dato)
    P=0.004,      # intensidad promedio de lluvia [m/día]          (dato)
    k1=1.00,      # coef. de transferencia T1->T2 [1/día]           (diseño: tau1 = 1 día)
    k2=0.80,      # coef. equivalente de demanda [1/día]            (Qd/V2 = 4.0/5.0 m^3)
    V10=0.0,      # volumen inicial en Tanque 1 [m^3]              (lo define el equipo)
    V20=0.0,      # volumen inicial en Tanque 2 [m^3]              (lo define el equipo)
    tf=30.0,      # tiempo final de simulación [días]              (lo define el equipo)
    h=0.25,       # paso de integración [días]
    Qin=None,     # si se da, sustituye a eta*Ac*P (útil para el prototipo)
)

# Carpetas de salida (relativas a la raíz del proyecto LaTeX)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_FIG = os.path.join(RAIZ, "figuras")
DIR_TAB = os.path.join(RAIZ, "tablas")
DIR_DAT = os.path.join(RAIZ, "datos")


# ---------------------------------------------------------------------------
# 2. MODELO
# ---------------------------------------------------------------------------
@dataclass
class Parametros:
    Ac: float
    eta: float
    P: float
    k1: float
    k2: float
    V10: float
    V20: float
    tf: float
    h: float
    Qin: Optional[float] = None

    @property
    def caudal_entrada(self) -> float:
        """Caudal captado Qin = eta*Ac*P (Ec. 1), salvo que se fije Qin."""
        return self.Qin if self.Qin is not None else self.eta * self.Ac * self.P

    @property
    def estado_estacionario(self) -> tuple[float, float]:
        """V1* = Qin/k1, V2* = Qin/k2."""
        q = self.caudal_entrada
        return q / self.k1, q / self.k2


def campo_vectorial(p: Parametros) -> Callable[[float, np.ndarray], np.ndarray]:
    """Devuelve f(t, V) = [dV1/dt, dV2/dt] según las Ecs. (2)-(3)."""
    q = p.caudal_entrada

    def f(t: float, V: np.ndarray) -> np.ndarray:
        V1, V2 = V
        return np.array([q - p.k1 * V1, p.k1 * V1 - p.k2 * V2])

    return f


# ---------------------------------------------------------------------------
# 3. MÉTODO RK4
# ---------------------------------------------------------------------------
def rk4(f, t0: float, y0, tf: float, h: float):
    """Integra y' = f(t, y) desde t0 hasta tf con paso h (RK4 clásico).

    Devuelve (t, Y), donde Y[i] es la aproximación de y(t[i]).
    Si (tf - t0) no es múltiplo de h, el último paso se recorta para
    terminar exactamente en tf.
    """
    n = int(np.ceil((tf - t0) / h - 1e-12))
    t = np.empty(n + 1)
    Y = np.empty((n + 1, len(y0)))
    t[0], Y[0] = t0, np.asarray(y0, dtype=float)
    for i in range(n):
        hi = min(h, tf - t[i])
        ti, yi = t[i], Y[i]
        k1 = f(ti, yi)
        k2 = f(ti + hi / 2, yi + hi / 2 * k1)
        k3 = f(ti + hi / 2, yi + hi / 2 * k2)
        k4 = f(ti + hi, yi + hi * k3)
        Y[i + 1] = yi + hi / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t[i + 1] = ti + hi
    return t, Y


def simular(p: Parametros):
    """Corre RK4 con los parámetros p. Devuelve t, V1, V2."""
    t, Y = rk4(campo_vectorial(p), 0.0, [p.V10, p.V20], p.tf, p.h)
    return t, Y[:, 0], Y[:, 1]


# ---------------------------------------------------------------------------
# 4. SOLUCIÓN ANALÍTICA (para verificar RK4)
# ---------------------------------------------------------------------------
def solucion_analitica(t, p: Parametros):
    """Solución exacta del sistema lineal (Ecs. 2-3).

    V1(t) = V1* + (V10 - V1*) e^{-k1 t}
    Si k1 != k2:
        V2(t) = V2* + D e^{-k1 t} + (V20 - V2* - D) e^{-k2 t},
        D = k1 (V10 - V1*) / (k2 - k1)
    Si k1 == k2 = k:
        V2(t) = V2* + [V20 - V2* + k (V10 - V1*) t] e^{-k t}
    """
    t = np.asarray(t, dtype=float)
    V1s, V2s = p.estado_estacionario
    A = p.V10 - V1s
    V1 = V1s + A * np.exp(-p.k1 * t)
    if np.isclose(p.k1, p.k2):
        V2 = V2s + (p.V20 - V2s + p.k1 * A * t) * np.exp(-p.k1 * t)
    else:
        D = p.k1 * A / (p.k2 - p.k1)
        V2 = V2s + D * np.exp(-p.k1 * t) + (p.V20 - V2s - D) * np.exp(-p.k2 * t)
    return V1, V2


def verificar(p: Parametros, t, V1, V2):
    """Compara RK4 con la solución analítica y estima el orden de convergencia."""
    V1a, V2a = solucion_analitica(t, p)
    err_max = max(np.max(np.abs(V1 - V1a)), np.max(np.abs(V2 - V2a)))

    # Orden de convergencia: error global máximo para pasos h, h/2, h/4, ...
    pasos = p.h / 2.0 ** np.arange(0, 5)
    errores = []
    for h in pasos:
        q = Parametros(**{**asdict(p), "h": h})
        tq, V1q, V2q = simular(q)
        V1e, V2e = solucion_analitica(tq, q)
        # error global máximo en todo el intervalo (en t_f el sistema ya puede
        # estar en equilibrio y el error ahí sería solo de redondeo)
        errores.append(max(np.max(np.abs(V1q - V1e)), np.max(np.abs(V2q - V2e))))
    errores = np.array(errores)
    with np.errstate(divide="ignore", invalid="ignore"):
        ordenes = np.log2(errores[:-1] / errores[1:])
    return err_max, pasos, errores, ordenes


# ---------------------------------------------------------------------------
# 5. SALIDAS: tabla, gráficas
# ---------------------------------------------------------------------------
def guardar_tabla(t, V1, V2, p: Parametros, cada: int = 1, etiqueta="ref", unidad_t="días", unidad_V="m$^3$"):
    """Guarda CSV completo y una tabla LaTeX (una fila cada `cada` pasos)."""
    os.makedirs(DIR_DAT, exist_ok=True)
    os.makedirs(DIR_TAB, exist_ok=True)
    V1a, V2a = solucion_analitica(t, p)

    ruta_csv = os.path.join(DIR_DAT, f"resultados_rk4_{etiqueta}.csv")
    with open(ruta_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "V1_rk4", "V2_rk4", "V1_analitica", "V2_analitica"])
        for fila in zip(t, V1, V2, V1a, V2a):
            w.writerow([f"{x:.8g}" for x in fila])

    ruta_tex = os.path.join(DIR_TAB, f"tabla_rk4_{etiqueta}.tex")
    idx = list(range(0, len(t), cada))
    if idx[-1] != len(t) - 1:
        idx.append(len(t) - 1)
    with open(ruta_tex, "w") as fh:
        fh.write("% Archivo generado por scall_rk4.py: no editar a mano.\n")
        fh.write("\\begin{tabular}{S[table-format=3.2] S[table-format=1.4] "
                 "S[table-format=1.4] S[table-format=1.2e-1] S[table-format=1.2e-1]}\n")
        fh.write("\\toprule\n")
        fh.write(f"{{$t$ [{unidad_t}]}} & {{$V_1$ [{unidad_V}]}} & {{$V_2$ [{unidad_V}]}} & "
                 "{$|V_1-V_1^{\\mathrm{exacta}}|$} & {$|V_2-V_2^{\\mathrm{exacta}}|$} \\\\\n")
        fh.write("\\midrule\n")
        for i in idx:
            e1 = abs(V1[i] - V1a[i])
            e2 = abs(V2[i] - V2a[i])
            fh.write(f"{t[i]:.2f} & {V1[i]:.4f} & {V2[i]:.4f} & {e1:.2e} & {e2:.2e} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    return ruta_csv, ruta_tex


def graficar(t, V1, V2, p: Parametros, etiqueta="ref", unidad_t="días", unidad_V="m$^3$"):
    os.makedirs(DIR_FIG, exist_ok=True)
    V1s, V2s = p.estado_estacionario
    tt = np.linspace(0, p.tf, 600)
    V1a, V2a = solucion_analitica(tt, p)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(tt, V1a, color="#1f77b4", lw=1, alpha=0.5)
    ax.plot(tt, V2a, color="#d62728", lw=1, alpha=0.5)
    ax.plot(t, V1, "o", ms=3.5, color="#1f77b4", label="$V_1(t)$, Tanque 1 (RK4)")
    ax.plot(t, V2, "s", ms=3.5, color="#d62728", label="$V_2(t)$, Tanque 2 (RK4)")
    ax.axhline(V1s, ls="--", lw=0.9, color="#1f77b4", label=f"$V_1^*$ = {V1s:.3f}")
    ax.axhline(V2s, ls="--", lw=0.9, color="#d62728", label=f"$V_2^*$ = {V2s:.3f}")
    ax.set_title("Evolución del volumen almacenado en los tanques del SCALL")
    ax.set_xlabel(f"Tiempo $t$ [{unidad_t}]")
    ax.set_ylabel(f"Volumen [{unidad_V}]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    ruta = os.path.join(DIR_FIG, f"volumenes_rk4_{etiqueta}.pdf")
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def graficar_convergencia(pasos, errores, etiqueta="ref", unidad_t="días", unidad_V="m$^3$"):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(pasos, errores, "o-", label="Error global de RK4 en $t_f$")
    ref = errores[0] * (pasos / pasos[0]) ** 4
    ax.loglog(pasos, ref, "--", color="gray", label="Pendiente 4 (referencia)")
    ax.set_title("Convergencia de RK4 frente a la solución analítica")
    ax.set_xlabel(f"Paso $h$ [{unidad_t}]")
    ax.set_ylabel(f"Error absoluto máximo [{unidad_V}]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    ruta = os.path.join(DIR_FIG, f"convergencia_rk4_{etiqueta}.pdf")
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def escribir_resumen_tex(p: Parametros, err_max, pasos, errores, ordenes, etiqueta="ref",
                         unidad_t="días", unidad_V="m$^3$"):
    """Macros LaTeX con los números clave, para citarlos en el texto."""
    V1s, V2s = p.estado_estacionario
    # Con etiqueta distinta de "ref", las macros llevan la etiqueta como sufijo
    # (p. ej. \\kunoproto) para poder incluir varias corridas en el documento.
    suf = "" if etiqueta == "ref" else "".join(ch for ch in etiqueta if ch.isalpha())
    ruta = os.path.join(DIR_TAB, f"resumen_{etiqueta}.tex")
    with open(ruta, "w") as fh:
        fh.write("% Archivo generado por scall_rk4.py: no editar a mano.\n")
        macros = {
            "Qin": f"{p.caudal_entrada:.3f}",
            "kuno": f"{p.k1:g}", "kdos": f"{p.k2:g}",
            "Vunocero": f"{p.V10:g}", "Vdoscero": f"{p.V20:g}",
            "tfinal": f"{p.tf:g}", "paso": f"{p.h:g}",
            "Vunoest": f"{V1s:.3f}", "Vdosest": f"{V2s:.3f}",
            "errmax": f"{err_max:.2e}",
            "ordenprom": f"{np.mean(ordenes):.2f}",
        }
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}{suf}}}{{{v}}}\n")
        # tabla de convergencia
        fh.write(f"\\newcommand{{\\tablaconvergencia{suf}}}{{%\n")
        fh.write("\\begin{tabular}{S[table-format=1.5] S[table-format=1.3e-2] S[table-format=1.2]}\n")
        fh.write(f"\\toprule\n{{$h$ [{unidad_t}]}} & {{Error máximo [{unidad_V}]}} & {{Orden observado}} \\\\\n\\midrule\n")
        for i, (h, e) in enumerate(zip(pasos, errores)):
            o = f"{ordenes[i-1]:.2f}" if i > 0 else "{---}"
            fh.write(f"{h:.5f} & {e:.3e} & {o} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}}\n")
    return ruta


# ---------------------------------------------------------------------------
# 6. PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------
def leer_argumentos() -> Parametros:
    ap = argparse.ArgumentParser(description="Simulación RK4 del SCALL")
    for nombre, valor in PARAMETROS.items():
        ap.add_argument(f"--{nombre}", type=float, default=valor)
    ap.add_argument("--etiqueta", default="ref", help="sufijo de los archivos de salida")
    ap.add_argument("--cada", type=int, default=4, help="filas de la tabla LaTeX: una cada N pasos")
    ap.add_argument("--unidad_t", default="días", help="unidad de tiempo para tablas y gráficas")
    ap.add_argument("--unidad_V", default="m$^3$", help="unidad de volumen para tablas y gráficas")
    a = vars(ap.parse_args())
    extra = {k: a.pop(k) for k in ("etiqueta", "cada", "unidad_t", "unidad_V")}
    return Parametros(**a), extra


def main():
    p, extra = leer_argumentos()
    etiqueta, cada, ut, uv = extra["etiqueta"], extra["cada"], extra["unidad_t"], extra["unidad_V"]
    t, V1, V2 = simular(p)
    err_max, pasos, errores, ordenes = verificar(p, t, V1, V2)

    guardar_tabla(t, V1, V2, p, cada=cada, etiqueta=etiqueta, unidad_t=ut, unidad_V=uv)
    graficar(t, V1, V2, p, etiqueta=etiqueta, unidad_t=ut, unidad_V=uv)
    graficar_convergencia(pasos, errores, etiqueta=etiqueta, unidad_t=ut, unidad_V=uv)
    escribir_resumen_tex(p, err_max, pasos, errores, ordenes, etiqueta=etiqueta, unidad_t=ut, unidad_V=uv)

    V1s, V2s = p.estado_estacionario
    print(f"Qin = {p.caudal_entrada:.4f}   V1* = {V1s:.4f}   V2* = {V2s:.4f}")
    print(f"V1(tf) = {V1[-1]:.4f}   V2(tf) = {V2[-1]:.4f}")
    print(f"Error máx. RK4 vs analítica: {err_max:.3e}")
    print("Orden de convergencia observado:", np.round(ordenes, 2))


if __name__ == "__main__":
    main()
