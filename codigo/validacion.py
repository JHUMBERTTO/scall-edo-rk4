"""
validacion.py
=============
Herramientas para las Fases 4 y 6 con los datos del prototipo.

A) Estimar k1 o k2 a partir de un ensayo de vaciado (Fase 4)
   Si un tanque se vacía sin entrada, el modelo lineal predice
       V(t) = V0 * exp(-k t)   =>   ln V = ln V0 - k t,
   así que k es la pendiente (cambiada de signo) de la recta ln V vs t.
   Se reporta k, su error estándar y el R^2 del ajuste.

       python validacion.py estimar ../datos/vaciado_T1.csv --columna V1

   Si se capturan alturas (h1_cm, h2_cm) medidas desde el orificio, el volumen ya es
   efectivo. Si se capturan volúmenes totales, --muerto 0.30 resta el volumen bajo el orificio.

B) Validar el modelo contra el experimento completo (Fase 6)
   Corre RK4 con las MISMAS condiciones iniciales y el mismo intervalo que
   el experimento, interpola en los tiempos medidos y calcula
   RMSE, MAE, MAPE y R^2 para cada tanque. Genera la gráfica Vexp vs Vsim.

       python validacion.py validar ../datos/experimento.csv \
              --k1 0.12 --k2 0.05 --Qin 0 --unidad_t s --unidad_V L

Formato de los CSV (encabezados obligatorios en la primera fila):
   Opción 1 (recomendada): alturas en cm medidas DESDE EL ORIFICIO de salida,
       t,h1_cm,h2_cm      -> el programa calcula V = area*h (area = 103 cm^2 por omisión)
   Opción 2: volúmenes en L,
       t,V1,V2
       0,1.50,0.00
       10,1.32,0.17
       ...
   Unidades libres pero consistentes (por ejemplo, t en s y V en L).
   Una celda vacía significa que no se midió ese tanque en ese instante.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataclasses import asdict

from scall_rk4 import Parametros, simular, rk4, DIR_FIG, DIR_TAB


# ---------------------------------------------------------------------------
def leer_csv(ruta):
    """Lee un CSV con columnas t, V1, V2 (V1 o V2 pueden faltar o estar vacías)."""
    with open(ruta, newline="") as fh:
        filas = list(csv.DictReader(fh))
    filas = [f for f in filas if (f.get("t") or "").strip() != ""]  # ignora filas sin tiempo
    if not filas:
        raise SystemExit(f"{ruta} no tiene datos (llena la columna t).")
    datos = {}
    for col in filas[0].keys():
        datos[col.strip()] = np.array(
            [float(f[col]) if f[col] not in ("", None) else np.nan for f in filas]
        )
    return datos


# ---------------------------------------------------------------------------
# A) Estimación de k
# ---------------------------------------------------------------------------
def estimar_k(t, V):
    """Regresión lineal de ln V contra t. Devuelve k, error estándar, R^2, V0."""
    m = np.isfinite(V) & (V > 0)
    t, y = t[m], np.log(V[m])
    n = len(t)
    if n < 3:
        raise SystemExit("Se necesitan al menos 3 mediciones positivas.")
    A = np.vstack([np.ones(n), t]).T
    (b0, b1), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (b0 + b1 * t)
    s2 = resid @ resid / (n - 2)
    se_b1 = np.sqrt(s2 / np.sum((t - t.mean()) ** 2))
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    return -b1, se_b1, r2, np.exp(b0)


# Valores críticos t de Student (95 %, dos colas) para pocos grados de libertad
T_975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31,
         9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}


def t_critico(gl):
    """t_{0.975, gl}; para gl no tabulado usa el valor tabulado inmediato inferior (conservador)."""
    claves = [g for g in T_975 if g <= gl]
    return T_975[max(claves)] if claves else T_975[1]


def graficar_ajuste(t, V, k, V0, nombre, unidad_t, unidad_V):
    os.makedirs(DIR_FIG, exist_ok=True)
    tt = np.linspace(np.nanmin(t), np.nanmax(t), 300)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, V, "o", label="Mediciones")
    ax.plot(tt, V0 * np.exp(-k * tt), "-", label=f"Ajuste $V_0 e^{{-kt}}$, $k$ = {k:.4g}")
    ax.set_title(f"Estimación del coeficiente a partir del vaciado ({nombre})")
    ax.set_xlabel(f"Tiempo $t$ [{unidad_t}]")
    ax.set_ylabel(f"Volumen [{unidad_V}]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    ruta = os.path.join(DIR_FIG, f"ajuste_k_{nombre}.pdf")
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


# ---------------------------------------------------------------------------
# A2) Comparación de leyes de vaciado con alturas (lineal vs. Torricelli)
# ---------------------------------------------------------------------------
def _recta(x, y):
    A = np.vstack([np.ones_like(x), x]).T
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def comparar_modelos(t, h, H, nombre="k1"):
    """Ajusta tres leyes de vaciado a las alturas h(t) medidas desde el orificio:

    1) Lineal en V (modelo del proyecto):  dh/dt = -k h          -> ln h lineal en t
    2) Torricelli sin desnivel:            dh/dt = -c sqrt(h)    -> sqrt(h) lineal en t
    3) Torricelli con desnivel H de la manguera (la columna de agua en la
       manguera aumenta la carga):         dh/dt = -c sqrt(h+H)  -> sqrt(h+H) lineal en t

    Compara las predicciones en h con R^2 y RMSE, y estima el tiempo de vaciado.
    También busca el H que mejor ajusta, para contrastarlo con el desnivel medido.
    """
    m = np.isfinite(t) & np.isfinite(h) & (h > 0)
    t, h = t[m], h[m]
    sst = np.sum((h - h.mean()) ** 2)

    def evaluar(Hx):
        b = _recta(t, np.sqrt(h + Hx))
        pred = lambda tt: np.clip(b[0] + b[1] * tt, 0, None) ** 2 - Hx
        r = h - pred(t)
        t_vacio = (np.sqrt(Hx) - b[0]) / b[1]
        return b, pred, r, t_vacio

    res = {}
    b = _recta(t, np.log(h))
    pe = lambda tt: np.exp(b[0] + b[1] * tt)
    r = h - pe(t)
    res["Lineal ($dV/dt=-kV$)"] = dict(param=f"$k={-b[1]:.4f}$ s$^{{-1}}$", pred=pe, r=r, t_vacio=np.inf)
    for etiqueta, Hx in (("Torricelli, $H=0$", 0.0), (f"Torricelli, $H={H:g}$ cm", H)):
        bb, pr, rr, tv = evaluar(Hx)
        res[etiqueta] = dict(param=f"pendiente de $\\sqrt{{h+H}}$: ${bb[1]:.4f}$", pred=pr, r=rr, t_vacio=tv)
    Hs = np.linspace(0, 300, 3001)
    H_opt = Hs[np.argmin([np.sum(evaluar(x)[2] ** 2) for x in Hs])]
    for d in res.values():
        d["R2"] = 1 - d["r"] @ d["r"] / sst
        d["RMSE"] = np.sqrt(np.mean(d["r"] ** 2))

    os.makedirs(DIR_FIG, exist_ok=True)
    tt = np.linspace(0, max(t.max() * 1.35, 1), 300)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(t, h, "ko", label="Mediciones")
    estilos = ["-", "--", "-."]
    for (etq, d), ls in zip(res.items(), estilos):
        y = d["pred"](tt)
        y = np.where(y >= 0, y, np.nan)
        ax.plot(tt, y, ls, label=f"{etq}: $R^2$ = {d['R2']:.4f}")
    ax.set_title("Vaciado del tanque: comparación de leyes de flujo")
    ax.set_xlabel("Tiempo $t$ [s]")
    ax.set_ylabel("Altura sobre el orificio $h$ [cm]")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, f"modelos_{nombre}.pdf"))
    plt.close(fig)

    os.makedirs(DIR_TAB, exist_ok=True)
    with open(os.path.join(DIR_TAB, f"modelos_{nombre}.tex"), "w") as fh:
        fh.write("% Archivo generado por validacion.py: no editar a mano.\n")
        fh.write("\\begin{tabular}{l S[table-format=1.4] S[table-format=1.2] c}\n\\toprule\n")
        fh.write("Ley de vaciado & {$R^2$} & {RMSE [cm]} & {Tiempo de vaciado [s]} \\\\\n\\midrule\n")
        for etq, d in res.items():
            tv = "$\\infty$" if not np.isfinite(d["t_vacio"]) else f"{d['t_vacio']:.1f}"
            fh.write(f"{etq} & {d['R2']:.4f} & {d['RMSE']:.2f} & {tv} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
        fh.write(f"\\newcommand{{\\Hoptimo{nombre[-1] == '1' and 'uno' or 'dos'}}}{{{H_opt:.0f}}}\n")
    return res, H_opt


# ---------------------------------------------------------------------------
# B) Validación
# ---------------------------------------------------------------------------
def metricas(y_exp, y_sim):
    m = np.isfinite(y_exp)
    e, s = y_exp[m], y_sim[m]
    r = e - s
    rmse = np.sqrt(np.mean(r ** 2))
    mae = np.mean(np.abs(r))
    nz = np.abs(e) > 1e-12          # MAPE solo donde V_exp != 0
    mape = 100 * np.mean(np.abs(r[nz] / e[nz])) if nz.any() else np.nan
    r2 = 1 - np.sum(r ** 2) / np.sum((e - e.mean()) ** 2)
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, R2=r2, n=int(m.sum()))


def ajustar_torricelli(t, h, H=None):
    """Ajusta dh/dt = -c sqrt(h+H) a un vaciado (sqrt(h+H) lineal en t).

    Si H es None, se elige el H (0-300 cm) que minimiza el error en h.
    Devuelve c [cm^0.5/s] y H [cm]."""
    m = np.isfinite(t) & np.isfinite(h) & (h > 0)
    t, h = t[m], h[m]

    def sse(Hx):
        b = _recta(t, np.sqrt(h + Hx))
        pred = np.clip(b[0] + b[1] * t, 0, None) ** 2 - Hx
        return np.sum((h - pred) ** 2), b

    if H is None:
        Hs = np.linspace(0, 300, 3001)
        H = Hs[np.argmin([sse(x)[0] for x in Hs])]
    b = sse(H)[1]
    return -2 * b[1], H


def simular_torricelli(c1, H1, c2, H2, h10, h20, tf, paso):
    """RK4 del sistema no lineal en alturas (misma sección A_b en ambos tanques):
        dh1/dt = -q1,   dh2/dt = q1 - q2,   qi = ci sqrt(hi + Hi) si hi > 0, 0 si no.
    """
    def f(_, y):
        q1 = c1 * np.sqrt(y[0] + H1) if y[0] > 0 else 0.0
        q2 = c2 * np.sqrt(y[1] + H2) if y[1] > 0 else 0.0
        return np.array([-q1, q1 - q2])

    t, Y = rk4(f, 0.0, [h10, h20], tf, paso)
    return t, np.clip(Y[:, 0], 0, None), np.clip(Y[:, 1], 0, None)


def validar(datos, p: Parametros, unidad_t, unidad_V, etiqueta="val", area=103.0,
            sk=None, torr=None, excluir_t0=True):
    """Compara el experimento con el modelo lineal (RK4) y, opcionalmente, con el
    modelo de Torricelli calibrado con los vaciados (torr = (c1, H1, c2, H2)).

    sk = (s_k1, s_k2): errores estándar de k; si se dan, se dibuja la banda del 95 %
    de la predicción lineal (Monte Carlo con k ~ Normal(k, s_k)).
    Los instantes con t = 0 son la condición inicial impuesta y no cuentan en las métricas.
    """
    t_exp = datos["t"]
    usar = t_exp > 0 if excluir_t0 else np.ones_like(t_exp, bool)
    ts, V1s, V2s = simular(p)
    modelos = {"Lineal": (ts, V1s, V2s)}
    if torr is not None:
        c1, H1, c2, H2 = torr
        tt, h1, h2 = simular_torricelli(c1, H1, c2, H2, p.V10 * 1000 / area,
                                        p.V20 * 1000 / area, p.tf, p.h)
        modelos["Torricelli"] = (tt, area * h1 / 1000, area * h2 / 1000)

    res = {}
    for nom, (tm, a1, a2) in modelos.items():
        sim = {"V1": np.interp(t_exp, tm, a1), "V2": np.interp(t_exp, tm, a2)}
        for c in ("V1", "V2"):
            if c in datos and np.isfinite(datos[c][usar]).any():
                m = metricas(np.where(usar, datos[c], np.nan), sim[c])
                i = int(np.argmax(a2))
                m.update(pico=a2[i], t_pico=tm[i])
                res[(nom, c)] = m

    # Banda de incertidumbre de la predicción lineal (k dentro de su IC)
    banda = None
    if sk is not None:
        rng = np.random.default_rng(0)
        curvas = []
        for _ in range(400):
            q = Parametros(**{**asdict(p), "k1": rng.normal(p.k1, sk[0]),
                              "k2": rng.normal(p.k2, sk[1])})
            curvas.append(simular(q)[2])
        curvas = np.array(curvas)
        banda = np.percentile(curvas, [2.5, 97.5], axis=0)

    # Gráfica Vexp vs Vsim
    os.makedirs(DIR_FIG, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    col = {"V1": "#1f77b4", "V2": "#d62728"}
    estilo = {"Lineal": "-", "Torricelli": "--"}
    if banda is not None:
        ax.fill_between(ts, banda[0], banda[1], color=col["V2"], alpha=0.12, lw=0,
                        label="$V_2$ lineal, banda 95 % por $k_1, k_2$")
    for nom, (tm, a1, a2) in modelos.items():
        ax.plot(tm, a1, estilo[nom], color=col["V1"], lw=1.2, label=f"$V_1$ simulado ({nom})")
        ax.plot(tm, a2, estilo[nom], color=col["V2"], lw=1.6, label=f"$V_2$ simulado ({nom})")
    for c in ("V1", "V2"):
        if c in datos and np.isfinite(datos[c]).any():
            ax.plot(t_exp, datos[c], "o", ms=7, mfc="none", mew=1.5, color=col[c],
                    label=f"$V_{c[1]}$ experimental")
    ax.set_title("Validación: volumen experimental frente a volumen simulado")
    ax.set_xlabel(f"Tiempo $t$ [{unidad_t}]")
    ax.set_ylabel(f"Volumen efectivo [{unidad_V}]")
    ax.set_xlim(0, p.tf)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, f"validacion_{etiqueta}.pdf"))
    plt.close(fig)

    # Tabla LaTeX de métricas
    os.makedirs(DIR_TAB, exist_ok=True)
    with open(os.path.join(DIR_TAB, f"metricas_{etiqueta}.tex"), "w") as fh:
        fh.write("% Archivo generado por validacion.py: no editar a mano.\n")
        fh.write("\\begin{tabular}{ll S[table-format=1.3] S[table-format=1.3] "
                 "S[table-format=2.1] S[table-format=-1.2] c S[table-format=1.2] S[table-format=2.1]}\n\\toprule\n")
        fh.write(f"Modelo & Tanque & {{RMSE [{unidad_V}]}} & {{MAE [{unidad_V}]}} & {{MAPE [\\%]}} & "
                 f"{{$R^2$}} & $n$ & {{$V_{{2,\\max}}$ [{unidad_V}]}} & {{$t_{{\\max}}$ [{unidad_t}]}} \\\\\n\\midrule\n")
        for (nom, c), m in res.items():
            fh.write(f"{nom} & $V_{c[1]}$ & {m['RMSE']:.3f} & {m['MAE']:.3f} & {m['MAPE']:.1f} & "
                     f"{m['R2']:.2f} & {m['n']} & {m['pico']:.2f} & {m['t_pico']:.1f} \\\\\n")
        if "V2" in datos:
            v = datos["V2"]
            i = int(np.nanargmax(v))
            fh.write(f"Experimento & $V_2$ & {{---}} & {{---}} & {{---}} & {{---}} & {{---}} & "
                     f"{v[i]:.2f} & {t_exp[i]:.1f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    # Tabla punto a punto de T2 en alturas (cm), más fácil de comparar con la escala
    if "V2" in datos:
        with open(os.path.join(DIR_TAB, f"puntos_{etiqueta}.tex"), "w") as fh:
            fh.write("% Archivo generado por validacion.py: no editar a mano.\n")
            cols = " ".join(["S[table-format=1.1] S[table-format=-1.1]"] * len(modelos))
            fh.write(f"\\begin{{tabular}}{{S[table-format=2.2] S[table-format=1.0] {cols}}}\n\\toprule\n")
            cab = " & ".join(f"{{$h_2$ {nom if nom == 'Torricelli' else nom.lower()} [cm]}} & {{Error [cm]}}" for nom in modelos)
            fh.write(f"{{$t$ [{unidad_t}]}} & {{$h_2$ medida [cm]}} & {cab} \\\\\n\\midrule\n")
            for j in np.where(usar & np.isfinite(datos["V2"]))[0]:
                hexp = datos["V2"][j] * 1000 / area
                celdas = []
                for tm, _, a2 in modelos.values():
                    hm = np.interp(t_exp[j], tm, a2) * 1000 / area
                    e = round(hexp - hm, 1) + 0.0   # evita "-0.0"
                    celdas += [f"{hm:.1f}", f"{e:.1f}"]
                fh.write(f"{t_exp[j]:.2f} & {hexp:.0f} & " + " & ".join(celdas) + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="modo", required=True)

    a = sub.add_parser("estimar", help="estimar k con un ensayo de vaciado")
    a.add_argument("csv")
    a.add_argument("--columna", default="V1", help="V1 (para k1) o V2 (para k2)")
    a.add_argument("--unidad_t", default="s")
    a.add_argument("--unidad_V", default="L")
    a.add_argument("--area", type=float, default=103.0,
                   help="área de la sección de la botella en cm^2 (para columnas h1_cm, h2_cm)")
    a.add_argument("--muerto", type=float, default=0.0,
                   help="volumen muerto bajo el orificio que se resta de cada lectura (p. ej. 0.30 L)")
    a.add_argument("--vmin", type=float, default=0.0,
                   help="solo usar lecturas con volumen efectivo >= vmin")

    c = sub.add_parser("modelos", help="comparar ley lineal y Torricelli con alturas")
    c.add_argument("csv")
    c.add_argument("--columna", default="h1_cm")
    c.add_argument("--H", type=float, default=45.0, help="desnivel de la manguera bajo el orificio [cm]")

    b = sub.add_parser("validar", help="comparar experimento y simulación")
    b.add_argument("csv")
    b.add_argument("--k1", type=float, required=True)
    b.add_argument("--k2", type=float, required=True)
    b.add_argument("--Qin", type=float, default=0.0, help="caudal de entrada del prototipo")
    b.add_argument("--h", type=float, default=None, help="paso de RK4 (por omisión, tf/500)")
    b.add_argument("--unidad_t", default="s")
    b.add_argument("--unidad_V", default="L")
    b.add_argument("--etiqueta", default="prototipo")
    b.add_argument("--area", type=float, default=103.0,
                   help="área de la sección de la botella en cm^2 (para columnas h1_cm, h2_cm)")
    b.add_argument("--muerto", type=float, default=0.0,
                   help="volumen muerto que se resta de cada lectura (p. ej. 0.30 L)")
    b.add_argument("--h10", type=float, default=None,
                   help="altura inicial de T1 en cm, si el CSV no trae h1_cm en t = 0")
    b.add_argument("--h20", type=float, default=None, help="altura inicial de T2 en cm")
    b.add_argument("--tf", type=float, default=None, help="tiempo final de la simulación")
    b.add_argument("--sk1", type=float, default=None, help="error estándar de k1 (banda 95 %%)")
    b.add_argument("--sk2", type=float, default=None, help="error estándar de k2 (banda 95 %%)")
    b.add_argument("--vaciados", nargs=2, metavar=("T1.csv", "T2.csv"), default=None,
                   help="vaciados con t,h1_cm y t,h2_cm: calibra y compara el modelo de Torricelli")

    args = ap.parse_args()
    datos = leer_csv(args.csv)
    if args.modo == "modelos":
        args.area, args.muerto = 103.0, 0.0
    # Alturas medidas desde el orificio de salida -> volumen efectivo V = A*h.
    for c in ("1", "2"):
        if f"h{c}_cm" in datos:
            datos[f"V{c}"] = args.area * datos[f"h{c}_cm"] / 1000.0   # cm^3 -> L
    # Si se capturaron volúmenes totales de la escala, restar el volumen muerto.
    for c in ("V1", "V2"):
        if c in datos:
            datos[c] = datos[c] - args.muerto

    if args.modo == "modelos":
        nombre = "k1" if "1" in args.columna else "k2"
        res, H_opt = comparar_modelos(datos["t"], datos[args.columna], args.H, nombre)
        for etq, d in res.items():
            print(f"{etq:28s} R2={d['R2']:.4f}  RMSE={d['RMSE']:.2f} cm  t_vacio={d['t_vacio']:.1f} s")
        print(f"H que mejor ajusta: {H_opt:.0f} cm")
        return

    if args.modo == "estimar":
        t, V = datos["t"], datos[args.columna].copy()
        V[V < args.vmin] = np.nan   # descarta lecturas con muy poco volumen
        k, se, r2, V0 = estimar_k(t, V)
        nombre = "k1" if args.columna == "V1" else "k2"
        graficar_ajuste(t, V, k, V0, nombre, args.unidad_t, args.unidad_V)
        n = int(np.sum(np.isfinite(V) & (V > 0)))
        tc = t_critico(n - 2)
        print(f"{nombre} = {k:.5g} 1/{args.unidad_t}   error estándar = {se:.2g}   "
              f"IC 95 %: {k - tc*se:.4g} a {k + tc*se:.4g}  (n = {n}, t = {tc})")
        print(f"R^2 = {r2:.4f}   V0 ajustado = {V0:.4g} {args.unidad_V}   tau = 1/k = {1/k:.3g} {args.unidad_t}")
    else:
        t = datos["t"]
        V10 = datos["V1"][0] if "V1" in datos and np.isfinite(datos["V1"][0]) else 0.0
        V20 = datos["V2"][0] if "V2" in datos and np.isfinite(datos["V2"][0]) else 0.0
        if args.h10 is not None:
            V10 = args.area * args.h10 / 1000.0
        if args.h20 is not None:
            V20 = args.area * args.h20 / 1000.0
        tf = args.tf or float(np.nanmax(t))
        p = Parametros(Ac=0, eta=0, P=0, k1=args.k1, k2=args.k2, V10=V10, V20=V20,
                       tf=tf, h=args.h or tf / 1000, Qin=args.Qin)
        sk = (args.sk1, args.sk2) if args.sk1 and args.sk2 else None
        torr = None
        if args.vaciados:
            v1, v2 = leer_csv(args.vaciados[0]), leer_csv(args.vaciados[1])
            c1, H1 = ajustar_torricelli(v1["t"], v1["h1_cm"])
            c2, H2 = ajustar_torricelli(v2["t"], v2["h2_cm"])
            torr = (c1, H1, c2, H2)
            print(f"Torricelli calibrado: c1={c1:.4f}, H1={H1:.1f} cm; c2={c2:.4f}, H2={H2:.1f} cm")
        res = validar(datos, p, args.unidad_t, args.unidad_V, args.etiqueta, args.area, sk, torr)
        for (nom, c), m in res.items():
            print(f"{nom:10s} {c}: RMSE={m['RMSE']:.4g}  MAE={m['MAE']:.4g}  MAPE={m['MAPE']:.2f}%  "
                  f"R2={m['R2']:.4f}  (n={m['n']})  pico V2={m['pico']:.3f} en t={m['t_pico']:.1f}")

if __name__ == "__main__":
    main()
