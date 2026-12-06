# SCALL: modelo de dos tanques con EDO, RK4 y validación con prototipo

Código y datos del Entregable 1 de la situación problema *Sistema de Captación y Almacenamiento de Agua de Lluvia (SCALL)*, materia Modelación con ecuaciones diferenciales, Tecnológico de Monterrey, Campus Monterrey.

## Modelo

```
dV1/dt = η·Ac·P − k1·V1
dV2/dt = k1·V1 − k2·V2
```

## Contenido

- `codigo/scall_rk4.py`: integra el sistema con RK4 (implementación propia), verifica contra la solución analítica y estima el orden de convergencia; genera tabla, gráficas y macros LaTeX.
- `codigo/validacion.py`: estima k1 y k2 con los ensayos de vaciado (regresión de ln h contra t), compara leyes de vaciado (lineal y Torricelli) y valida el modelo contra la medición 3 (RMSE, MAE, MAPE, R²).
- `datos/`: mediciones del prototipo (`vaciado_T1.csv`, `vaciado_T2.csv`, `validacion_T2.csv`; alturas en cm medidas desde la punta de la manguera, tiempos en s) y resultados de las simulaciones.

## Uso

```bash
pip install -r requirements.txt
cd codigo
# Edificio (k en 1/día)
python scall_rk4.py --k1 1.0 --k2 0.8 --V10 0 --V20 0 --tf 30 --h 0.25 --cada 8
# Estimación de k1 y k2 con los vaciados del prototipo
python validacion.py estimar ../datos/vaciado_T1.csv --columna V1
python validacion.py estimar ../datos/vaciado_T2.csv --columna V2
python validacion.py modelos ../datos/vaciado_T1.csv
# Validación contra la medición 3 (modelo lineal y Torricelli)
python validacion.py validar ../datos/validacion_T2.csv --k1 0.05610 --k2 0.05048 \
       --sk1 0.0056 --sk2 0.0042 --h10 20 --tf 60 \
       --vaciados ../datos/vaciado_T1.csv ../datos/vaciado_T2.csv
```

Las figuras y tablas se escriben en `figuras/` y `tablas/` en la raíz del repositorio.
