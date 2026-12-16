"""Métricas de evaluación (MSE, MAPE, IAWR) y generación de gráficos/reportes."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd


def calcular_mse(actual: Sequence[float], predicho: Sequence[float]) -> float:
    """Error cuadrático medio de entrenamiento E (Ec. 16 del artículo)."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicho, dtype=float)
    if a.shape != p.shape or a.size == 0:
        raise ValueError("Los arreglos actual y predicho deben tener la misma longitud > 0.")
    return float(np.mean((a - p) ** 2))


def calcular_mape(actual: Sequence[float], predicho: Sequence[float]) -> float:
    """Mean Absolute Percentage Error en % (Ec. 17 del artículo).

    Omite muestras con valor real 0 para evitar división por cero.
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicho, dtype=float)
    if a.shape != p.shape or a.size == 0:
        raise ValueError("Los arreglos actual y predicho deben tener la misma longitud > 0.")

    mask = a != 0.0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100.0)


def calcular_iawr_interseccion(
    tiempo_espera_total_s: float,
    total_vehiculos: int,
) -> float:
    """Intersection Average Waiting Rate (tiempo promedio de espera por vehículo)."""
    if total_vehiculos <= 0:
        return 0.0
    return float(tiempo_espera_total_s) / float(total_vehiculos)


def calcular_reduccion_iawr(iawr_fijo: float, iawr_mtlcs: float) -> float:
    """Porcentaje de reducción de IAWR respecto al semáforo de tiempos fijos."""
    if iawr_fijo <= 0:
        return 0.0
    return ((iawr_fijo - iawr_mtlcs) / iawr_fijo) * 100.0


def guardar_resultados_csv(
    registros: Iterable[Dict],
    ruta_salida: str | Path,
) -> Path:
    """Guarda una lista de diccionarios en formato CSV."""
    path = Path(ruta_salida)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(registros))
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def graficar_comparacion_prediccion(
    actual: Sequence[float],
    predicho: Sequence[float],
    ruta_salida: str | Path,
    titulo: str = "Flujo vehicular: real vs. predicho (BPNN)",
) -> Path:
    """Genera gráfico similar a la Fig. 6 del artículo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(ruta_salida)
    path.parent.mkdir(parents=True, exist_ok=True)

    mape = calcular_mape(actual, predicho)
    x = np.arange(1, len(actual) + 1)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, actual, label="Flujo real", linewidth=1.8)
    ax.plot(x, predicho, label=f"Predicción BPNN (MAPE={mape:.2f}%)", linewidth=1.6, linestyle="--")
    ax.set_title(titulo)
    ax.set_xlabel("Intervalo (t_int)")
    ax.set_ylabel("Flujo vehicular (veh/intervalo)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def graficar_comparacion_iawr(
    iawr_fijo_por_interseccion: Dict[str, float],
    iawr_mtlcs_por_interseccion: Dict[str, float],
    ruta_salida: str | Path,
    titulo: str = "Comparación IAWR: Tiempos Fijos vs. MTLCS",
) -> Path:
    """Genera gráfico de barras comparativo similar a la Fig. 8 del artículo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(ruta_salida)
    path.parent.mkdir(parents=True, exist_ok=True)

    etiquetas = list(iawr_fijo_por_interseccion.keys())
    vals_fijo = [iawr_fijo_por_interseccion[k] for k in etiquetas]
    vals_mtlcs = [iawr_mtlcs_por_interseccion.get(k, 0.0) for k in etiquetas]
    reducciones = [calcular_reduccion_iawr(f, m) for f, m in zip(vals_fijo, vals_mtlcs)]

    x = np.arange(len(etiquetas))
    ancho = 0.36

    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.bar(x - ancho / 2, vals_fijo, ancho, label="Tiempos Fijos")
    ax1.bar(x + ancho / 2, vals_mtlcs, ancho, label="MTLCS (BPNN+GA+MPC)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(etiquetas)
    ax1.set_xlabel("Intersección")
    ax1.set_ylabel("IAWR (s/veh)")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, reducciones, color="tab:green", marker="o", linewidth=2.0, label="Reducción (%)")
    ax2.set_ylabel("Reducción (%)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    ax1.set_title(titulo)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def graficar_evolucion_horaria_iawr(
    etiquetas_hora: Sequence[str],
    iawr_fijo_hora: Sequence[float],
    iawr_mtlcs_hora: Sequence[float],
    ruta_salida: str | Path,
    titulo: str = "Evolución horaria IAWR (06:00–22:00): Tiempos Fijos vs. MTLCS",
) -> Path:
    """Genera gráfico de líneas horario similar a la Fig. 7 del artículo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(ruta_salida)
    path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(etiquetas_hora))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(x, iawr_fijo_hora, marker="o", linewidth=2.0, label="Tiempos Fijos")
    ax.plot(x, iawr_mtlcs_hora, marker="s", linewidth=2.0, label="MTLCS coordinado (BPNN+GA+MPC)")
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas_hora, rotation=30, ha="right")
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("IAWR promedio (s/veh)")
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
