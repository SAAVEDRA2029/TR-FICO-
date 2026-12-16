"""Carga y validación centralizada de config_trafico.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config_trafico.json"


def cargar_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Lee y valida parámetros esenciales desde config_trafico.json."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    validar_config(cfg)
    return cfg


def validar_config(cfg: Dict[str, Any]) -> None:
    """Valida secciones obligatorias, proporciones de giros y coherencia de ciclo."""
    secciones = [
        "simulacion",
        "demanda_vehicular",
        "semaforo_base",
        "bpnn",
        "ga",
        "mpc",
    ]
    faltantes = [s for s in secciones if s not in cfg]
    if faltantes:
        raise ValueError(f"Faltan secciones en config_trafico.json: {faltantes}")

    giros = cfg["demanda_vehicular"]["distribucion_giros"]
    for acceso in ("oeste_a_este", "este_a_oeste", "norte_a_sur", "sur_a_norte"):
        if acceso not in giros:
            raise ValueError(f"Falta distribución de giros para '{acceso}'")
        suma = sum(giros[acceso].values())
        if abs(suma - 1.0) > 1e-6:
            raise ValueError(
                f"La distribución de giros para '{acceso}' suma {suma:.4f} (debe ser 1.0)"
            )

    sb = cfg["semaforo_base"]
    suma_ciclo = (
        sb["verde_base_ew_segundos"]
        + sb["amarillo_ew_segundos"]
        + sb["todo_rojo_ew_segundos"]
        + sb["verde_base_ns_segundos"]
        + sb["amarillo_ns_segundos"]
        + sb["todo_rojo_ns_segundos"]
    )
    if suma_ciclo != sb["ciclo_total_P_segundos"]:
        raise ValueError(
            f"La suma de fases ({suma_ciclo}s) no coincide con "
            f"ciclo_total_P_segundos ({sb['ciclo_total_P_segundos']}s)"
        )

    escenario = cfg["demanda_vehicular"]["escenario_activo"]
    if escenario not in cfg["demanda_vehicular"]["escenarios"]:
        raise ValueError(f"Escenario activo desconocido: '{escenario}'")
