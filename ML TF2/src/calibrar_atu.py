"""Extrae datos oficiales ATU 2026 y calibra config_trafico.json.

Fuentes:
1) data/atu/1_ATU_Corredor_Rojo_buses_e_intervalos_2025-2026.xlsx (hoja '2026')
   - Rutas 201, 204, 206 y 209 -> buses/hora E-O y O-E desde intervalos de paso.
   - Curva horaria normalizada 06:00–22:00 para el eje Este-Oeste (Av. Javier Prado).
2) data/atu/2_ATU_Aforo_Av_La_Molina_P09_mayo2026.xlsx (hoja 'Hoja4')
   - Volúmenes reales por hora y sentido (NS y SN en Av. La Molina).
   - Composición vehicular real (autos, transporte público, carga y motos).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
ATU_DIR = ROOT_DIR / "data" / "atu"
CONFIG_PATH = ROOT_DIR / "config_trafico.json"


def _to_sec(val) -> float | None:
    if pd.isna(val):
        return None
    if isinstance(val, datetime.time):
        return val.hour * 3600 + val.minute * 60 + val.second + val.microsecond / 1e6
    if isinstance(val, datetime.timedelta):
        return val.total_seconds()
    s = str(val).strip()
    if ":" in s:
        p = s.split(":")
        return float(p[0]) * 3600 + float(p[1]) * 60 + float(p[2])
    return None


def extraer_corredor_rojo() -> tuple[pd.DataFrame, dict]:
    p1 = ATU_DIR / "1_ATU_Corredor_Rojo_buses_e_intervalos_2025-2026.xlsx"
    df = pd.read_excel(p1, sheet_name="2026", header=None)
    rows = []
    for _, r in df.iterrows():
        ruta = str(r[1]).strip() if pd.notna(r[1]) else ""
        if ruta in ("201", "204", "206", "209"):
            h_ini = str(r[4]).strip()
            h = int(h_ini.split(":")[0]) if ":" in h_ini else None
            if h is not None and 6 <= h <= 21:
                s_eo = _to_sec(r[7])
                s_oe = _to_sec(r[8])
                b_eo = 3600.0 / s_eo if (s_eo and s_eo > 0) else 0.0
                b_oe = 3600.0 / s_oe if (s_oe and s_oe > 0) else 0.0
                rows.append({"ruta": ruta, "hora": h, "buses_eo": b_eo, "buses_oe": b_oe})

    cr = pd.DataFrame(rows)
    piv = cr.groupby("hora")[["buses_eo", "buses_oe"]].sum().round(2)
    piv["total_buses_h"] = (piv["buses_eo"] + piv["buses_oe"]).round(2)
    max_total = float(piv["total_buses_h"].max())
    piv["multiplicador"] = (piv["total_buses_h"] / max_total).round(3)

    resumen = {
        "rutas": sorted(cr["ruta"].unique().tolist()),
        "pico_manana_hora": int(piv.loc[6:11, "total_buses_h"].idxmax()),
        "pico_tarde_hora": int(piv.loc[14:20, "total_buses_h"].idxmax()),
        "buses_eo_pico": round(float(piv["buses_eo"].max()), 2),
        "buses_oe_pico": round(float(piv["buses_oe"].max()), 2),
        "total_buses_h_pico": round(max_total, 2),
        "por_hora": {
            str(int(h)): {
                "buses_eo": float(row["buses_eo"]),
                "buses_oe": float(row["buses_oe"]),
                "total": float(row["total_buses_h"]),
                "multiplicador": float(row["multiplicador"]),
            }
            for h, row in piv.iterrows()
        },
    }
    return piv, resumen


def extraer_la_molina() -> tuple[pd.DataFrame, dict]:
    p2 = ATU_DIR / "2_ATU_Aforo_Av_La_Molina_P09_mayo2026.xlsx"
    df = pd.read_excel(p2, sheet_name="Hoja4", header=0)
    df["HORA2"] = pd.to_numeric(df["HORA2"], errors="coerce")
    df = df.dropna(subset=["HORA2"]).copy()
    df["HORA2"] = df["HORA2"].astype(int)

    cols_auto = ["AUTO", "TAXI", "PICK UP / VAN", "COLECTTIVO INFORMAL"]
    cols_tp = [
        "BUSES PATICULARES", "C. RURAL (COMBI)", "MICRO", "OMNIBUS",
        "MICRO2", "OMNIBUS3", "ARTICULADO", "B2E", "B3E", "B4E",
    ]
    cols_carga = ["C2E", "C3E", "C4E", "TRAYLER"]
    cols_moto = ["MOTOTAXI", "MOTO"]

    for c in cols_auto + cols_tp + cols_carga + cols_moto:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df["g_auto"] = df[cols_auto].sum(axis=1)
    df["g_tp"] = df[cols_tp].sum(axis=1)
    df["g_carga"] = df[cols_carga].sum(axis=1)
    df["g_moto"] = df[cols_moto].sum(axis=1)
    df["g_total"] = df[["g_auto", "g_tp", "g_carga", "g_moto"]].sum(axis=1)

    por_sent_hora = (
        df.groupby(["SENTIDO", "HORA2"])
        .agg(n_cuartos=("CUARTO_HORA", "count"), vol=("g_total", "sum"))
        .reset_index()
    )
    por_sent_hora["vph_est"] = (por_sent_hora["vol"] * 4.0 / por_sent_hora["n_cuartos"]).round(0)

    # Pico real observado en NS y SN
    ns = por_sent_hora[por_sent_hora["SENTIDO"] == "NS"]
    sn = por_sent_hora[por_sent_hora["SENTIDO"] == "SN"]
    ns_pico = int(ns["vph_est"].max()) if not ns.empty else 0
    sn_pico = int(sn["vph_est"].max()) if not sn.empty else 0

    tot = df[["g_auto", "g_tp", "g_carga", "g_moto", "g_total"]].sum()
    denom = float(tot["g_total"])
    comp = {
        "auto": round(float(tot["g_auto"]) / denom, 4),
        "transporte_publico": round(float(tot["g_tp"]) / denom, 4),
        "carga": round(float(tot["g_carga"]) / denom, 4),
        "moto": round(float(tot["g_moto"]) / denom, 4),
    }

    resumen = {
        "estacion": "P09 - Av. La Molina (mayo 2026)",
        "horas_observadas": sorted(df["HORA2"].unique().tolist()),
        "pico_ns_vph": ns_pico,
        "pico_sn_vph": sn_pico,
        "conteos_por_sentido_hora": por_sent_hora.to_dict(orient="records"),
        "composicion_real": comp,
    }
    return por_sent_hora, resumen


def calibrar_config() -> dict:
    _, res_cr = extraer_corredor_rojo()
    _, res_lm = extraer_la_molina()

    print("=== CORREDOR ROJO 2026 (Rutas 201, 204, 206, 209) ===")
    print(
        f"Pico mañana: {res_cr['pico_manana_hora']:02d}:00 | "
        f"Pico tarde: {res_cr['pico_tarde_hora']:02d}:00 | "
        f"Buses pico E-O={res_cr['buses_eo_pico']}, O-E={res_cr['buses_oe_pico']}, "
        f"Total={res_cr['total_buses_h_pico']} buses/h"
    )

    print("\n=== AV. LA MOLINA P09 (Hoja4, mayo 2026) ===")
    print(f"Horas observadas: {res_lm['horas_observadas']}")
    print(f"Pico NS: {res_lm['pico_ns_vph']} vph | Pico SN: {res_lm['pico_sn_vph']} vph")
    print(f"Composición real: {res_lm['composicion_real']}")

    # Guardar resumen detallado de calibración
    out_path = ATU_DIR / "resumen_calibracion_atu.json"
    reporte = {"corredor_rojo_2026": res_cr, "la_molina_p09_mayo2026": res_lm}
    out_path.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    # Actualizar config_trafico.json con datos reales y ajustes geométricos/pesos
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    # Escalar demanda pico E-W de Av. Javier Prado manteniendo capacidad operable en SUMO
    # usando la relación real de buses E-O / O-E del Corredor Rojo en hora punta (06:00)
    # y los valores reales NS/SN de Av. La Molina (escala representativa para 2 carriles)
    ns_real = float(res_lm["pico_ns_vph"])
    sn_real = float(res_lm["pico_sn_vph"])
    ratio_sn_ns = sn_real / max(ns_real, 1.0)
    ratio_eo_oe = res_cr["buses_eo_pico"] / max(res_cr["buses_oe_pico"], 1.0)

    # Flujos pico calibrados: Av. Javier Prado (3 carriles E-W) y Av. La Molina (2 carriles N-S)
    # Se usa el pico real de P09 para N-S/S-N y se escala E-W acorde a la jerarquía vial y Corredor Rojo.
    cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"] = {
        "oeste_a_este": round(1650 * min(ratio_eo_oe, 1.15), 0),
        "este_a_oeste": 1500,
        "norte_a_sur": round(ns_real * 0.45, 0),
        "sur_a_norte": round(ns_real * 0.45 * ratio_sn_ns, 0),
    }
    cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["descripcion"] = (
        "Hora punta calibrada con ATU 2026 (Corredor Rojo 201/204/206/209 y aforo P09 Av. La Molina)"
    )
    cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_transversal_vecinos_vph"] = {
        "E": 380,
        "C": 440,
        "B": 440,
        "D": 380,
    }

    # Curva horaria real 06:00–22:00 derivada del Corredor Rojo 2026
    mults_cr = {h: data["multiplicador"] for h, data in res_cr["por_hora"].items()}
    cfg["demanda_vehicular"]["escenarios"]["perfil_diario_dos_picos"]["multiplicador_por_hora"] = mults_cr
    cfg["demanda_vehicular"]["escenarios"]["perfil_diario_dos_picos"]["descripcion"] = (
        "Curva horaria oficial 06:00–22:00 calibrada con ATU Corredor Rojo 2026 (rutas 201, 204, 206, 209)"
    )

    # Composición vehicular real desde Hoja4 (auto, bus/TP, carga, moto)
    c = res_lm["composicion_real"]
    # Normalizar para asegurar suma exacta 1.0
    p_auto = round(c["auto"], 3)
    p_bus = round(c["transporte_publico"], 3)
    p_carga = round(c["carga"], 3)
    p_moto = round(1.0 - (p_auto + p_bus + p_carga), 3)
    cfg["demanda_vehicular"]["composicion_flota"] = {
        "auto":  {"proporcion": p_auto,  "length": 4.5,  "maxSpeed": 16.67, "accel": 2.6, "decel": 4.5},
        "bus":   {"proporcion": p_bus,   "length": 11.0, "maxSpeed": 12.50, "accel": 1.2, "decel": 3.5},
        "carga": {"proporcion": p_carga, "length": 8.5,  "maxSpeed": 11.50, "accel": 1.4, "decel": 3.5},
        "moto":  {"proporcion": p_moto,  "length": 2.2,  "maxSpeed": 16.67, "accel": 3.2, "decel": 5.0},
    }

    # Distribución de giros realista para Av. Javier Prado x Av. La Molina
    # (giros a la izquierda mayormente restringidos/canalizados en el eje principal)
    cfg["demanda_vehicular"]["distribucion_giros"] = {
        "nota": "Giros a la izquierda reducidos en eje principal para reflejar restricciones/canalización en Av. Javier Prado.",
        "oeste_a_este": {"recto": 0.84, "izquierda": 0.02, "derecha": 0.14},
        "este_a_oeste": {"recto": 0.84, "izquierda": 0.02, "derecha": 0.14},
        "norte_a_sur":  {"recto": 0.72, "izquierda": 0.06, "derecha": 0.22},
        "sur_a_norte":  {"recto": 0.72, "izquierda": 0.06, "derecha": 0.22},
    }

    # Equilibrar pesos w1–w4 dando mayor prioridad a la demanda local de A (E1, E2)
    # sin perder coordinación con B/C/D/E (E3, E4)
    cfg["ga"]["pesos_fitness"] = {
        "w1": 0.40,
        "w2": 0.35,
        "w3": 0.17,
        "w4": 0.08,
    }
    cfg["simulacion"]["time_to_teleport_segundos"] = 300
    cfg["metadata"]["nota_calibracion"] = (
        "Calibrado con datos oficiales ATU 2026: Corredor Rojo (201, 204, 206, 209) "
        "y Aforo P09 Av. La Molina (mayo 2026, Hoja4)."
    )

    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[OK] Resumen guardado en: {out_path}")
    print(f"[OK] Configuración actualizada en: {CONFIG_PATH}")
    return reporte


if __name__ == "__main__":
    calibrar_config()
