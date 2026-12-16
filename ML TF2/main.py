"""Ejecución final del experimento MTLCS-JP vs. Tiempos Fijos (06:00–22:00)
sobre el corredor real OSM de Av. Javier Prado Este (5 avenidas arteriales).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import cargar_config
from src.metricas import (
    calcular_reduccion_iawr,
    graficar_comparacion_iawr,
    graficar_evolucion_horaria_iawr,
    guardar_resultados_csv,
)
from src.simulador_osm_traci import ejecutar_simulacion_osm, verificar_corredor_osm

OSM_DIR = ROOT_DIR / "sumo_network" / "osm_real"
META_PATH = OSM_DIR / "mapa_corredor_real.json"


def main(duracion_limite: int | None = None) -> None:
    t0 = time.perf_counter()
    cfg = cargar_config()

    # Verificar automáticamente los nombres reales de las 5 avenidas desde OSM
    etiquetas_av, distancias_m = verificar_corredor_osm(META_PATH)

    escenario = "perfil_diario_dos_picos"
    perfil = cfg["demanda_vehicular"]["escenarios"][escenario]
    hora_ini = int(perfil["hora_inicio"])
    hora_fin = int(perfil["hora_fin"])
    duracion_s = int(duracion_limite) if duracion_limite is not None else (hora_fin - hora_ini) * 3600
    num_horas = max(1, (duracion_s + 3599) // 3600)
    etiquetas_hora = [f"{h:02d}:00" for h in range(hora_ini, min(hora_fin, hora_ini + num_horas))]

    sumocfg_path = OSM_DIR / "javier_prado_dos_picos.sumocfg"
    out_dir = ROOT_DIR / "data" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)

    inters = ["E", "C", "A", "B", "D"]
    print(f"=== EXPERIMENTO REAL OSM: AV. JAVIER PRADO ESTE ({hora_ini:02d}:00–{hora_ini + num_horas:02d}:00) ===")
    print("Avenidas verificadas en OSM:")
    for k in inters:
        print(f"  {k}: {etiquetas_av[k]} (dist={distancias_m.get(k, 0.0):.0f} m)")

    print(f"\n[1/2] Ejecutando Tiempos Fijos estricto ({duracion_s:,} s)...")
    res_fijo = ejecutar_simulacion_osm(
        modo="fijo",
        cfg=cfg,
        sumocfg_path=sumocfg_path,
        duracion_s=duracion_s,
        progreso_cada_segundos=max(3600, duracion_s // 4),
    )
    guardar_resultados_csv(res_fijo["bitacora"], out_dir / "dos_picos_fijo.csv")  # type: ignore[arg-type]

    print(f"\n[2/2] Ejecutando MTLCS-JP (reacción 180 s + Onda Verde + Corredor Rojo 4x) ({duracion_s:,} s)...")
    res_mtlcs = ejecutar_simulacion_osm(
        modo="mtlcs",
        cfg=cfg,
        sumocfg_path=sumocfg_path,
        duracion_s=duracion_s,
        progreso_cada_segundos=max(3600, duracion_s // 4),
        flujos_calibracion_osm=res_fijo["serie_flujos_a"],  # type: ignore[arg-type]
    )
    guardar_resultados_csv(res_mtlcs["bitacora"], out_dir / "dos_picos_mtlcs.csv")  # type: ignore[arg-type]

    iawr_f_int: dict[str, float] = res_fijo["iawr_por_interseccion"]  # type: ignore[assignment]
    iawr_m_int: dict[str, float] = res_mtlcs["iawr_por_interseccion"]  # type: ignore[assignment]
    red_por_int = {k: round(calcular_reduccion_iawr(iawr_f_int[k], iawr_m_int[k]), 2) for k in inters}

    iawr_f_prom = float(res_fijo["iawr_promedio"])  # type: ignore[arg-type]
    iawr_m_prom = float(res_mtlcs["iawr_promedio"])  # type: ignore[arg-type]
    red_total = calcular_reduccion_iawr(iawr_f_prom, iawr_m_prom)
    mape_pct = float(res_mtlcs["mape_prediccion_pct"])  # type: ignore[arg-type]

    resumen = {
        "mapa": "OpenStreetMap real - Av. Javier Prado Este (Lima, Perú)",
        "controlador": "MTLCS-JP (BPNN + GA/MPC + reacción 180 s + Onda Verde + prioridad Corredor Rojo 4x)",
        "escenario": escenario,
        "duracion_segundos": duracion_s,
        "horario": f"{hora_ini:02d}:00 - {hora_ini + num_horas:02d}:00",
        "intersecciones": {k: etiquetas_av[k] for k in inters},
        "iawr_promedio_fijo_s_veh": round(iawr_f_prom, 2),
        "iawr_promedio_mtlcs_s_veh": round(iawr_m_prom, 2),
        "reduccion_total_iawr_pct": round(red_total, 2),
        "mape_prediccion_bpnn_pct": round(mape_pct, 2),
        "iawr_por_interseccion": {
            k: {
                "avenida": etiquetas_av[k],
                "fijo_s_veh": round(iawr_f_int[k], 2),
                "mtlcs_s_veh": round(iawr_m_int[k], 2),
                "reduccion_pct": red_por_int[k],
            }
            for k in inters
        },
        "iawr_horario": [
            {
                "hora": etiquetas_hora[i],
                "fijo_s_veh": round(float(res_fijo["iawr_horario"][i]), 2),  # type: ignore[index]
                "mtlcs_s_veh": round(float(res_mtlcs["iawr_horario"][i]), 2),  # type: ignore[index]
            }
            for i in range(len(etiquetas_hora))
        ],
    }
    resumen_json = out_dir / "resumen_experimento.json"
    resumen_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    # Usar nombres reales verificados en Fig. 8
    fijo_labels = {f"{k}\n{etiquetas_av[k].replace('Avenida ', '').replace('Av. ', '')}": iawr_f_int[k] for k in inters}
    mtlcs_labels = {f"{k}\n{etiquetas_av[k].replace('Avenida ', '').replace('Av. ', '')}": iawr_m_int[k] for k in inters}

    fig7_path = graficar_evolucion_horaria_iawr(
        etiquetas_hora,
        res_fijo["iawr_horario"],  # type: ignore[arg-type]
        res_mtlcs["iawr_horario"],  # type: ignore[arg-type]
        out_dir / "fig7_evolucion_horaria_iawr.png",
        titulo="Evolución horaria IAWR (06:00–22:00) — Av. Javier Prado Este (MTLCS-JP)",
    )
    fig8_path = graficar_comparacion_iawr(
        fijo_labels,
        mtlcs_labels,
        out_dir / "fig8_comparacion_intersecciones_iawr.png",
        titulo="IAWR por intersección real (06:00–22:00): Fijo vs. MTLCS-JP",
    )

    elapsed = time.perf_counter() - t0
    print("\n================ RESUMEN FINAL (MTLCS-JP / OSM REAL) ================")
    print(f"Duración simulada:        {duracion_s:,} s ({hora_ini:02d}:00–{hora_ini + num_horas:02d}:00)")
    print(f"IAWR promedio (Fijo):     {iawr_f_prom:.2f} s/veh")
    print(f"IAWR promedio (MTLCS-JP): {iawr_m_prom:.2f} s/veh")
    print(f"Reducción total IAWR:     {red_total:.2f}%")
    print(f"MAPE predicción BPNN:     {mape_pct:.2f}%")
    print("\nIAWR por avenida (nombres verificados OSM):")
    for k in inters:
        print(
            f"  {k} ({etiquetas_av[k]:30s}): Fijo={iawr_f_int[k]:6.2f} | "
            f"MTLCS-JP={iawr_m_int[k]:6.2f} | Reducción={red_por_int[k]:6.2f}%"
        )
    print("\nArchivos generados:")
    print(f"  - {resumen_json}")
    print(f"  - {fig7_path}")
    print(f"  - {fig8_path}")
    print(f"Tiempo total de ejecución: {elapsed:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimento real OSM Av. Javier Prado Este (MTLCS-JP)")
    parser.add_argument("--duracion", type=int, default=None, help="Duración en segundos (default 57600).")
    args = parser.parse_args()
    main(duracion_limite=args.duracion)