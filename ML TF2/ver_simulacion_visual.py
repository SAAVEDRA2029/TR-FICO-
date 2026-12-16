"""Lanza sumo-gui sobre el mapa REAL OpenStreetMap de Av. Javier Prado Este
con polígonos (parques, universidades y manzanas), Corredor Rojo en carril derecho
y control MTLCS en hora punta (07:00–08:00).

Uso:
    python ver_simulacion_visual.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import cargar_config
from src.simulador_osm_traci import ejecutar_simulacion_osm

OSM_DEMO_CFG = ROOT_DIR / "sumo_network" / "osm_real" / "javier_prado_demo_07_08.sumocfg"


def main() -> None:
    cfg = cargar_config()
    print("=== DEMO VISUAL SUMO-GUI | AV. JAVIER PRADO ESTE (OSM REAL) ===")
    print("Incluye: parques, universidades, manzanas y 5 cruces arteriales (E, C, A, B, D)")
    print(f"Config SUMO: {OSM_DEMO_CFG}")
    print("Pulsa Play en sumo-gui y ajusta Delay a ~150 ms para grabar el video.")

    res = ejecutar_simulacion_osm(
        modo="mtlcs",
        cfg=cfg,
        usar_gui=True,
        sumocfg_path=OSM_DEMO_CFG,
        duracion_s=3600,
        progreso_cada_segundos=600,
    )

    print("\n=== DEMO FINALIZADA ===")
    print(f"IAWR promedio (corredor real): {res['iawr_promedio']:.2f} s/veh")
    print(f"IAWR A (Av. La Molina):        {res['iawr_por_interseccion']['A']:.2f} s/veh")
    print(f"MAPE predicción BPNN:          {res['mape_prediccion_pct']:.2f}%")


if __name__ == "__main__":
    main()
