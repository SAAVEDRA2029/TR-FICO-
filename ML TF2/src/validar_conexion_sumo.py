"""Valida la conexión Python <-> SUMO mediante TraCI en la red de prueba."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import cargar_config


def verificar_entorno() -> tuple[bool, str | None]:
    """Comprueba SUMO_HOME, binario sumo, red compilada y librería traci."""
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    sumo_home = os.environ.get("SUMO_HOME")
    print(f"SUMO_HOME: {sumo_home if sumo_home else 'NO CONFIGURADO'}")

    sumo_bin = shutil.which("sumo")
    if not sumo_bin and sumo_home:
        candidato = Path(sumo_home) / "bin" / "sumo.exe"
        if candidato.exists():
            sumo_bin = str(candidato)
    print(f"Binario sumo: {sumo_bin if sumo_bin else 'NO ENCONTRADO'}")

    try:
        import traci  # noqa: F401
        print("Paquete Python traci: OK")
        traci_ok = True
    except ImportError:
        print("Paquete Python traci: NO INSTALADO")
        traci_ok = False

    ok = bool(sumo_bin and traci_ok)
    return ok, sumo_bin


def ejecutar_prueba_traci(pasos: int = 60) -> int:
    cfg = cargar_config()
    sumocfg_path = ROOT_DIR / cfg["simulacion"]["archivo_sumocfg"]
    net_path = ROOT_DIR / cfg["simulacion"]["archivo_red"]

    ok, sumo_bin = verificar_entorno()
    if not ok:
        print(
            "\n[BLOQUEADO] No se puede iniciar la simulación TraCI todavía.\n"
            "Instala Eclipse SUMO en Windows y el paquete Python:\n"
            "  1) winget install EclipseFoundation.SUMO  (o instalador oficial)\n"
            "  2) Verifica que SUMO_HOME y PATH incluyan la carpeta bin de SUMO\n"
            "  3) pip install -r requirements.txt\n"
            "  4) python src/generar_red_sumo.py\n"
            "  5) python src/validar_conexion_sumo.py"
        )
        return 1

    if not net_path.exists():
        print(
            f"\n[AVISO] Falta {net_path}. Ejecuta primero:\n"
            "  python src/generar_red_sumo.py"
        )
        return 1

    import traci

    cmd = [
        sumo_bin,
        "-c", str(sumocfg_path),
        "--no-step-log", "true",
        "--waiting-time-memory", "1000",
    ]
    print(f"\nIniciando SUMO via TraCI ({pasos} pasos)...")
    traci.start(cmd)
    try:
        tls_ids = traci.trafficlight.getIDList()
        print(f"Semáforos detectados ({len(tls_ids)}): {tls_ids}")
        for step in range(pasos):
            traci.simulationStep()
            if step in (0, pasos // 2, pasos - 1):
                veh_ids = traci.vehicle.getIDList()
                estado_a = (
                    traci.trafficlight.getRedYellowGreenState("A")
                    if "A" in tls_ids
                    else "N/A"
                )
                print(
                    f"  t={step + 1:3d}s | vehículos en red={len(veh_ids):3d} | "
                    f"estado semáforo A='{estado_a}'"
                )
        print("[OK] Conexión Python-SUMO (TraCI) validada correctamente.")
        return 0
    finally:
        traci.close()


if __name__ == "__main__":
    raise SystemExit(ejecutar_prueba_traci())
