"""Simulador SUMO via TraCI para comparar Semáforo de Tiempos Fijos vs. MTLCS.

Soporta:
- Control coordinado MTLCS en las 5 intersecciones (A, B, C, D, E) usando GT_ref (Ec. 7).
- Suscripciones TraCI por arista para acelerar simulaciones largas (p. ej. 57,600 s).
- Medición de IAWR por intersección, evolución horaria (06:00–22:00) y MAPE de BPNN.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bpnn_model import generar_datos_sinteticos_dos_picos
from src.config_loader import cargar_config
from src.metricas import (
    calcular_iawr_interseccion,
    calcular_mape,
    calcular_reduccion_iawr,
    graficar_comparacion_iawr,
    graficar_evolucion_horaria_iawr,
    guardar_resultados_csv,
)
from src.mpc_controller import MPCController

# Aristas entrantes a la intersección objetivo A (según generar_red_sumo.py)
ARISTAS_ENTRADA_A = {
    "oeste_a_este": "C_to_A",
    "este_a_oeste": "B_to_A",
    "norte_a_sur": "A_N_to_A",
    "sur_a_norte": "A_S_to_A",
}


def _encontrar_sumo(usar_gui: bool = False) -> str:
    nombre = "sumo-gui" if usar_gui else "sumo"
    binario = shutil.which(nombre)
    if not binario:
        sumo_home = os.environ.get("SUMO_HOME")
        if sumo_home:
            candidato = Path(sumo_home) / "bin" / f"{nombre}.exe"
            if candidato.exists():
                binario = str(candidato)
    if not binario:
        raise FileNotFoundError(
            f"No se encontró '{nombre}'. Instala Eclipse SUMO y configura SUMO_HOME/PATH."
        )
    return binario


def _cachear_indices_verdes(traci_mod, tls_ids: set[str]) -> Dict[str, tuple]:
    """Cachea la lógica y los índices de fases verdes para cada semáforo."""
    cache: Dict[str, tuple] = {}
    for tid in tls_ids:
        logicas = traci_mod.trafficlight.getAllProgramLogics(tid)
        if not logicas:
            continue
        logica = logicas[0]
        fases = list(logica.phases)
        idx_verdes = [
            i for i, f in enumerate(fases)
            if "y" not in f.state.lower() and "g" in f.state.lower()
        ]
        if len(idx_verdes) >= 2:
            cache[tid] = (logica, idx_verdes[0], idx_verdes[1])
    return cache


def _aplicar_plan_verde(traci_mod, cache_tls: Dict[str, tuple], tls_id: str, verde_ew: float, verde_ns: float) -> None:
    """Actualiza las duraciones verdes EW y NS preservando la fase actual."""
    if tls_id not in cache_tls:
        return
    logica, idx_ew, idx_ns = cache_tls[tls_id]
    fases = list(logica.phases)
    fases[idx_ew].duration = float(verde_ew)
    fases[idx_ns].duration = float(verde_ns)
    logica.phases = tuple(fases)
    traci_mod.trafficlight.setProgramLogic(tls_id, logica)
    traci_mod.trafficlight.setPhase(tls_id, 0)


def _preparar_controlador_mpc(cfg: Dict) -> MPCController:
    """Crea y entrena el controlador MPC con datos sintéticos calibrados a config_trafico.json."""
    mpc = MPCController(cfg)
    esc = cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"]
    semilla = int(cfg["simulacion"].get("semilla_aleatoria", 42))
    series = {
        acc: generar_datos_sinteticos_dos_picos(
            cfg,
            dias=6,
            flujo_pico_vph=float(esc[acc]),
            semilla=semilla + i,
        )
        for i, acc in enumerate(MPCController.ACCESOS)
    }
    mpc.entrenar_predictores(series)
    return mpc


def ejecutar_simulacion(
    modo: str = "fijo",
    cfg: Dict | None = None,
    usar_gui: bool | None = None,
    mpc: MPCController | None = None,
    sumocfg_override: str | Path | None = None,
    duracion_override: int | None = None,
    coordinar_vecinos: bool = True,
    progreso_cada_segundos: int = 14400,
) -> Dict[str, object]:
    """Corre una simulación en SUMO usando suscripciones TraCI y retorna métricas IAWR y MAPE."""
    if modo not in ("fijo", "mtlcs"):
        raise ValueError("El parámetro 'modo' debe ser 'fijo' o 'mtlcs'.")

    import traci
    import traci.constants as tc

    cfg = cfg or cargar_config()
    sim = cfg["simulacion"]
    sb = cfg["semaforo_base"]
    sumocfg_path = Path(sumocfg_override) if sumocfg_override else (ROOT_DIR / sim["archivo_sumocfg"])
    duracion = int(duracion_override if duracion_override is not None else sim["duracion_segundos"])
    intervalo = int(sim["intervalo_recoleccion_segundos"])
    gui = bool(sim["usar_gui"]) if usar_gui is None else usar_gui
    sumo_bin = _encontrar_sumo(gui)

    if modo == "mtlcs" and mpc is None:
        mpc = _preparar_controlador_mpc(cfg)

    cmd = [
        sumo_bin,
        "-c", str(sumocfg_path),
        "--seed", str(int(sim["semilla_aleatoria"])),
        "--no-step-log", "true",
        "--waiting-time-memory", "1000",
    ]

    inters = list(sim["red_corredor"]["intersecciones"])
    aristas_por_inter: Dict[str, List[str]] = {
        n: [f"{n}_N_to_{n}", f"{n}_S_to_{n}"] for n in inters
    }
    sec_ew = ["W_ext"] + inters + ["E_ext"]
    for i, n in enumerate(inters):
        aristas_por_inter[n].append(f"{sec_ew[i]}_to_{n}")
        aristas_por_inter[n].append(f"{sec_ew[i + 2]}_to_{n}")

    # Mapa inverso arista -> intersección para procesar cada suscripción una sola vez
    aristas_unicas: List[str] = []
    arista_a_inter: Dict[str, str] = {}
    for n in inters:
        for eid in aristas_por_inter[n]:
            if eid not in arista_a_inter:
                aristas_unicas.append(eid)
                arista_a_inter[eid] = n
    arista_a_acceso_a = {eid: acc for acc, eid in ARISTAS_ENTRADA_A.items()}

    num_horas = max(1, (duracion + 3599) // 3600)
    espera_total_por_inter = {n: 0.0 for n in inters}
    veh_vistos_por_inter: Dict[str, set[str]] = {n: set() for n in inters}
    espera_hora_por_inter = [{n: 0.0 for n in inters} for _ in range(num_horas)]
    veh_hora_por_inter: List[Dict[str, set[str]]] = [{n: set() for n in inters} for _ in range(num_horas)]

    conteo_intervalo = {acc: 0 for acc in MPCController.ACCESOS}
    vistos_intervalo: Dict[str, set[str]] = {acc: set() for acc in MPCController.ACCESOS}
    ultima_pred_t0: Dict[str, float] | None = None
    planes_pendientes: Dict[str, tuple[float, float]] = {}
    fase_previa_tls: Dict[str, int] = {}
    reales_mape: List[float] = []
    preds_mape: List[float] = []
    bitacora: List[Dict] = []

    traci.start(cmd)
    try:
        tls_ids = set(traci.trafficlight.getIDList())
        cache_tls = _cachear_indices_verdes(traci, tls_ids)
        for tid in cache_tls:
            fase_previa_tls[tid] = int(traci.trafficlight.getPhase(tid))
        vars_sub = (tc.LAST_STEP_VEHICLE_ID_LIST, tc.LAST_STEP_VEHICLE_HALTING_NUMBER)
        for eid in aristas_unicas:
            traci.edge.subscribe(eid, vars_sub)

        for step in range(1, duracion + 1):
            traci.simulationStep()
            h_idx = min(num_horas - 1, (step - 1) // 3600)
            espera_h = espera_hora_por_inter[h_idx]
            veh_h = veh_hora_por_inter[h_idx]

            # Aplicar planes pendientes solo al iniciar un nuevo ciclo (transición a fase 0)
            if modo == "mtlcs" and planes_pendientes:
                for tid in list(planes_pendientes.keys()):
                    fase_actual = int(traci.trafficlight.getPhase(tid))
                    fase_ant = fase_previa_tls.get(tid, fase_actual)
                    if fase_actual == 0 and fase_ant != 0:
                        v_ew, v_ns = planes_pendientes.pop(tid)
                        _aplicar_plan_verde(traci, cache_tls, tid, v_ew, v_ns)
                    fase_previa_tls[tid] = fase_actual
            elif modo == "mtlcs":
                for tid in cache_tls:
                    fase_previa_tls[tid] = int(traci.trafficlight.getPhase(tid))

            # Lectura única de suscripciones para todas las aristas
            resultados_sub = traci.edge.getAllSubscriptionResults()
            for eid, res_e in resultados_sub.items():
                vids = res_e.get(tc.LAST_STEP_VEHICLE_ID_LIST, ())
                halting = float(res_e.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0))
                inter = arista_a_inter[eid]
                espera_total_por_inter[inter] += halting
                espera_h[inter] += halting
                if vids:
                    veh_vistos_por_inter[inter].update(vids)
                    veh_h[inter].update(vids)
                    acc = arista_a_acceso_a.get(eid)
                    if acc is not None:
                        vistos_acc = vistos_intervalo[acc]
                        for vid in vids:
                            if vid not in vistos_acc:
                                vistos_acc.add(vid)
                                conteo_intervalo[acc] += 1

            # Cada intervalo t_int, ejecutar MPC (si modo == 'mtlcs') y coordinar A..E
            if step % intervalo == 0:
                registro: Dict[str, object] = {
                    "tiempo_s": step,
                    "hora_sim": round(step / 3600.0, 2),
                    "modo": modo,
                    "gt_A_ew_s": float(sb["verde_base_ew_segundos"]),
                    "gt_A_ns_s": float(sb["verde_base_ns_segundos"]),
                }
                for acc in MPCController.ACCESOS:
                    registro[f"flujo_{acc}"] = conteo_intervalo[acc]

                if modo == "mtlcs" and mpc is not None:
                    # Evaluar error de la predicción T0 hecha en el intervalo anterior
                    if ultima_pred_t0 is not None:
                        for acc in MPCController.ACCESOS:
                            reales_mape.append(float(conteo_intervalo[acc]))
                            preds_mape.append(float(ultima_pred_t0[acc]))

                    sub_w = traci.edge.getSubscriptionResults(ARISTAS_ENTRADA_A["oeste_a_este"]) or {}
                    sub_e = traci.edge.getSubscriptionResults(ARISTAS_ENTRADA_A["este_a_oeste"]) or {}
                    sub_n = traci.edge.getSubscriptionResults(ARISTAS_ENTRADA_A["norte_a_sur"]) or {}
                    sub_s = traci.edge.getSubscriptionResults(ARISTAS_ENTRADA_A["sur_a_norte"]) or {}

                    colas_ew = {
                        "oeste": float(sub_w.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)),
                        "este": float(sub_e.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)),
                    }
                    colas_ns = {
                        "norte": float(sub_n.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)),
                        "sur": float(sub_s.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)),
                    }
                    res = mpc.paso_control(colas_ew, colas_ns, conteo_intervalo)
                    gt_ew = float(res["gt_final_ew"])  # type: ignore[arg-type]
                    gt_ns = float(res["gt_final_ns"])  # type: ignore[arg-type]
                    registro["gt_A_ew_s"] = gt_ew
                    registro["gt_A_ns_s"] = gt_ns
                    # Encolar para aplicarse limpiamente al finalizar el ciclo actual (fase 0)
                    planes_pendientes["A"] = (gt_ew, gt_ns)

                    # Coordinación en vecinos B, C, D y E usando GT_ref (Ec. 7)
                    gt_vecinos: Dict[str, tuple[float, float]] = res.get("gt_vecinos", {})  # type: ignore[assignment]
                    if coordinar_vecinos:
                        for nodo, (v_ew, v_ns) in gt_vecinos.items():
                            planes_pendientes[nodo] = (v_ew, v_ns)
                            registro[f"gt_{nodo}_ew_s"] = v_ew
                            registro[f"gt_{nodo}_ns_s"] = v_ns

                    preds_h = res.get("predicciones_horizonte", {})  # type: ignore[assignment]
                    ultima_pred_t0 = {acc: float(preds_h[acc][0]) for acc in MPCController.ACCESOS}

                bitacora.append(registro)
                conteo_intervalo = {acc: 0 for acc in MPCController.ACCESOS}
                vistos_intervalo = {acc: set() for acc in MPCController.ACCESOS}

            if progreso_cada_segundos > 0 and step % progreso_cada_segundos == 0:
                print(f"   [{modo.upper()}] t={step}/{duracion} s ({step * 100 // duracion}%)")
    finally:
        traci.close()

    iawr_por_inter = {
        n: calcular_iawr_interseccion(espera_total_por_inter[n], len(veh_vistos_por_inter[n]))
        for n in inters
    }
    iawr_promedio = sum(iawr_por_inter.values()) / max(len(iawr_por_inter), 1)

    iawr_horario: List[float] = []
    for h_idx in range(num_horas):
        vals = [
            calcular_iawr_interseccion(espera_hora_por_inter[h_idx][n], len(veh_hora_por_inter[h_idx][n]))
            for n in inters
        ]
        iawr_horario.append(sum(vals) / max(len(vals), 1))

    mape_pct = calcular_mape(reales_mape, preds_mape) if reales_mape else 0.0
    return {
        "modo": modo,
        "iawr_por_interseccion": iawr_por_inter,
        "iawr_promedio": iawr_promedio,
        "iawr_horario": iawr_horario,
        "mape_prediccion_pct": mape_pct,
        "bitacora": bitacora,
    }


def comparar_fijo_vs_mtlcs(cfg: Dict | None = None) -> Tuple[Dict, Dict]:
    """Ejecuta ambos controladores, guarda CSVs y genera gráfico comparativo IAWR."""
    cfg = cfg or cargar_config()
    out_dir = ROOT_DIR / "data" / "resultados"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/2] Ejecutando simulación base (semáforo de tiempos fijos)...")
    res_fijo = ejecutar_simulacion("fijo", cfg=cfg)
    guardar_resultados_csv(res_fijo["bitacora"], out_dir / "simulacion_fijo.csv")  # type: ignore[arg-type]

    print("[2/2] Ejecutando simulación MTLCS coordinado (A, B, C, D, E)...")
    res_mtlcs = ejecutar_simulacion("mtlcs", cfg=cfg, coordinar_vecinos=True)
    guardar_resultados_csv(res_mtlcs["bitacora"], out_dir / "simulacion_mtlcs.csv")  # type: ignore[arg-type]

    iawr_f = float(res_fijo["iawr_promedio"])  # type: ignore[arg-type]
    iawr_m = float(res_mtlcs["iawr_promedio"])  # type: ignore[arg-type]
    reduccion = calcular_reduccion_iawr(iawr_f, iawr_m)

    graficar_comparacion_iawr(
        res_fijo["iawr_por_interseccion"],  # type: ignore[arg-type]
        res_mtlcs["iawr_por_interseccion"],  # type: ignore[arg-type]
        out_dir / "comparacion_iawr.png",
    )

    print("\n=== RESULTADOS COMPARATIVOS ===")
    print(f"IAWR promedio (Fijo):  {iawr_f:.2f} s/veh")
    print(f"IAWR promedio (MTLCS): {iawr_m:.2f} s/veh")
    print(f"Reducción IAWR:        {reduccion:.2f}%")
    print(f"MAPE predicción BPNN:  {res_mtlcs['mape_prediccion_pct']:.2f}%")
    print(f"Resultados guardados en: {out_dir}")
    return res_fijo, res_mtlcs


if __name__ == "__main__":
    comparar_fijo_vs_mtlcs()
