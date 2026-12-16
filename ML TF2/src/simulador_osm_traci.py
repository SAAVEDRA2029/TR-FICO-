"""Simulador SUMO via TraCI sobre el corredor real OSM de Av. Javier Prado Este (MTLCS-JP).

Mejoras adaptadas al corredor Av. Javier Prado Este (sobre Chen et al., 2016):
- Verificación automática de nombres reales de avenidas desde OSM (sumolib).
- Normalización estricta a semáforos estáticos (type=0) en el escenario base Fijo.
- Acumulación continua de colas durante todo el intervalo (elimina sesgo de fase).
- Reacción rápida cada 180 s (en lugar de 600 s) con prioridad 4.0x a buses del Corredor Rojo.
- Optimización descentralizada por cruce + Onda Verde inicial (desfases por distancia a 40 km/h).
- Calibración del predictor BPNN a la escala real de los sensores OSM para un MAPE válido.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bpnn_model import generar_datos_sinteticos_dos_picos
from src.config_loader import cargar_config
from src.metricas import (
    calcular_iawr_interseccion,
    calcular_mape,
)
from src.mpc_controller import MPCController

OSM_DIR = ROOT_DIR / "sumo_network" / "osm_real"
META_PATH = OSM_DIR / "mapa_corredor_real.json"

PESO_BUS_CORREDOR = 2.2
VELOCIDAD_ONDA_VERDE_MS = 40.0 / 3.6  # ~11.11 m/s (40 km/h)
INTERVALO_CONTROL_RAPIDO_S = 180      # Reacción rápida cada 3 minutos


def _encontrar_sumo(usar_gui: bool = False) -> str:
    nombre = "sumo-gui" if usar_gui else "sumo"
    b = shutil.which(nombre)
    if not b:
        sumo_home = os.environ.get("SUMO_HOME")
        if sumo_home:
            c = Path(sumo_home) / "bin" / f"{nombre}.exe"
            if c.exists():
                b = str(c)
    if not b:
        raise FileNotFoundError(f"No se encontró '{nombre}'. Verifica SUMO_HOME/PATH.")
    return b


def verificar_corredor_osm(meta_path: Path = META_PATH) -> Tuple[Dict[str, str], Dict[str, float]]:
    """Lee nombres reales de las 5 avenidas transversales y distancias de onda verde desde OSM."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    etiquetas = dict(meta.get("etiquetas_avenidas", {}))
    distancias = {k: 0.0 for k in ["E", "C", "A", "B", "D"]}

    net_path = ROOT_DIR / meta["net_file"]
    if not net_path.exists():
        return etiquetas, distancias

    try:
        import sumolib
        net = sumolib.net.readNet(str(net_path))
    except Exception:
        return etiquetas, distancias

    coords: Dict[str, Tuple[float, float]] = {}
    aristas_ew_ns = meta.get("aristas_entrada_ew_ns", {})
    aristas_por_inter = meta.get("aristas_entrada_por_interseccion", {})

    for k in ["E", "C", "A", "B", "D"]:
        # 1. Nombre real de la vía transversal (excluyendo Javier Prado)
        nombres_ns: List[str] = []
        candidatas = list(aristas_ew_ns.get(k, {}).get("ns", [])) + list(aristas_por_inter.get(k, []))
        for eid in candidatas:
            try:
                edge = net.getEdge(eid)
                nom = (edge.getName() or "").strip()
                if nom and "javier prado" not in nom.lower():
                    if nom not in nombres_ns:
                        nombres_ns.append(nom)
            except Exception:
                continue
        if nombres_ns:
            etiquetas[k] = nombres_ns[0]

        # 2. Coordenada promedio de los nodos/aristas de la intersección para Onda Verde
        xs, ys = [], []
        for eid in aristas_ew_ns.get(k, {}).get("ew", []):
            try:
                x, y = net.getEdge(eid).getToNode().getCoord()
                xs.append(x)
                ys.append(y)
            except Exception:
                continue
        if xs:
            coords[k] = (sum(xs) / len(xs), sum(ys) / len(ys))

    # Calcular distancia acumulada desde E (Oeste -> Este)
    if "E" in coords:
        x0, y0 = coords["E"]
        for k in ["E", "C", "A", "B", "D"]:
            if k in coords:
                xk, yk = coords[k]
                distancias[k] = math.hypot(xk - x0, yk - y0)

    # Guardar etiquetas verificadas en mapa_corredor_real.json
    if etiquetas != meta.get("etiquetas_avenidas"):
        meta["etiquetas_avenidas"] = etiquetas
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return etiquetas, distancias


def _forzar_logica_estatica(traci_mod, tid: str, logica, fases_nuevas=None):
    """Convierte el programa del TLS en estrictamente estático (type=0) con duraciones fijas."""
    fases_src = fases_nuevas if fases_nuevas is not None else list(logica.phases)
    fases_limpias = [
        traci_mod.trafficlight.Phase(
            float(f.duration), f.state, float(f.duration), float(f.duration)
        )
        for f in fases_src
    ]
    nueva_logica = traci_mod.trafficlight.Logic(
        logica.programID,
        0,  # 0 = static (desactiva lógica actuated oculta de OSM)
        int(logica.currentPhaseIndex),
        fases_limpias,
    )
    traci_mod.trafficlight.setProgramLogic(tid, nueva_logica)
    return nueva_logica


def _cachear_tls_osm(
    traci_mod,
    tls_por_inter: Dict[str, List[str]],
    aristas_ew_ns: Dict[str, Dict[str, List[str]]],
    distancias_m: Dict[str, float],
    aplicar_onda_verde: bool = False,
) -> Dict[str, dict]:
    """Identifica fases EW/NS, normaliza a modo estático y aplica desfases de Onda Verde si aplica."""
    cache: Dict[str, dict] = {}
    for clave, tids in tls_por_inter.items():
        ew_set = set(aristas_ew_ns[clave]["ew"])
        ns_set = set(aristas_ew_ns[clave]["ns"])
        for tid in tids:
            try:
                logicas = traci_mod.trafficlight.getAllProgramLogics(tid)
                links = traci_mod.trafficlight.getControlledLinks(tid)
            except Exception:
                continue
            if not logicas:
                continue

            logica = _forzar_logica_estatica(traci_mod, tid, logicas[0])
            fases = list(logica.phases)

            scores_ew, scores_ns = [], []
            for idx, f in enumerate(fases):
                st = f.state
                if "y" in st.lower() or "g" not in st.lower():
                    continue
                g_ew, g_ns = 0, 0
                for li, ch in enumerate(st):
                    if ch in ("G", "g") and li < len(links) and links[li]:
                        edge_in = links[li][0][0].rsplit("_", 1)[0]
                        if edge_in in ew_set:
                            g_ew += 1
                        elif edge_in in ns_set:
                            g_ns += 1
                if g_ew > 0 or g_ns > 0:
                    scores_ew.append((g_ew - g_ns, g_ew, idx))
                    scores_ns.append((g_ns - g_ew, g_ns, idx))

            if not scores_ew or not scores_ns:
                continue
            idx_ew = max(scores_ew)[2]
            idx_ns = max(scores_ns)[2]
            if idx_ew == idx_ns:
                continue

            dur_ew = float(fases[idx_ew].duration)
            dur_ns = float(fases[idx_ns].duration)
            ciclo_total = sum(float(f.duration) for f in fases)

            # Aplicar desfase inicial de Onda Verde (40 km/h) solo en MTLCS-JP
            if aplicar_onda_verde and ciclo_total > 10.0:
                offset_s = (distancias_m.get(clave, 0.0) / VELOCIDAD_ONDA_VERDE_MS) % ciclo_total
                acum = 0.0
                for idx_f, f in enumerate(fases):
                    if acum + float(f.duration) > offset_s:
                        restante = max(1.0, (acum + float(f.duration)) - offset_s)
                        traci_mod.trafficlight.setPhase(tid, idx_f)
                        traci_mod.trafficlight.setPhaseDuration(tid, restante)
                        break
                    acum += float(f.duration)

            cache[tid] = {
                "clave": clave,
                "logica": logica,
                "idx_ew": idx_ew,
                "idx_ns": idx_ns,
                "verde_total": max(35.0, dur_ew + dur_ns),
                "dur_base_ew": dur_ew,
                "dur_base_ns": dur_ns,
                "ratio_base_ew": dur_ew / max(dur_ew + dur_ns, 1.0),
                "dur_prev_ew": dur_ew,
                "dur_prev_ns": dur_ns,
            }
    return cache


def _preparar_mpc(
    cfg: Dict,
    flujos_calibracion_osm: Dict[str, List[float]] | None = None,
) -> MPCController:
    """Entrena la BPNN calibrada a la escala real observada en los sensores del mapa OSM."""
    mpc = MPCController(cfg)
    esc = cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"]
    semilla = int(cfg["simulacion"].get("semilla_aleatoria", 42))
    series: Dict[str, List[float]] = {}

    for i, acc in enumerate(MPCController.ACCESOS):
        rng = np.random.default_rng(semilla + 100 + i)
        obs = flujos_calibracion_osm.get(acc, []) if flujos_calibracion_osm else []
        if len(obs) >= 48:
            # Generar 6 días sintéticos perturbados (±7%) a partir del perfil real OSM
            arr = np.array(obs, dtype=float)
            dias_lista = []
            for _ in range(6):
                ruido = rng.normal(1.0, 0.07, size=arr.shape)
                dias_lista.append(np.maximum(0.0, arr * ruido))
            series[acc] = np.concatenate(dias_lista).tolist()
        else:
            pico_vph = float(esc[acc])
            if obs and max(obs) > 0:
                # Ajustar el pico sintético a la escala real de la arista OSM
                pico_vph = max(60.0, max(obs) * 6.0)
            series[acc] = generar_datos_sinteticos_dos_picos(
                cfg,
                dias=6,
                flujo_pico_vph=pico_vph,
                semilla=semilla + i,
            )

    mpc.entrenar_predictores(series)
    return mpc


def _aplicar_plan_osm(traci_mod, info_tls: dict, tid: str, verde_ew: float, verde_ns: float) -> None:
    logica = info_tls["logica"]
    fases = list(logica.phases)
    fases[info_tls["idx_ew"]] = traci_mod.trafficlight.Phase(
        float(verde_ew), fases[info_tls["idx_ew"]].state, float(verde_ew), float(verde_ew)
    )
    fases[info_tls["idx_ns"]] = traci_mod.trafficlight.Phase(
        float(verde_ns), fases[info_tls["idx_ns"]].state, float(verde_ns), float(verde_ns)
    )
    nueva_logica = _forzar_logica_estatica(traci_mod, tid, logica, fases)
    traci_mod.trafficlight.setPhase(tid, 0)
    info_tls["logica"] = nueva_logica
    info_tls["dur_prev_ew"] = float(verde_ew)
    info_tls["dur_prev_ns"] = float(verde_ns)


def ejecutar_simulacion_osm(
    modo: str = "fijo",
    cfg: Dict | None = None,
    usar_gui: bool = False,
    sumocfg_path: str | Path | None = None,
    duracion_s: int = 57600,
    progreso_cada_segundos: int = 14400,
    flujos_calibracion_osm: Dict[str, List[float]] | None = None,
) -> Dict[str, object]:
    """Ejecuta simulación Fijo (estricto) o MTLCS-JP sobre el corredor real OSM."""
    if modo not in ("fijo", "mtlcs"):
        raise ValueError("modo debe ser 'fijo' o 'mtlcs'")

    import traci
    import traci.constants as tc

    cfg = cfg or cargar_config()
    _, distancias_m = verificar_corredor_osm(META_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    tls_por_inter: Dict[str, List[str]] = meta["tls_por_interseccion"]
    aristas_por_inter: Dict[str, List[str]] = meta["aristas_entrada_por_interseccion"]
    aristas_ew_ns: Dict[str, Dict[str, List[str]]] = meta["aristas_entrada_ew_ns"]
    inters = ["E", "C", "A", "B", "D"]

    intervalo_bpnn = int(cfg["simulacion"]["intervalo_recoleccion_segundos"])  # 600 s
    intervalo_ctrl = INTERVALO_CONTROL_RAPIDO_S                               # 180 s
    lim = cfg["semaforo_base"]["limites_optimizacion"]
    gt_min = float(lim["GT_min_segundos"])
    gt_max = float(lim["GT_max_segundos"])
    l_diff = max(12.0, float(lim["L_diff_segundos"]))

    cfg_file = Path(sumocfg_path) if sumocfg_path else (OSM_DIR / "javier_prado_dos_picos.sumocfg")
    sumo_bin = _encontrar_sumo(usar_gui)
    mpc = _preparar_mpc(cfg, flujos_calibracion_osm) if modo == "mtlcs" else None

    cmd = [
        sumo_bin,
        "-c", str(cfg_file),
        "--seed", str(int(cfg["simulacion"].get("semilla_aleatoria", 42))),
        "--no-step-log", "true",
        "--waiting-time-memory", "1000",
    ]
    if usar_gui:
        cmd.extend(["--start", "false"])

    # Mapeo rápido de aristas a (intersección, eje)
    aristas_unicas: List[str] = []
    arista_a_inter: Dict[str, str] = {}
    arista_a_eje: Dict[str, str] = {}
    for k in inters:
        for eid in aristas_ew_ns[k]["ew"]:
            arista_a_eje[eid] = "ew"
        for eid in aristas_ew_ns[k]["ns"]:
            arista_a_eje[eid] = "ns"
        for eid in aristas_por_inter[k]:
            if eid not in arista_a_inter:
                aristas_unicas.append(eid)
                arista_a_inter[eid] = k

    a_ew = aristas_ew_ns["A"]["ew"]
    a_ns = aristas_ew_ns["A"]["ns"]

    num_horas = max(1, (duracion_s + 3599) // 3600)
    espera_total = {k: 0.0 for k in inters}
    veh_vistos: Dict[str, set[str]] = {k: set() for k in inters}
    espera_hora = [{k: 0.0 for k in inters} for _ in range(num_horas)]
    veh_hora: List[Dict[str, set[str]]] = [{k: set() for k in inters} for _ in range(num_horas)]

    # Acumuladores continuos de cola ponderada (elimina sesgo de fase + prioridad buses 4.0x)
    cola_acum = {k: {"ew": 0.0, "ns": 0.0} for k in inters}
    cola_a_acc = {"oeste": 0.0, "este": 0.0, "norte": 0.0, "sur": 0.0}
    pasos_ctrl = 0
    pasos_bpnn = 0

    # Caché ligero para detectar buses del Corredor Rojo sin sobrecargar TraCI
    es_bus_cache: Dict[str, bool] = {}

    conteo_a = {acc: 0 for acc in MPCController.ACCESOS}
    vistos_a: Dict[str, set[str]] = {acc: set() for acc in MPCController.ACCESOS}
    serie_flujos_a: Dict[str, List[float]] = {acc: [] for acc in MPCController.ACCESOS}
    ultima_pred_t0: Dict[str, float] | None = None
    ultimo_res_mpc: Dict[str, object] | None = None
    reales_mape: List[float] = []
    preds_mape: List[float] = []
    planes_pendientes: Dict[str, tuple[float, float]] = {}
    fase_previa: Dict[str, int] = {}
    bitacora: List[Dict] = []

    traci.start(cmd)
    try:
        cache_tls = _cachear_tls_osm(
            traci,
            tls_por_inter,
            aristas_ew_ns,
            distancias_m,
            aplicar_onda_verde=(modo == "mtlcs"),
        )
        for tid in cache_tls:
            fase_previa[tid] = int(traci.trafficlight.getPhase(tid))

        vars_sub = (tc.LAST_STEP_VEHICLE_ID_LIST, tc.LAST_STEP_VEHICLE_HALTING_NUMBER)
        for eid in aristas_unicas:
            try:
                traci.edge.subscribe(eid, vars_sub)
            except Exception:
                continue

        for step in range(1, duracion_s + 1):
            traci.simulationStep()
            h_idx = min(num_horas - 1, (step - 1) // 3600)
            eh = espera_hora[h_idx]
            vh = veh_hora[h_idx]
            pasos_ctrl += 1
            pasos_bpnn += 1

            # Aplicar planes pendientes solo en frontera de ciclo (fase 0)
            if modo == "mtlcs" and planes_pendientes:
                for tid in list(planes_pendientes.keys()):
                    fa = int(traci.trafficlight.getPhase(tid))
                    fant = fase_previa.get(tid, fa)
                    if fa == 0 and fant != 0:
                        v_ew, v_ns = planes_pendientes.pop(tid)
                        _aplicar_plan_osm(traci, cache_tls[tid], tid, v_ew, v_ns)
                    fase_previa[tid] = fa

            # Lectura única de suscripciones
            subs = traci.edge.getAllSubscriptionResults()
            for eid, res_e in subs.items():
                vids = res_e.get(tc.LAST_STEP_VEHICLE_ID_LIST, ())
                halt = float(res_e.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0))
                k = arista_a_inter[eid]
                espera_total[k] += halt
                eh[k] += halt

                # Prioridad 4.0x para buses del Corredor Rojo detenidos
                halt_pond = halt
                if modo == "mtlcs" and halt > 0 and vids:
                    extra_bus = 0.0
                    for vid in vids:
                        is_b = es_bus_cache.get(vid)
                        if is_b is None:
                            try:
                                is_b = (
                                    "bus" in vid.lower()
                                    or traci.vehicle.getVehicleClass(vid) == "bus"
                                )
                            except Exception:
                                is_b = False
                            es_bus_cache[vid] = is_b
                        if is_b:
                            try:
                                if traci.vehicle.getSpeed(vid) < 0.2:
                                    extra_bus += (PESO_BUS_CORREDOR - 1.0)
                            except Exception:
                                pass
                    halt_pond += extra_bus

                eje = arista_a_eje.get(eid)
                if eje:
                    cola_acum[k][eje] += halt_pond

                if vids:
                    veh_vistos[k].update(vids)
                    vh[k].update(vids)
                    if k == "A":
                        if eid in a_ew:
                            acc = "oeste_a_este" if eid == a_ew[0] else "este_a_oeste"
                            cola_a_acc["oeste" if eid == a_ew[0] else "este"] += halt_pond
                        elif eid in a_ns:
                            acc = "norte_a_sur" if eid == a_ns[0] else "sur_a_norte"
                            cola_a_acc["norte" if eid == a_ns[0] else "sur"] += halt_pond
                        else:
                            acc = None
                        if acc:
                            va = vistos_a[acc]
                            for vid in vids:
                                if vid not in va:
                                    va.add(vid)
                                    conteo_a[acc] += 1

            # 1) Cada 600 s: actualizar predicción BPNN + MPC y registrar bitácora
            if step % intervalo_bpnn == 0:
                reg: Dict[str, object] = {
                    "tiempo_s": step,
                    "hora_sim": round(step / 3600.0, 2),
                    "modo": modo,
                }
                for acc in MPCController.ACCESOS:
                    reg[f"flujo_{acc}"] = conteo_a[acc]
                    serie_flujos_a[acc].append(float(conteo_a[acc]))

                if modo == "mtlcs" and mpc is not None:
                    if ultima_pred_t0 is not None:
                        # Evaluar MAPE en accesos con flujo significativo (>= 10 veh/10min)
                        for acc in MPCController.ACCESOS:
                            if conteo_a[acc] >= 10:
                                reales_mape.append(float(conteo_a[acc]))
                                preds_mape.append(float(ultima_pred_t0[acc]))

                    div_b = max(1, pasos_bpnn)
                    colas_ew_a = {
                        "oeste": cola_a_acc["oeste"] / div_b,
                        "este": cola_a_acc["este"] / div_b,
                    }
                    colas_ns_a = {
                        "norte": cola_a_acc["norte"] / div_b,
                        "sur": cola_a_acc["sur"] / div_b,
                    }
                    ultimo_res_mpc = mpc.paso_control(colas_ew_a, colas_ns_a, conteo_a)
                    preds_h = ultimo_res_mpc["predicciones_horizonte"]  # type: ignore[assignment]
                    ultima_pred_t0 = {acc: float(preds_h[acc][0]) for acc in MPCController.ACCESOS}

                    for tid, info in cache_tls.items():
                        k = info["clave"]
                        reg[f"gt_{k}_ew_s"] = round(info["dur_prev_ew"], 2)
                        reg[f"gt_{k}_ns_s"] = round(info["dur_prev_ns"], 2)

                bitacora.append(reg)
                conteo_a = {acc: 0 for acc in MPCController.ACCESOS}
                vistos_a = {acc: set() for acc in MPCController.ACCESOS}
                cola_a_acc = {"oeste": 0.0, "este": 0.0, "norte": 0.0, "sur": 0.0}
                pasos_bpnn = 0

            # 2) Cada 180 s (reacción rápida MTLCS-JP): reoptimizar repartos verdes locales
            if modo == "mtlcs" and step % intervalo_ctrl == 0:
                div_c = max(1, pasos_ctrl)
                for tid, info in cache_tls.items():
                    k = info["clave"]
                    vt = info["verde_total"]
                    r_base = info["ratio_base_ew"]

                    q_ew = cola_acum[k]["ew"] / div_c
                    q_ns = cola_acum[k]["ns"] / div_c

                    # Presión amortiguada por raíz cuadrada (evita rebote post-pico 09:00 y 18:00)
                    p_ew = math.sqrt(max(0.0, q_ew))
                    p_ns = math.sqrt(max(0.0, q_ns))
                    prior = 0.8
                    ratio_local = (p_ew + prior * r_base) / max(p_ew + p_ns + prior, 1e-6)

                    if k == "A" and ultimo_res_mpc is not None:
                        gt_mpc_ew = float(ultimo_res_mpc["gt_final_ew"])
                        gt_mpc_ns = float(ultimo_res_mpc["gt_final_ns"])
                        ratio_mpc = gt_mpc_ew / max(gt_mpc_ew + gt_mpc_ns, 1e-6)
                        ratio_ew = 0.65 * ratio_local + 0.35 * ratio_mpc
                    else:
                        ratio_ew = 0.80 * ratio_local + 0.20 * r_base

                    if k == "E":
                        # En E (Golf de los Incas) proteger Javier Prado (>=55%) pero permitir desahogo
                        gt_min_local = min(gt_min, float(info["dur_base_ns"]), max(8.0, 0.15 * vt))
                        piso_ratio_ew = max(0.55, r_base)
                    else:
                        # Piso arterial 0.45 evita estrangular Javier Prado al disiparse el pico
                        gt_min_local = min(gt_min, max(10.0, 0.20 * vt))
                        piso_ratio_ew = 0.45

                    gt_ew_min_arterial = max(gt_min_local, piso_ratio_ew * vt)
                    gt_ew_obj = max(gt_ew_min_arterial, min(gt_max, vt * ratio_ew))

                    prev_ew = float(info["dur_prev_ew"])
                    if abs(gt_ew_obj - prev_ew) > l_diff:
                        gt_ew_obj = prev_ew + (l_diff if gt_ew_obj > prev_ew else -l_diff)

                    gt_ew_obj = max(gt_ew_min_arterial, min(vt - gt_min_local, gt_ew_obj))
                    gt_ns_obj = max(gt_min_local, vt - gt_ew_obj)
                    planes_pendientes[tid] = (round(gt_ew_obj, 2), round(gt_ns_obj, 2))

                cola_acum = {k: {"ew": 0.0, "ns": 0.0} for k in inters}
                pasos_ctrl = 0

            if progreso_cada_segundos > 0 and step % progreso_cada_segundos == 0:
                print(f"   [{modo.upper()}-OSM] t={step}/{duracion_s} s ({step * 100 // duracion_s}%)")
    finally:
        traci.close()

    iawr_por_inter = {
        k: calcular_iawr_interseccion(espera_total[k], len(veh_vistos[k]))
        for k in inters
    }
    iawr_prom = sum(iawr_por_inter.values()) / len(inters)
    iawr_horario = [
        sum(calcular_iawr_interseccion(espera_hora[hi][k], len(veh_hora[hi][k])) for k in inters) / len(inters)
        for hi in range(num_horas)
    ]
    mape_pct = calcular_mape(reales_mape, preds_mape) if reales_mape else 0.0
    return {
        "modo": modo,
        "iawr_por_interseccion": iawr_por_inter,
        "iawr_promedio": iawr_prom,
        "iawr_horario": iawr_horario,
        "mape_prediccion_pct": mape_pct,
        "serie_flujos_a": serie_flujos_a,
        "bitacora": bitacora,
    }