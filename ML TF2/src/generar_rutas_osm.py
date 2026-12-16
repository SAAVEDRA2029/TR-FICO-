"""Genera rutas verificadas (sumolib shortest-path) y configuraciones SUMO
sobre el mapa real OSM de Av. Javier Prado Este (5 avenidas arteriales).

Intersecciones reales:
- E: Av. Las Palmeras / Circunvalación del Golf (U. de Lima / Camacho)
- C: Av. Los Frutales (Wong / UNIFÉ)
- A: Av. La Molina (calibrada con ATU P09 mayo 2026)
- B: Av. Los Ingenieros
- D: Av. Flora Tristán
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import sumolib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import cargar_config

OSM_DIR = ROOT_DIR / "sumo_network" / "osm_real"
NET_PATH = OSM_DIR / "javier_prado.net.xml"
POLY_NAME = "javier_prado.poly.xml"

# TLS reales identificados en javier_prado.net.xml (Oeste -> Este)
TLS_MAPA: Dict[str, List[str]] = {
    "E": ["cluster_11968397249_3247368889_392155859"],
    "C": ["cluster_1024462969_13202181401_13202181403_13202181408_#6more"],
    "A": ["cluster_471054854_471054855_471061958_471061960"],
    "B": ["cluster_471054849_471054850", "cluster_471062450_471062460"],
    "D": ["cluster_471054842_471054843", "cluster_471055694_471055695"],
}

ETIQUETAS_AVENIDAS = {
    "E": "Av. Las Palmeras / Golf",
    "C": "Av. Los Frutales",
    "A": "Av. La Molina",
    "B": "Av. Los Ingenieros",
    "D": "Av. Flora Tristán",
}

# Fracciones relativas de las otras 4 avenidas arteriales respecto al aforo de Av. La Molina
FACTORES_ARTERIALES = {
    "E": 0.55,
    "C": 0.65,
    "A": 1.00,
    "B": 0.50,
    "D": 0.45,
}


def _camino_valido(net, origen_edge, destino_edge) -> List[str] | None:
    if origen_edge is None or destino_edge is None:
        return None
    if origen_edge.getID() == destino_edge.getID():
        return None
    path, cost = net.getShortestPath(origen_edge, destino_edge)
    if not path or cost == float("inf"):
        return None
    return [e.getID() for e in path]


def _buscar_extremos_avenida(
    net,
    clave: str,
    tls_ids: List[str],
    nombre_substr: str,
    es_ew: bool = False,
) -> Tuple[List[str] | None, List[str] | None, List[str]]:
    """Encuentra el mejor par de rutas conectadas (ida y vuelta) cruzando el TLS dado."""
    # Obtener aristas entrantes y salientes de los TLS de la intersección
    tls_dict = {t.getID(): t for t in net.getTrafficLights()}
    entrantes = []
    salientes = []
    seen_in, seen_out = set(), set()
    for tid in tls_ids:
        for conn in tls_dict[tid].getConnections():
            ein = conn[0].getEdge()
            eout = conn[1].getEdge()
            if ein.getID() not in seen_in and not ein.getID().startswith(":"):
                seen_in.add(ein.getID())
                entrantes.append(ein)
            if eout.getID() not in seen_out and not eout.getID().startswith(":"):
                seen_out.add(eout.getID())
                salientes.append(eout)

    # Filtrar aristas candidatas por nombre si es posible
    def matches(e) -> bool:
        return nombre_substr.lower() in (e.getName() or "").lower()

    in_cands = [e for e in entrantes if matches(e)] or entrantes
    out_cands = [e for e in salientes if matches(e)] or salientes

    # Para clasificar dirección: comparar vector (dx, dy) de la arista
    def dir_vec(e) -> Tuple[float, float]:
        s = e.getShape()
        return (s[-1][0] - s[0][0], s[-1][1] - s[0][1])

    def buscar_par(positivos: bool):
        mejor_ruta = None
        mejor_score = -1
        for ein in in_cands:
            vx_i, vy_i = dir_vec(ein)
            if es_ew:
                if (positivos and vx_i <= 0) or (not positivos and vx_i >= 0):
                    continue
            else:
                if (positivos and vy_i <= 0) or (not positivos and vy_i >= 0):
                    continue
            for eout in out_cands:
                vx_o, vy_o = dir_vec(eout)
                if es_ew:
                    if (positivos and vx_o <= 0) or (not positivos and vx_o >= 0):
                        continue
                else:
                    if (positivos and vy_o <= 0) or (not positivos and vy_o >= 0):
                        continue
                ruta = _camino_valido(net, ein, eout)
                if ruta:
                    score = len(ruta)
                    # Preferir rutas cortas directas que crucen exactamente la intersección
                    if mejor_ruta is None or score < mejor_score:
                        mejor_ruta = ruta
                        mejor_score = score
        return mejor_ruta

    r_pos = buscar_par(True)
    r_neg = buscar_par(False)
    return r_pos, r_neg, sorted(seen_in)


def _buscar_corredor_javier_prado(net) -> Tuple[List[str], List[str]]:
    """Encuentra las rutas completas Oeste->Este y Este->Oeste por Av. Javier Prado Este."""
    jp_edges = [
        e for e in net.getEdges()
        if "javier prado" in (e.getName() or "").lower()
        and not e.getID().startswith(":")
        and e.allows("bus")
    ]
    # Ordenar por x promedio
    def avg_x(e) -> float:
        s = e.getShape()
        return 0.5 * (s[0][0] + s[-1][0])

    # Filtrar aristas que realmente van O->E (dx>0) y E->O (dx<0)
    oe_edges = sorted([e for e in jp_edges if (e.getShape()[-1][0] - e.getShape()[0][0]) > 0], key=avg_x)
    eo_edges = sorted([e for e in jp_edges if (e.getShape()[-1][0] - e.getShape()[0][0]) < 0], key=avg_x)

    def probar_corredor(lista_asc: List, ida_oe: bool) -> List[str]:
        starts = lista_asc[:8] if ida_oe else list(reversed(lista_asc[-8:]))
        ends = list(reversed(lista_asc[-8:])) if ida_oe else lista_asc[:8]
        mejor = None
        for s in starts:
            for t in ends:
                if abs(avg_x(t) - avg_x(s)) < 1800:
                    continue
                ruta = _camino_valido(net, s, t)
                if ruta and (mejor is None or len(ruta) > len(mejor) * 0.5):
                    # Elegir la primera ruta larga y bien conectada
                    if len(ruta) >= 8:
                        return ruta
                    mejor = ruta
        if mejor is None:
            raise RuntimeError(f"No se encontró corredor Javier Prado (ida_oe={ida_oe})")
        return mejor

    r_oe = probar_corredor(oe_edges, True)
    r_eo = probar_corredor(eo_edges, False)
    return r_oe, r_eo


def construir_mapa_y_rutas() -> dict:
    cfg = cargar_config()
    atu_path = ROOT_DIR / "data" / "atu" / "resumen_calibracion_atu.json"
    atu = json.loads(atu_path.read_text(encoding="utf-8"))

    print(f"Cargando red OSM: {NET_PATH} ...")
    net = sumolib.net.readNet(str(NET_PATH), withPrograms=True)

    r_jp_oe, r_jp_eo = _buscar_corredor_javier_prado(net)
    print(f"[OK] Corredor Javier Prado O->E: {len(r_jp_oe)} aristas ({r_jp_oe[0]} -> {r_jp_oe[-1]})")
    print(f"[OK] Corredor Javier Prado E->O: {len(r_jp_eo)} aristas ({r_jp_eo[0]} -> {r_jp_eo[-1]})")

    aristas_entrada_por_inter: Dict[str, List[str]] = {}
    aristas_entrada_ew_ns: Dict[str, Dict[str, List[str]]] = {}
    rutas_transversales: Dict[str, Tuple[List[str] | None, List[str] | None]] = {}

    substr_mapa = {
        "E": "golf",
        "C": "frutales",
        "A": "molina",
        "B": "ingenieros",
        "D": "flora",
    }

    for clave, tids in TLS_MAPA.items():
        r_sn, r_ns, aristas_in = _buscar_extremos_avenida(net, clave, tids, substr_mapa[clave], es_ew=False)
        rutas_transversales[clave] = (r_sn, r_ns)
        aristas_entrada_por_inter[clave] = aristas_in

        # Clasificar aristas entrantes como EW (Javier Prado) o NS (avenida transversal)
        ew_in, ns_in = [], []
        for eid in aristas_in:
            e = net.getEdge(eid)
            if "javier prado" in (e.getName() or "").lower():
                ew_in.append(eid)
            else:
                ns_in.append(eid)
        aristas_entrada_ew_ns[clave] = {"ew": ew_in, "ns": ns_in}
        print(
            f"[OK] {clave} ({ETIQUETAS_AVENIDAS[clave]}): "
            f"in={len(aristas_in)} (EW={len(ew_in)}, NS={len(ns_in)}) | "
            f"r_SN={'OK' if r_sn else 'NO'} | r_NS={'OK' if r_ns else 'NO'}"
        )

    mapa_meta = {
        "net_file": "sumo_network/osm_real/javier_prado.net.xml",
        "poly_file": "sumo_network/osm_real/javier_prado.poly.xml",
        "tls_por_interseccion": TLS_MAPA,
        "etiquetas_avenidas": ETIQUETAS_AVENIDAS,
        "aristas_entrada_por_interseccion": aristas_entrada_por_inter,
        "aristas_entrada_ew_ns": aristas_entrada_ew_ns,
        "ruta_jp_oe": r_jp_oe,
        "ruta_jp_eo": r_jp_eo,
    }
    meta_path = OSM_DIR / "mapa_corredor_real.json"
    meta_path.write_text(json.dumps(mapa_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Metadata guardada en: {meta_path}")

    # Generar rutas y .sumocfg para día completo (06:00–22:00) y demo (07:00–08:00)
    cr_horas = atu["corredor_rojo_2026"]["por_hora"]
    flota = cfg["demanda_vehicular"]["composicion_flota"]
    # Flota general sin bus (los buses del Corredor Rojo se emiten aparte por carril derecho)
    p_no_bus = 1.0 - float(flota["bus"]["proporcion"])
    ns_pico_a = float(atu["la_molina_p09_mayo2026"]["pico_ns_vph"])
    sn_pico_a = float(atu["la_molina_p09_mayo2026"]["pico_sn_vph"])
    jp_oe_pico = float(cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"]["oeste_a_este"])
    jp_eo_pico = float(cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"]["este_a_oeste"])

    def escribir_rou_y_cfg(horas: List[int], nombre_rou: str, nombre_cfg: str) -> None:
        dur = len(horas) * 3600
        lineas = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<routes>",
            '    <!-- Flota mixta general (autos, carga y motos) -->',
            '    <vTypeDistribution id="flota_general">',
        ]
        for k, props in flota.items():
            if k == "bus":
                continue
            prob = round(float(props["proporcion"]) / max(p_no_bus, 1e-6), 4)
            extra = {
                "auto": 'vClass="passenger" guiShape="passenger" color="235,235,235"',
                "carga": 'vClass="truck" guiShape="truck" color="245,165,30" lcKeepRight="20.0"',
                "moto": 'vClass="motorcycle" guiShape="motorcycle" color="40,140,255"',
            }.get(k, "")
            lineas.append(
                f'        <vType id="{k}" probability="{prob}" length="{props["length"]}" '
                f'maxSpeed="{props["maxSpeed"]}" accel="{props["accel"]}" decel="{props["decel"]}" {extra}/>'
            )
        lineas.append("    </vTypeDistribution>")
        # Buses oficiales Corredor Rojo (201, 204, 206, 209) priorizando carril derecho
        b_props = flota["bus"]
        lineas.append(
            f'    <vType id="bus_corredor_rojo" length="{b_props["length"]}" '
            f'maxSpeed="{b_props["maxSpeed"]}" accel="{b_props["accel"]}" decel="{b_props["decel"]}" '
            'vClass="bus" guiShape="bus" color="220,30,30" laneChangeModel="LC2013" '
            'lcKeepRight="100.0" lcStrategic="2.0"/>'
        )

        # Rutas principales de Av. Javier Prado Este
        lineas.append(f'    <route id="r_jp_oe" edges="{" ".join(r_jp_oe)}"/>')
        lineas.append(f'    <route id="r_jp_eo" edges="{" ".join(r_jp_eo)}"/>')

        # Rutas de las 5 avenidas arteriales transversales
        for clave, (r_sn, r_ns) in rutas_transversales.items():
            if r_sn:
                lineas.append(f'    <route id="r_{clave}_sn" edges="{" ".join(r_sn)}"/>')
            if r_ns:
                lineas.append(f'    <route id="r_{clave}_ns" edges="{" ".join(r_ns)}"/>')

        # Flujos horarios calibrados ATU 2026
        for idx_h, h in enumerate(horas):
            t0, t1 = idx_h * 3600, (idx_h + 1) * 3600
            data_h = cr_horas[str(h)]
            mult = float(data_h["multiplicador"])
            tag = f"h{h:02d}"

            # Corredor Rojo oficial (buses/h reales desde intervalos de paso 201/204/206/209)
            buses_oe = float(data_h["buses_oe"])
            buses_eo = float(data_h["buses_eo"])
            if buses_oe > 0:
                lineas.append(
                    f'    <flow id="f_cr_oe_{tag}" type="bus_corredor_rojo" route="r_jp_oe" '
                    f'begin="{t0}" end="{t1}" vehsPerHour="{buses_oe:.2f}" '
                    'departLane="0" departSpeed="max"/>'
                )
            if buses_eo > 0:
                lineas.append(
                    f'    <flow id="f_cr_eo_{tag}" type="bus_corredor_rojo" route="r_jp_eo" '
                    f'begin="{t0}" end="{t1}" vehsPerHour="{buses_eo:.2f}" '
                    'departLane="0" departSpeed="max"/>'
                )

            # Flujo general E-W en Av. Javier Prado Este
            lineas.append(
                f'    <flow id="f_jp_oe_{tag}" type="flota_general" route="r_jp_oe" '
                f'begin="{t0}" end="{t1}" vehsPerHour="{jp_oe_pico * mult:.2f}" '
                'departLane="best" departSpeed="max"/>'
            )
            lineas.append(
                f'    <flow id="f_jp_eo_{tag}" type="flota_general" route="r_jp_eo" '
                f'begin="{t0}" end="{t1}" vehsPerHour="{jp_eo_pico * mult:.2f}" '
                'departLane="best" departSpeed="max"/>'
            )

            # Flujos transversales en las 5 avenidas arteriales (escalados con perfil ATU)
            for clave, (r_sn, r_ns) in rutas_transversales.items():
                factor = FACTORES_ARTERIALES[clave]
                if r_sn:
                    vph_sn = sn_pico_a * factor * mult * 0.45
                    lineas.append(
                        f'    <flow id="f_{clave}_sn_{tag}" type="flota_general" route="r_{clave}_sn" '
                        f'begin="{t0}" end="{t1}" vehsPerHour="{vph_sn:.2f}" departLane="best"/>'
                    )
                if r_ns:
                    vph_ns = ns_pico_a * factor * mult * 0.45
                    lineas.append(
                        f'    <flow id="f_{clave}_ns_{tag}" type="flota_general" route="r_{clave}_ns" '
                        f'begin="{t0}" end="{t1}" vehsPerHour="{vph_ns:.2f}" departLane="best"/>'
                    )

        lineas.append("</routes>")
        (OSM_DIR / nombre_rou).write_text("\n".join(lineas) + "\n", encoding="utf-8")

        cfg_xml = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<configuration>",
            "    <input>",
            '        <net-file value="javier_prado.net.xml"/>',
            f'        <route-files value="{nombre_rou}"/>',
            f'        <additional-files value="{POLY_NAME}"/>',
            "    </input>",
            "    <time>",
            '        <begin value="0"/>',
            f'        <end value="{dur}"/>',
            '        <step-length value="1.0"/>',
            "    </time>",
            "    <processing>",
            '        <time-to-teleport value="300"/>',
            "    </processing>",
            "</configuration>",
        ]
        (OSM_DIR / nombre_cfg).write_text("\n".join(cfg_xml) + "\n", encoding="utf-8")
        print(f"[OK] Generados {nombre_rou} y {nombre_cfg} ({dur:,} s)")

    escribir_rou_y_cfg(list(range(6, 22)), "javier_prado_dos_picos.rou.xml", "javier_prado_dos_picos.sumocfg")
    escribir_rou_y_cfg([7], "javier_prado_demo_07_08.rou.xml", "javier_prado_demo_07_08.sumocfg")
    return mapa_meta


if __name__ == "__main__":
    construir_mapa_y_rutas()
