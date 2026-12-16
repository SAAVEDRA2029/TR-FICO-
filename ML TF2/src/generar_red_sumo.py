"""Genera la red de prueba SUMO (corredor E-C-A-B-D según Fig. 2 del artículo).

Lee todos los parámetros geométricos, de demanda y de semáforo base desde
`config_trafico.json`. Si `netconvert` (SUMO) está instalado, compila
automáticamente `sumo_network/red_prueba.net.xml`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import cargar_config


def encontrar_binario(nombre: str) -> str | None:
    """Busca un ejecutable de SUMO en PATH o en SUMO_HOME/bin."""
    en_path = shutil.which(nombre)
    if en_path:
        return en_path
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        for ext in (".exe", ""):
            candidato = Path(sumo_home) / "bin" / f"{nombre}{ext}"
            if candidato.exists():
                return str(candidato)
    return None


def generar_nodos_xml(cfg: Dict, out_dir: Path) -> Path:
    red = cfg["simulacion"]["red_corredor"]
    intersecciones: List[str] = red["intersecciones"]  # ["E", "C", "A", "B", "D"]
    cuadra = float(red["longitud_cuadra_metros"])
    acceso = float(red["longitud_acceso_externo_metros"])

    lineas = ['<?xml version="1.0" encoding="UTF-8"?>', "<nodes>"]
    # Coordenadas x centradas en A (índice 2)
    idx_a = intersecciones.index(red["interseccion_objetivo"])
    for i, nombre in enumerate(intersecciones):
        x = (i - idx_a) * cuadra
        lineas.append(f'    <node id="{nombre}" x="{x:.1f}" y="0.0" type="traffic_light"/>')
        # Extremos norte y sur de cada intersección
        lineas.append(f'    <node id="{nombre}_N" x="{x:.1f}" y="{acceso:.1f}" type="priority"/>')
        lineas.append(f'    <node id="{nombre}_S" x="{x:.1f}" y="{-acceso:.1f}" type="priority"/>')

    # Extremos oeste y este del corredor principal (Av. Javier Prado)
    x_min = -idx_a * cuadra - acceso
    x_max = (len(intersecciones) - 1 - idx_a) * cuadra + acceso
    lineas.append(f'    <node id="W_ext" x="{x_min:.1f}" y="0.0" type="priority"/>')
    lineas.append(f'    <node id="E_ext" x="{x_max:.1f}" y="0.0" type="priority"/>')
    lineas.append("</nodes>")

    path = out_dir / "red_prueba.nod.xml"
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return path


def generar_aristas_xml(cfg: Dict, out_dir: Path) -> Path:
    red = cfg["simulacion"]["red_corredor"]
    inters: List[str] = red["intersecciones"]
    c_ew = int(red["carriles_av_principal_ew"])
    c_ns = int(red["carriles_av_secundaria_ns"])
    v_ew = float(red["velocidad_max_ew_ms"])
    v_ns = float(red["velocidad_max_ns_ms"])

    def edge(eid: str, src: str, dst: str, lanes: int, speed: float) -> str:
        return (
            f'    <edge id="{eid}" from="{src}" to="{dst}" '
            f'numLanes="{lanes}" speed="{speed:.2f}"/>'
        )

    lineas = ['<?xml version="1.0" encoding="UTF-8"?>', "<edges>"]
    # Eje principal Este-Oeste (Av. Javier Prado)
    secuencia_ew = ["W_ext"] + inters + ["E_ext"]
    for a, b in zip(secuencia_ew[:-1], secuencia_ew[1:]):
        lineas.append(edge(f"{a}_to_{b}", a, b, c_ew, v_ew))
        lineas.append(edge(f"{b}_to_{a}", b, a, c_ew, v_ew))

    # Ejes transversales Norte-Sur (Av. La Molina en A, y calles vecinas en E, C, B, D)
    for n in inters:
        lineas.append(edge(f"{n}_N_to_{n}", f"{n}_N", n, c_ns, v_ns))
        lineas.append(edge(f"{n}_to_{n}_N", n, f"{n}_N", c_ns, v_ns))
        lineas.append(edge(f"{n}_S_to_{n}", f"{n}_S", n, c_ns, v_ns))
        lineas.append(edge(f"{n}_to_{n}_S", n, f"{n}_S", c_ns, v_ns))

    lineas.append("</edges>")
    path = out_dir / "red_prueba.edg.xml"
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return path


def generar_rutas_xml(
    cfg: Dict,
    out_dir: Path,
    escenario_override: str | None = None,
    nombre_archivo: str = "red_prueba.rou.xml",
) -> tuple[Path, int]:
    demanda = cfg["demanda_vehicular"]
    escenario_nombre = escenario_override or demanda["escenario_activo"]
    escenario = demanda["escenarios"][escenario_nombre]
    giros = demanda["distribucion_giros"]
    flota = demanda["composicion_flota"]
    inters: List[str] = cfg["simulacion"]["red_corredor"]["intersecciones"]
    target = cfg["simulacion"]["red_corredor"]["interseccion_objetivo"]

    # Construir bloques horarios (begin, end, flujos_acceso, flujos_vecinos)
    if "multiplicador_por_hora" in escenario:
        base_esc = demanda["escenarios"]["hora_punta"]
        flujos_base = base_esc["flujo_por_acceso_vph"]
        vec_base = base_esc["flujo_transversal_vecinos_vph"]
        mults = escenario["multiplicador_por_hora"]
        horas = sorted(int(h) for h in mults.keys())
        bloques = []
        for idx_h, h in enumerate(horas):
            factor = float(mults[str(h)])
            bloques.append(
                (
                    idx_h * 3600,
                    (idx_h + 1) * 3600,
                    {k: v * factor for k, v in flujos_base.items()},
                    {k: v * factor for k, v in vec_base.items()},
                    f"h{h:02d}",
                )
            )
        duracion_total = len(horas) * 3600
    else:
        duracion_total = int(cfg["simulacion"]["duracion_segundos"])
        bloques = [
            (
                0,
                duracion_total,
                escenario["flujo_por_acceso_vph"],
                escenario["flujo_transversal_vecinos_vph"],
                "base",
            )
        ]

    # Construir cadenas de aristas para el corredor principal E-W y W-E
    sec_ew = ["W_ext"] + inters + ["E_ext"]
    ruta_ew_completa = " ".join(f"{a}_to_{b}" for a, b in zip(sec_ew[:-1], sec_ew[1:]))
    sec_we = list(reversed(sec_ew))
    ruta_we_completa = " ".join(f"{a}_to_{b}" for a, b in zip(sec_we[:-1], sec_we[1:]))

    # Prefijos hasta la intersección objetivo A para giros
    idx_a = sec_ew.index(target)
    pref_w_to_a = [f"{a}_to_{b}" for a, b in zip(sec_ew[:idx_a], sec_ew[1 : idx_a + 1])]
    pref_e_to_a = [f"{a}_to_{b}" for a, b in zip(sec_ew[-1:idx_a:-1], sec_ew[-2 : idx_a - 1 : -1])]

    lineas = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        f'    <!-- Escenario activo: {escenario_nombre} (duracion={duracion_total}s) -->',
    ]

    # Tipos de vehículos (vTypeDistribution)
    # Los buses del Corredor Rojo se pintan de rojo y priorizan el carril derecho (lcKeepRight=100.0).
    atributos_visuales = {
        "auto":  'vClass="passenger" guiShape="passenger" color="235,235,235"',
        "bus":   'vClass="bus" guiShape="bus" color="220,30,30" laneChangeModel="LC2013" lcKeepRight="100.0" lcStrategic="2.0"',
        "carga": 'vClass="truck" guiShape="truck" color="245,165,30" lcKeepRight="20.0"',
        "moto":  'vClass="motorcycle" guiShape="motorcycle" color="40,140,255"',
    }
    lineas.append('    <vTypeDistribution id="flota_mixta">')
    for nombre, props in flota.items():
        extras = atributos_visuales.get(nombre, "")
        lineas.append(
            f'        <vType id="{nombre}" probability="{props["proporcion"]:.3f}" '
            f'length="{props["length"]}" maxSpeed="{props["maxSpeed"]}" '
            f'accel="{props["accel"]}" decel="{props["decel"]}" {extras}/>'
        )
    lineas.append("    </vTypeDistribution>")

    # Rutas principales y giros en A
    lineas.append(f'    <route id="r_ew_recto" edges="{ruta_ew_completa}"/>')
    lineas.append(f'    <route id="r_ew_izq" edges="{" ".join(pref_w_to_a)} {target}_to_{target}_N"/>')
    lineas.append(f'    <route id="r_ew_der" edges="{" ".join(pref_w_to_a)} {target}_to_{target}_S"/>')

    lineas.append(f'    <route id="r_we_recto" edges="{ruta_we_completa}"/>')
    lineas.append(f'    <route id="r_we_izq" edges="{" ".join(pref_e_to_a)} {target}_to_{target}_S"/>')
    lineas.append(f'    <route id="r_we_der" edges="{" ".join(pref_e_to_a)} {target}_to_{target}_N"/>')

    # Salidas desde A hacia E y W para giros de N-S y S-N
    suf_a_to_e = [f"{a}_to_{b}" for a, b in zip(sec_ew[idx_a:-1], sec_ew[idx_a + 1 :])]
    suf_a_to_w = [f"{a}_to_{b}" for a, b in zip(sec_ew[idx_a:0:-1], sec_ew[idx_a - 1 :: -1])]

    lineas.append(f'    <route id="r_ns_recto" edges="{target}_N_to_{target} {target}_to_{target}_S"/>')
    lineas.append(f'    <route id="r_ns_izq" edges="{target}_N_to_{target} {" ".join(suf_a_to_e)}"/>')
    lineas.append(f'    <route id="r_ns_der" edges="{target}_N_to_{target} {" ".join(suf_a_to_w)}"/>')

    lineas.append(f'    <route id="r_sn_recto" edges="{target}_S_to_{target} {target}_to_{target}_N"/>')
    lineas.append(f'    <route id="r_sn_izq" edges="{target}_S_to_{target} {" ".join(suf_a_to_w)}"/>')
    lineas.append(f'    <route id="r_sn_der" edges="{target}_S_to_{target} {" ".join(suf_a_to_e)}"/>')

    for n in inters:
        if n == target:
            continue
        lineas.append(f'    <route id="r_{n}_ns" edges="{n}_N_to_{n} {n}_to_{n}_S"/>')
        lineas.append(f'    <route id="r_{n}_sn" edges="{n}_S_to_{n} {n}_to_{n}_N"/>')

    # Flujos por bloque horario
    def emitir_flujos(
        sufijo: str,
        t_ini: int,
        t_fin: int,
        prefijo: str,
        vph_total: float,
        dist: Dict[str, float],
        mapa_rutas: Dict[str, str],
    ):
        for maniobra, prop in dist.items():
            vph = vph_total * prop
            if vph > 0:
                lineas.append(
                    f'    <flow id="f_{prefijo}_{maniobra}_{sufijo}" type="flota_mixta" '
                    f'route="{mapa_rutas[maniobra]}" begin="{t_ini}" end="{t_fin}" '
                    f'vehsPerHour="{vph:.2f}" departLane="best" departSpeed="max"/>'
                )

    for t_ini, t_fin, flujos, flujos_vec, tag in bloques:
        emitir_flujos(
            tag, t_ini, t_fin, "ew", flujos["oeste_a_este"], giros["oeste_a_este"],
            {"recto": "r_ew_recto", "izquierda": "r_ew_izq", "derecha": "r_ew_der"},
        )
        emitir_flujos(
            tag, t_ini, t_fin, "we", flujos["este_a_oeste"], giros["este_a_oeste"],
            {"recto": "r_we_recto", "izquierda": "r_we_izq", "derecha": "r_we_der"},
        )
        emitir_flujos(
            tag, t_ini, t_fin, "ns", flujos["norte_a_sur"], giros["norte_a_sur"],
            {"recto": "r_ns_recto", "izquierda": "r_ns_izq", "derecha": "r_ns_der"},
        )
        emitir_flujos(
            tag, t_ini, t_fin, "sn", flujos["sur_a_norte"], giros["sur_a_norte"],
            {"recto": "r_sn_recto", "izquierda": "r_sn_izq", "derecha": "r_sn_der"},
        )
        for n, vph in flujos_vec.items():
            if n == target or vph <= 0:
                continue
            mitad = vph / 2.0
            lineas.append(
                f'    <flow id="f_{n}_ns_{tag}" type="flota_mixta" route="r_{n}_ns" '
                f'begin="{t_ini}" end="{t_fin}" vehsPerHour="{mitad:.2f}" departLane="best"/>'
            )
            lineas.append(
                f'    <flow id="f_{n}_sn_{tag}" type="flota_mixta" route="r_{n}_sn" '
                f'begin="{t_ini}" end="{t_fin}" vehsPerHour="{mitad:.2f}" departLane="best"/>'
            )

    lineas.append("</routes>")
    path = out_dir / nombre_archivo
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return path, duracion_total


def generar_sumocfg(
    cfg: Dict,
    out_dir: Path,
    nombre_cfg: str = "red_prueba.sumocfg",
    nombre_rutas: str = "red_prueba.rou.xml",
    duracion_override: int | None = None,
) -> Path:
    sim = cfg["simulacion"]
    duracion = int(duracion_override if duracion_override is not None else sim["duracion_segundos"])
    lineas = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<configuration>",
        "    <input>",
        '        <net-file value="red_prueba.net.xml"/>',
        f'        <route-files value="{nombre_rutas}"/>',
        "    </input>",
        "    <time>",
        '        <begin value="0"/>',
        f'        <end value="{duracion}"/>',
        f'        <step-length value="{float(sim["step_length_segundos"])}"/>',
        "    </time>",
        "    <processing>",
        f'        <time-to-teleport value="{int(sim.get("time_to_teleport_segundos", 300))}"/>',
        "    </processing>",
        "</configuration>",
    ]
    path = out_dir / nombre_cfg
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return path


def compilar_red(nod_path: Path, edg_path: Path, net_path: Path) -> bool:
    """Invoca netconvert si está disponible en el sistema."""
    netconvert = encontrar_binario("netconvert")
    if not netconvert:
        print(
            "[AVISO] 'netconvert' no está instalado o no está en PATH/SUMO_HOME.\n"
            "        Se generaron los archivos fuente (.nod.xml, .edg.xml, .rou.xml, .sumocfg).\n"
            "        Cuando instales SUMO, vuelve a ejecutar: python src/generar_red_sumo.py"
        )
        return False

    cmd = [
        netconvert,
        "--node-files", str(nod_path),
        "--edge-files", str(edg_path),
        "--output-file", str(net_path),
        "--tls.default-type", "static",
        "--no-turnarounds", "true",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[ERROR] Falló netconvert:\n", res.stderr)
        return False

    print(f"[OK] Red compilada exitosamente: {net_path}")
    return True


def main() -> None:
    cfg = cargar_config()
    out_dir = ROOT_DIR / "sumo_network"
    out_dir.mkdir(parents=True, exist_ok=True)

    nod = generar_nodos_xml(cfg, out_dir)
    edg = generar_aristas_xml(cfg, out_dir)
    rou, dur = generar_rutas_xml(cfg, out_dir)
    sumocfg = generar_sumocfg(cfg, out_dir, duracion_override=dur)
    net = out_dir / "red_prueba.net.xml"

    print(f"[OK] Nodos:   {nod}")
    print(f"[OK] Aristas: {edg}")
    print(f"[OK] Rutas:   {rou}")
    print(f"[OK] Config:  {sumocfg}")
    compilar_red(nod, edg, net)


if __name__ == "__main__":
    main()
