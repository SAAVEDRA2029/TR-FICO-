"""Descarga el corredor real de Av. Javier Prado Este desde Overpass (OSM)
y lo compila con netconvert y polyconvert para SUMO.

Bbox: (-12.083, -76.973, -12.060, -76.943)
Cubre: Las Palmeras (E), Los Frutales (C), La Molina (A), Los Ingenieros (B), Flora Tristán (D).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OSM_DIR = ROOT_DIR / "sumo_network" / "osm_real"
BBOX = "-12.083,-76.973,-12.060,-76.943"

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

QUERY = f"""[out:xml][timeout:120];
(
  way["highway"]({BBOX});
  way["building"]({BBOX});
  way["leisure"="park"]({BBOX});
  way["amenity"="university"]({BBOX});
  way["landuse"]({BBOX});
  way["natural"="water"]({BBOX});
  node["highway"="traffic_signals"]({BBOX});
);
(._;>;);
out body;"""

# api.openstreetmap.org usa orden: min_lon,min_lat,max_lon,max_lat
OSM_API_BBOX_URL = "https://api.openstreetmap.org/api/0.6/map?bbox=-76.973,-12.083,-76.943,-12.060"


def _encontrar_binario(nombre: str) -> str:
    b = shutil.which(nombre)
    if b:
        return b
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        for ext in (".exe", ""):
            c = Path(sumo_home) / "bin" / f"{nombre}{ext}"
            if c.exists():
                return str(c)
    raise FileNotFoundError(f"No se encontró '{nombre}'. Verifica SUMO_HOME.")


def descargar_osm(destino: Path) -> Path:
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 100_000:
        print(f"[OK] Archivo OSM ya existe: {destino} ({destino.stat().st_size / 1e6:.2f} MB)")
        return destino

    data = urllib.parse.urlencode({"data": QUERY}).encode("utf-8")
    ultimo_err = None
    # 1) Intentar espejos Overpass
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            print(f"Descargando OSM desde {endpoint} ...")
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={"User-Agent": "MTLCS-SUMO-Lima/1.0 (Academic Research)"},
            )
            with urllib.request.urlopen(req, timeout=150) as resp:
                contenido = resp.read()
            if len(contenido) < 50_000:
                detalle = contenido.decode("utf-8", errors="ignore")[:300]
                raise RuntimeError(f"Respuesta demasiado pequeña ({len(contenido)} bytes): {detalle}")
            destino.write_bytes(contenido)
            print(f"[OK] Descargado: {destino} ({len(contenido) / 1e6:.2f} MB)")
            return destino
        except Exception as exc:
            print(f"[AVISO] Falló {endpoint}: {exc}")
            ultimo_err = exc

    # 2) Fallback: API oficial directa de OpenStreetMap
    try:
        print(f"Descargando OSM desde {OSM_API_BBOX_URL} ...")
        req = urllib.request.Request(
            OSM_API_BBOX_URL,
            headers={"User-Agent": "MTLCS-SUMO-Lima/1.0 (Academic Research)"},
        )
        with urllib.request.urlopen(req, timeout=150) as resp:
            contenido = resp.read()
        if len(contenido) < 50_000:
            raise RuntimeError(f"Respuesta demasiado pequeña ({len(contenido)} bytes)")
        destino.write_bytes(contenido)
        print(f"[OK] Descargado: {destino} ({len(contenido) / 1e6:.2f} MB)")
        return destino
    except Exception as exc:
        print(f"[AVISO] Falló API oficial OSM: {exc}")
        ultimo_err = exc

    raise RuntimeError(f"No se pudo descargar OSM de ninguna fuente: {ultimo_err}")


def compilar_net_y_poly(osm_path: Path) -> tuple[Path, Path]:
    netconvert = _encontrar_binario("netconvert")
    polyconvert = _encontrar_binario("polyconvert")
    sumo_home = Path(os.environ.get("SUMO_HOME", r"C:\Program Files\SUMO"))
    typemap = sumo_home / "data" / "typemap" / "osmPolyconvert.typ.xml"

    net_path = OSM_DIR / "javier_prado.net.xml"
    poly_path = OSM_DIR / "javier_prado.poly.xml"

    cmd_net = [
        netconvert,
        "--osm-files", str(osm_path),
        "--output-file", str(net_path),
        "--no-turnarounds", "true",
        "--junctions.join", "true",
        "--junctions.corner-detail", "5",
        "--tls.guess", "true",
        "--tls.discard-simple", "true",
        "--tls.join", "true",
        "--ramps.guess", "true",
        "--keep-edges.by-vclass", "passenger,bus,truck,motorcycle",
        "--remove-edges.by-type", "highway.footway,highway.path,highway.cycleway,highway.steps,highway.pedestrian",
        "--output.street-names", "true",
        "--output.original-names", "true",
    ]
    print("\nEjecutando netconvert...")
    res_net = subprocess.run(cmd_net, capture_output=True, text=True)
    if res_net.returncode != 0:
        print(res_net.stderr[-2000:])
        raise RuntimeError("Falló netconvert")
    print(f"[OK] Red OSM compilada: {net_path} ({net_path.stat().st_size / 1e6:.2f} MB)")

    if typemap.exists():
        cmd_poly = [
            polyconvert,
            "--net-file", str(net_path),
            "--osm-files", str(osm_path),
            "--type-file", str(typemap),
            "--output-file", str(poly_path),
            "--ignore-errors", "true",
        ]
        print("\nEjecutando polyconvert...")
        res_poly = subprocess.run(cmd_poly, capture_output=True, text=True)
        if res_poly.returncode != 0:
            print("[AVISO] polyconvert retornó error:", res_poly.stderr[-1000:])
        else:
            print(f"[OK] Polígonos OSM generados: {poly_path} ({poly_path.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[AVISO] No se encontró typemap en {typemap}; omitiendo polyconvert.")

    return net_path, poly_path


if __name__ == "__main__":
    osm = descargar_osm(OSM_DIR / "javier_prado.osm")
    compilar_net_y_poly(osm)
