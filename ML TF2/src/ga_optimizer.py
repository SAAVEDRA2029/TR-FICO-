"""Optimizador de tiempos de semáforo mediante Algoritmo Genético (Sección III-B).

Implementa codificación binaria para la 5-tupla (GTn_A, GTn_B, GTn_C, GTn_D, GTn_E),
selección por ruleta, cruce de 1 punto, mutación uniforme, retención 30%/reemplazo 70%,
la función non-fitness de las Ec. (2)–(6) y el posprocesamiento de las Ec. (7)–(12).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class EstadoIntersecciones:
    """Variables de tráfico requeridas por la función non-fitness (Ec. 2–6)."""

    gt_prev: Dict[str, float]  # GTp_x para x in {A, B, C, D, E}
    gt_ref: Dict[str, float]   # GToldref_x para x in {A, B, C, D, E}
    cola_derecha_A: float      # Qr_A (vehículos esperando en el acceso derecho)
    cola_izquierda_A: float    # Ql_A (vehículos esperando en el acceso izquierdo)
    avg_up: float              # tasa promedio de llegada perpendicular superior (veh/s)
    avg_down: float            # tasa promedio de llegada perpendicular inferior (veh/s)


class GAOptimizer:
    """Algoritmo Genético con codificación binaria según el artículo MTLCS."""

    ORDEN_NODOS = ("A", "B", "C", "D", "E")

    def __init__(self, cfg: Dict) -> None:
        ga = cfg["ga"]
        lim = cfg["semaforo_base"]["limites_optimizacion"]
        sb = cfg["semaforo_base"]
        mpc = cfg["mpc"]

        self.population_size = int(ga["population_size"])
        self.crossover_rate = float(ga["crossover_rate"])
        self.mutation_rate = float(ga["mutation_rate"])
        self.retention_ratio = float(ga["retention_ratio"])
        self.generations = int(ga["generations"])
        self.bits_per_gene = int(ga["chromosome_bits_per_gene"])
        self.num_genes = len(self.ORDEN_NODOS)
        self.chrom_length = self.num_genes * self.bits_per_gene

        pesos = ga["pesos_fitness"]
        self.w1 = float(pesos["w1"])
        self.w2 = float(pesos["w2"])
        self.w3 = float(pesos["w3"])
        self.w4 = float(pesos["w4"])

        self.gt_min = float(lim["GT_min_segundos"])
        self.gt_max = float(lim["GT_max_segundos"])
        self.l_diff = float(lim["L_diff_segundos"])
        self.tfp = float(lim["TFP_segundos_por_vehiculo"])

        self.ciclo_P = float(sb["ciclo_total_P_segundos"])
        self.tiempo_perdido = float(
            sb["amarillo_ew_segundos"]
            + sb["todo_rojo_ew_segundos"]
            + sb["amarillo_ns_segundos"]
            + sb["todo_rojo_ns_segundos"]
        )
        self.verde_total_ciclo = max(2.0 * self.gt_min, self.ciclo_P - self.tiempo_perdido)

        self.peso_upd_actual = float(mpc["peso_tiempo_actual_upd"])
        self.peso_upd_ref = float(mpc["peso_tiempo_ref_upd"])

        self._rng = np.random.default_rng(int(cfg["simulacion"].get("semilla_aleatoria", 42)))
        self._potencias = 2 ** np.arange(self.bits_per_gene - 1, -1, -1)
        self._max_int = float((2 ** self.bits_per_gene) - 1)

    def _decodificar_cromosoma(self, chrom: np.ndarray) -> Tuple[float, float, float, float, float]:
        genes = chrom.reshape(self.num_genes, self.bits_per_gene)
        enteros = genes @ self._potencias
        valores = self.gt_min + (enteros / self._max_int) * (self.gt_max - self.gt_min)
        return tuple(float(v) for v in valores)  # type: ignore[return-value]

    def evaluar_non_fitness(
        self,
        tupla_gt: Tuple[float, float, float, float, float],
        estado: EstadoIntersecciones,
    ) -> float:
        """Calcula la función non-fitness (Ec. 2–6); menor valor es mejor."""
        gt_a, gt_b, gt_c, gt_d, gt_e = tupla_gt
        gtp = estado.gt_prev

        # Ec. (3): minimizar el desajuste entre el verde asignado y la demanda de ambos accesos
        e1 = abs(gt_a - estado.cola_derecha_A * self.tfp) + abs(
            gt_a - estado.cola_izquierda_A * self.tfp
        )
        # Ec. (4): penalizar llegadas perpendiculares durante el rojo
        e2 = (gt_a * estado.avg_up) + (gt_a * estado.avg_down)
        # Ec. (5): intersecciones adyacentes B y C
        e3 = (abs(gt_b - gt_a) + abs(gt_b - gtp["B"])) + (
            abs(gt_c - gt_a) + abs(gt_c - gtp["C"])
        )
        # Ec. (6): intersecciones a dos cuadras D y E
        e4 = (abs(gt_d - gt_a) + abs(gt_d - gtp["D"])) + (
            abs(gt_e - gt_a) + abs(gt_e - gtp["E"])
        )
        return self.w1 * e1 + self.w2 * e2 + self.w3 * e3 + self.w4 * e4

    def _seleccion_ruleta(self, costos: np.ndarray, k: int) -> np.ndarray:
        """Selección por ruleta minimizando non-fitness (maneja valores negativos)."""
        c_max = float(np.max(costos))
        aptitud = (c_max - costos) + 1e-6
        probs = aptitud / np.sum(aptitud)
        return self._rng.choice(len(costos), size=k, replace=True, p=probs)

    def _cruce_un_punto(self, p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._rng.random() >= self.crossover_rate or self.chrom_length < 2:
            return p1.copy(), p2.copy()
        punto = int(self._rng.integers(1, self.chrom_length))
        h1 = np.concatenate([p1[:punto], p2[punto:]])
        h2 = np.concatenate([p2[:punto], p1[punto:]])
        return h1, h2

    def _mutacion_uniforme(self, chrom: np.ndarray) -> np.ndarray:
        if self._rng.random() < self.mutation_rate:
            pos = int(self._rng.integers(0, self.chrom_length))
            chrom = chrom.copy()
            chrom[pos] = 1 - chrom[pos]
        return chrom

    def optimizar(self, estado: EstadoIntersecciones) -> Dict[str, object]:
        """Ejecuta el GA y retorna la mejor 5-tupla (GTn_A..GTn_E) y su costo."""
        poblacion = self._rng.integers(0, 2, size=(self.population_size, self.chrom_length))
        n_retencion = max(2, int(round(self.population_size * self.retention_ratio)))
        n_reemplazo = self.population_size - n_retencion

        mejor_tupla: Tuple[float, float, float, float, float] | None = None
        mejor_costo = float("inf")
        historial_mejor: list[float] = []

        for _ in range(self.generations):
            tuplas = [self._decodificar_cromosoma(c) for c in poblacion]
            costos = np.array([self.evaluar_non_fitness(t, estado) for t in tuplas], dtype=float)

            idx_ord = np.argsort(costos)
            if costos[idx_ord[0]] < mejor_costo:
                mejor_costo = float(costos[idx_ord[0]])
                mejor_tupla = tuplas[idx_ord[0]]
            historial_mejor.append(mejor_costo)

            # Retención de mejores individuos (30%) y reproducción por ruleta
            padres_idx = self._seleccion_ruleta(costos, n_retencion)
            retenidos = poblacion[idx_ord[:n_retencion]].copy()

            # Cruce y mutación sobre padres seleccionados
            descendencia = []
            for i in range(0, len(padres_idx), 2):
                p1 = poblacion[padres_idx[i]]
                p2 = poblacion[padres_idx[(i + 1) % len(padres_idx)]]
                h1, h2 = self._cruce_un_punto(p1, p2)
                descendencia.append(self._mutacion_uniforme(h1))
                if len(descendencia) < n_retencion:
                    descendencia.append(self._mutacion_uniforme(h2))
            bloque_retenido = np.asarray(descendencia[:n_retencion], dtype=int)
            # Garantizar elitismo del mejor individuo de la generación
            bloque_retenido[0] = poblacion[idx_ord[0]]

            # Reemplazo del 70% con cromosomas aleatorios nuevos (según Sección III-B.1)
            nuevos = self._rng.integers(0, 2, size=(n_reemplazo, self.chrom_length))
            poblacion = np.vstack([bloque_retenido, nuevos])

        assert mejor_tupla is not None
        gt_dict = dict(zip(self.ORDEN_NODOS, mejor_tupla))
        return {
            "gt_ga": gt_dict,
            "non_fitness": mejor_costo,
            "historial_non_fitness": historial_mejor,
        }

    def actualizar_referencias(
        self,
        gt_old_ref: Dict[str, float],
        gt_new_ga: Dict[str, float],
    ) -> Dict[str, float]:
        """Ec. (7): GTref_x = (GToldref_x + GTnewref_x) / 2 para x en {B, C, D, E}."""
        nuevos_ref = dict(gt_old_ref)
        for nodo in ("B", "C", "D", "E"):
            nuevos_ref[nodo] = (float(gt_old_ref[nodo]) + float(gt_new_ga[nodo])) / 2.0
        return nuevos_ref

    def calcular_tiempo_verde_final(
        self,
        gt_n_a_ew: float,
        gt_n_a_ns: float,
        gt_ref_a_ew: float,
        gt_ref_a_ns: float,
        gt_prev_a_ew: float,
    ) -> Tuple[float, float]:
        """Aplica Ec. (8), (9)–(10), (11) y (12) para obtener (GT_final_EW, GT_final_NS)."""
        denom_upd = self.peso_upd_actual + self.peso_upd_ref
        # Ec. (8)
        gt_upd_ew = (gt_n_a_ew * self.peso_upd_actual + gt_ref_a_ew * self.peso_upd_ref) / denom_upd
        gt_upd_ns = (gt_n_a_ns * self.peso_upd_actual + gt_ref_a_ns * self.peso_upd_ref) / denom_upd

        # Ec. (9)–(10): normalización respecto al tiempo verde efectivo del ciclo P
        suma = max(gt_upd_ew + gt_upd_ns, 1e-6)
        gt_nor_ew = (gt_upd_ew / suma) * self.verde_total_ciclo

        # Ec. (11): suavizado con límite L_diff
        if abs(gt_prev_a_ew - gt_nor_ew) <= self.l_diff:
            gt_final_ew = gt_nor_ew
        elif gt_prev_a_ew > gt_nor_ew:
            gt_final_ew = gt_prev_a_ew - self.l_diff
        else:
            gt_final_ew = gt_prev_a_ew + self.l_diff

        # Ec. (12): cotas de seguridad [GT_min, GT_max] y compatibilidad con ciclo P
        gt_min_efectivo = max(self.gt_min, self.verde_total_ciclo - self.gt_max)
        gt_max_efectivo = min(self.gt_max, self.verde_total_ciclo - self.gt_min)
        gt_final_ew = float(np.clip(gt_final_ew, gt_min_efectivo, gt_max_efectivo))
        gt_final_ns = float(self.verde_total_ciclo - gt_final_ew)
        return gt_final_ew, gt_final_ns
