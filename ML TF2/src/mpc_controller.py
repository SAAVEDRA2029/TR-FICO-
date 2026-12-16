"""Controlador MPC que integra predicción BPNN y optimización GA (Sección III-C)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Sequence

from src.bpnn_model import BPNNPredictor, construir_ventanas
from src.ga_optimizer import EstadoIntersecciones, GAOptimizer


class MPCController:
    """Controlador Predictivo de Semáforos (MTLCS) para la intersección objetivo A."""

    ACCESOS = ("oeste_a_este", "este_a_oeste", "norte_a_sur", "sur_a_norte")

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        mpc_cfg = cfg["mpc"]
        sb = cfg["semaforo_base"]

        self.horizonte_F = int(mpc_cfg["horizonte_F"])
        self.normalizar_por_suma_pesos = bool(mpc_cfg.get("normalizar_denominador_suma_pesos", True))
        self.intervalo_s = float(cfg["simulacion"]["intervalo_recoleccion_segundos"])
        self.num_inputs = int(cfg["bpnn"]["num_inputs"])

        self.predictores: Dict[str, BPNNPredictor] = {
            acc: BPNNPredictor.desde_config(cfg) for acc in self.ACCESOS
        }
        self.ga = GAOptimizer(cfg)

        verde_ew_base = float(sb["verde_base_ew_segundos"])
        verde_ns_base = float(sb["verde_base_ns_segundos"])

        self.gt_prev_ew: Dict[str, float] = {n: verde_ew_base for n in GAOptimizer.ORDEN_NODOS}
        self.gt_prev_ns: Dict[str, float] = {n: verde_ns_base for n in GAOptimizer.ORDEN_NODOS}
        self.gt_ref_ew: Dict[str, float] = {n: verde_ew_base for n in GAOptimizer.ORDEN_NODOS}
        self.gt_ref_ns: Dict[str, float] = {n: verde_ns_base for n in GAOptimizer.ORDEN_NODOS}

        self.historial_flujo: Dict[str, Deque[float]] = {
            acc: deque(maxlen=self.num_inputs) for acc in self.ACCESOS
        }

    def entrenar_predictores(self, series_por_acceso: Dict[str, Sequence[float]]) -> Dict[str, Dict]:
        """Entrena un predictor BPNN por cada acceso usando sus datos históricos."""
        resumen: Dict[str, Dict] = {}
        for acc in self.ACCESOS:
            serie = series_por_acceso[acc]
            X, y = construir_ventanas(serie, self.num_inputs)
            resumen[acc] = self.predictores[acc].entrenar(X, y)
            # Inicializar ventana histórica con los últimos num_inputs valores reales
            self.historial_flujo[acc].clear()
            for v in serie[-self.num_inputs :]:
                self.historial_flujo[acc].append(float(v))
        return resumen

    def registrar_flujo_observado(self, flujos_intervalo: Dict[str, float]) -> None:
        """Actualiza la ventana deslizante con los conteos observados del último intervalo."""
        for acc in self.ACCESOS:
            if acc in flujos_intervalo:
                self.historial_flujo[acc].append(float(flujos_intervalo[acc]))

    def calcular_flujo_promedio_ponderado(self, predicciones: Sequence[float]) -> float:
        """Ec. (13)–(14): promedio ponderado Flow_AVG sobre el horizonte F."""
        f_len = len(predicciones)
        pesos = [f_len - f for f in range(f_len)]  # w_f = F - f
        numerador = sum(w * p for w, p in zip(pesos, predicciones))
        if self.normalizar_por_suma_pesos:
            denominador = sum(pesos)
        else:
            # Literal según imprenta de Ec. (13) en el artículo
            denominador = sum(range(f_len))
        return float(numerador / max(denominador, 1e-6))

    def paso_control(
        self,
        colas_ew: Dict[str, float],
        colas_ns: Dict[str, float],
        flujos_actuales: Dict[str, float] | None = None,
    ) -> Dict[str, object]:
        """Ejecuta un ciclo MPC (Ec. 13–15) y retorna los nuevos verdes (EW, NS) para A."""
        if flujos_actuales is not None:
            self.registrar_flujo_observado(flujos_actuales)

        # 1) Predecir horizonte F para cada acceso y calcular Flow_AVG
        predicciones: Dict[str, List[float]] = {}
        flow_avg_intervalo: Dict[str, float] = {}
        for acc in self.ACCESOS:
            hist = list(self.historial_flujo[acc])
            if len(hist) < self.num_inputs:
                # Si aún no hay historia suficiente, usa el último flujo observado
                valor = hist[-1] if hist else 0.0
                preds = [valor] * self.horizonte_F
            else:
                preds = self.predictores[acc].predecir_horizonte(hist, self.horizonte_F)
            predicciones[acc] = preds
            flow_avg_intervalo[acc] = self.calcular_flujo_promedio_ponderado(preds)

        # Tasas promedio de llegada (veh/s) para Ec. (4)
        tasa_e = flow_avg_intervalo["oeste_a_este"] / self.intervalo_s
        tasa_w = flow_avg_intervalo["este_a_oeste"] / self.intervalo_s
        tasa_n = flow_avg_intervalo["norte_a_sur"] / self.intervalo_s
        tasa_s = flow_avg_intervalo["sur_a_norte"] / self.intervalo_s

        # 2) Optimizar fase Este-Oeste (A)
        estado_ew = EstadoIntersecciones(
            gt_prev=self.gt_prev_ew,
            gt_ref=self.gt_ref_ew,
            cola_derecha_A=float(colas_ew.get("este", 0.0)),
            cola_izquierda_A=float(colas_ew.get("oeste", 0.0)),
            avg_up=tasa_n,
            avg_down=tasa_s,
        )
        res_ew = self.ga.optimizar(estado_ew)
        gt_ga_ew: Dict[str, float] = res_ew["gt_ga"]  # type: ignore[assignment]

        # 3) Optimizar fase Norte-Sur (A)
        estado_ns = EstadoIntersecciones(
            gt_prev=self.gt_prev_ns,
            gt_ref=self.gt_ref_ns,
            cola_derecha_A=float(colas_ns.get("sur", 0.0)),
            cola_izquierda_A=float(colas_ns.get("norte", 0.0)),
            avg_up=tasa_e,
            avg_down=tasa_w,
        )
        res_ns = self.ga.optimizar(estado_ns)
        gt_ga_ns: Dict[str, float] = res_ns["gt_ga"]  # type: ignore[assignment]

        # 4) Posprocesamiento (Ec. 7–12)
        self.gt_ref_ew = self.ga.actualizar_referencias(self.gt_ref_ew, gt_ga_ew)
        self.gt_ref_ns = self.ga.actualizar_referencias(self.gt_ref_ns, gt_ga_ns)

        gt_final_ew, gt_final_ns = self.ga.calcular_tiempo_verde_final(
            gt_n_a_ew=gt_ga_ew["A"],
            gt_n_a_ns=gt_ga_ns["A"],
            gt_ref_a_ew=self.gt_ref_ew["A"],
            gt_ref_a_ns=self.gt_ref_ns["A"],
            gt_prev_a_ew=self.gt_prev_ew["A"],
        )

        # Coordinar intersecciones vecinas (B, C, D, E) usando GT_ref actualizado (Ec. 7)
        gt_vecinos: Dict[str, tuple[float, float]] = {}
        for nodo in ("B", "C", "D", "E"):
            v_ew, v_ns = self.ga.calcular_tiempo_verde_final(
                gt_n_a_ew=gt_ga_ew[nodo],
                gt_n_a_ns=gt_ga_ns[nodo],
                gt_ref_a_ew=self.gt_ref_ew[nodo],
                gt_ref_a_ns=self.gt_ref_ns[nodo],
                gt_prev_a_ew=self.gt_prev_ew[nodo],
            )
            gt_vecinos[nodo] = (round(v_ew, 2), round(v_ns, 2))

        # Actualizar estado previo en las 5 intersecciones
        self.gt_prev_ew = dict(gt_ga_ew)
        self.gt_prev_ew["A"] = gt_final_ew
        self.gt_prev_ns = dict(gt_ga_ns)
        self.gt_prev_ns["A"] = gt_final_ns
        for nodo, (v_ew, v_ns) in gt_vecinos.items():
            self.gt_prev_ew[nodo] = v_ew
            self.gt_prev_ns[nodo] = v_ns

        return {
            "gt_final_ew": round(gt_final_ew, 2),
            "gt_final_ns": round(gt_final_ns, 2),
            "gt_vecinos": gt_vecinos,
            "gt_ref_ew": {k: round(v, 2) for k, v in self.gt_ref_ew.items()},
            "gt_ref_ns": {k: round(v, 2) for k, v in self.gt_ref_ns.items()},
            "non_fitness_ew": float(res_ew["non_fitness"]),  # type: ignore[arg-type]
            "non_fitness_ns": float(res_ns["non_fitness"]),  # type: ignore[arg-type]
            "flow_avg": flow_avg_intervalo,
            "predicciones_horizonte": predicciones,
        }
