"""Modelo de predicción de flujo vehicular basado en BPNN (Sección III-A y IV-B.1).

Implementación en NumPy puro con retropropagación (activación sigmoide),
orden aleatorio de muestras por ciclo (epoch), normalización min-max y
pronóstico recursivo para el horizonte MPC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.metricas import calcular_mape, calcular_mse


def _sigmoide(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def calcular_neuronas_ocultas(
    num_muestras: int,
    num_entradas: int,
    num_salidas: int = 1,
    alpha: float = 5.0,
) -> int:
    """Fórmula de la Ec. (1) del artículo: Nh = Ns / (alpha * (Ni + No))."""
    nh = int(round(num_muestras / (alpha * (num_entradas + num_salidas))))
    return max(1, nh)


def construir_ventanas(
    serie: Sequence[float],
    num_inputs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convierte una serie temporal 1D en pares (X, y) de ventanas deslizantes."""
    datos = np.asarray(serie, dtype=float)
    if datos.size <= num_inputs:
        raise ValueError(
            f"La serie ({datos.size}) debe tener más elementos que num_inputs ({num_inputs})."
        )
    X, y = [], []
    for i in range(num_inputs, datos.size):
        X.append(datos[i - num_inputs : i])
        y.append(datos[i])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1, 1)


def generar_datos_sinteticos_dos_picos(
    cfg: Dict,
    dias: int = 5,
    flujo_pico_vph: float | None = None,
    ruido_relativo: float = 0.06,
    semilla: int = 42,
) -> np.ndarray:
    """Genera una serie sintética de flujo (veh/intervalo) con 2 picos diarios.

    Útil para entrenar y validar BPNN/MPC antes de contar con aforos reales
    de Av. Javier Prado con Av. La Molina.
    """
    rng = np.random.default_rng(semilla)
    t_int_min = int(cfg["bpnn"]["intervalo_t_int_minutos"])
    pasos_por_hora = max(1, 60 // t_int_min)

    if flujo_pico_vph is None:
        esc = cfg["demanda_vehicular"]["escenarios"]["hora_punta"]["flujo_por_acceso_vph"]
        flujo_pico_vph = float(esc["oeste_a_este"])

    perfil = cfg["demanda_vehicular"]["escenarios"]["perfil_diario_dos_picos"]
    mults = perfil["multiplicador_por_hora"]
    horas = sorted(int(h) for h in mults.keys())

    flujo_base_intervalo = flujo_pico_vph * (t_int_min / 60.0)
    serie: List[float] = []
    for _ in range(dias):
        for h in horas:
            factor_hora = float(mults[str(h)])
            for _ in range(pasos_por_hora):
                ruido = rng.normal(0.0, ruido_relativo)
                valor = max(1.0, flujo_base_intervalo * factor_hora * (1.0 + ruido))
                serie.append(valor)
    return np.asarray(serie, dtype=float)


@dataclass
class BPNNPredictor:
    """Red Neuronal de Retropropagación (BPNN) de 1 capa oculta."""

    num_inputs: int = 4
    num_hidden: int = 6
    num_outputs: int = 1
    learning_rate: float = 0.8
    training_cycles: int = 60
    error_threshold: float = 0.005
    seed: int = 42

    w_ih: np.ndarray = field(init=False)
    b_h: np.ndarray = field(init=False)
    w_ho: np.ndarray = field(init=False)
    b_o: np.ndarray = field(init=False)
    x_min: float = field(init=False, default=0.0)
    x_max: float = field(init=False, default=1.0)
    historial_error: List[float] = field(init=False, default_factory=list)
    entrenado: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._inicializar_pesos()

    @classmethod
    def desde_config(cls, cfg: Dict) -> "BPNNPredictor":
        b = cfg["bpnn"]
        return cls(
            num_inputs=int(b["num_inputs"]),
            num_hidden=int(b["num_hidden"]),
            num_outputs=int(b["num_outputs"]),
            learning_rate=float(b["learning_rate"]),
            training_cycles=int(b["training_cycles"]),
            error_threshold=float(b["error_threshold"]),
            seed=int(cfg["simulacion"].get("semilla_aleatoria", 42)),
        )

    def _inicializar_pesos(self) -> None:
        limite_ih = np.sqrt(6.0 / (self.num_inputs + self.num_hidden))
        limite_ho = np.sqrt(6.0 / (self.num_hidden + self.num_outputs))
        self.w_ih = self._rng.uniform(-limite_ih, limite_ih, (self.num_inputs, self.num_hidden))
        self.b_h = np.zeros(self.num_hidden, dtype=float)
        self.w_ho = self._rng.uniform(-limite_ho, limite_ho, (self.num_hidden, self.num_outputs))
        self.b_o = np.zeros(self.num_outputs, dtype=float)

    def _norm(self, val: np.ndarray) -> np.ndarray:
        rango = max(self.x_max - self.x_min, 1e-8)
        return (val - self.x_min) / rango

    def _desnorm(self, val: np.ndarray) -> np.ndarray:
        rango = max(self.x_max - self.x_min, 1e-8)
        return val * rango + self.x_min

    def _forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = _sigmoide(x @ self.w_ih + self.b_h)
        o = _sigmoide(h @ self.w_ho + self.b_o)
        return h, o

    def entrenar(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Entrena la BPNN con muestras (X, y) en orden aleatorio por ciclo."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1, self.num_outputs)

        if X_arr.shape[1] != self.num_inputs:
            raise ValueError(f"Se esperaban {self.num_inputs} entradas, se recibieron {X_arr.shape[1]}.")

        # Escala min-max con pequeño margen para no saturar la sigmoide en 0/1
        min_val = float(min(X_arr.min(), y_arr.min()))
        max_val = float(max(X_arr.max(), y_arr.max()))
        margen = max((max_val - min_val) * 0.1, 1.0)
        self.x_min = max(0.0, min_val - margen)
        self.x_max = max_val + margen

        Xn = self._norm(X_arr)
        yn = self._norm(y_arr)
        n = Xn.shape[0]
        self.historial_error.clear()

        mse_final = 0.0
        for ciclo in range(1, self.training_cycles + 1):
            indices = self._rng.permutation(n)
            for idx in indices:
                xi = Xn[idx]
                yi = yn[idx]
                h, o = self._forward(xi)

                # Derivadas de MSE y sigmoide
                delta_o = (yi - o) * o * (1.0 - o)
                delta_h = (self.w_ho @ delta_o) * h * (1.0 - h)

                self.w_ho += self.learning_rate * np.outer(h, delta_o)
                self.b_o += self.learning_rate * delta_o
                self.w_ih += self.learning_rate * np.outer(xi, delta_h)
                self.b_h += self.learning_rate * delta_h

            _, preds_n = self._forward(Xn)
            mse_final = calcular_mse(yn.ravel(), preds_n.ravel())
            self.historial_error.append(mse_final)
            if mse_final <= self.error_threshold:
                break

        self.entrenado = True
        preds_real = self._desnorm(preds_n).ravel()
        return {
            "ciclos_ejecutados": len(self.historial_error),
            "mse_normalizado": mse_final,
            "mape_entrenamiento_pct": calcular_mape(y_arr.ravel(), preds_real),
        }

    def predecir(self, X: np.ndarray) -> np.ndarray:
        """Predice flujo vehicular en escala real (vehículos por intervalo)."""
        if not self.entrenado:
            raise RuntimeError("La BPNN debe entrenarse antes de predecir.")
        X_arr = np.asarray(X, dtype=float)
        una_muestra = X_arr.ndim == 1
        if una_muestra:
            X_arr = X_arr.reshape(1, -1)
        _, o_n = self._forward(self._norm(X_arr))
        o_real = np.maximum(0.0, self._desnorm(o_n))
        return o_real.ravel()

    def predecir_horizonte(
        self,
        ultimos_flujos: Sequence[float],
        horizonte_F: int,
    ) -> List[float]:
        """Pronóstico recursivo de F intervalos futuros (Sección III-C).

        T0 usa [T-4, T-3, T-2, T-1]; T1 usa [T-3, T-2, T-1, pred(T0)], etc.
        """
        if len(ultimos_flujos) < self.num_inputs:
            raise ValueError(
                f"Se necesitan al menos {self.num_inputs} flujos previos; "
                f"se recibieron {len(ultimos_flujos)}."
            )
        ventana = list(map(float, ultimos_flujos[-self.num_inputs :]))
        predicciones: List[float] = []
        for _ in range(horizonte_F):
            pred = float(self.predecir(np.asarray(ventana, dtype=float))[0])
            predicciones.append(pred)
            ventana = ventana[1:] + [pred]
        return predicciones

    def evaluar(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evalúa la red sobre un conjunto de prueba usando MSE y MAPE."""
        preds = self.predecir(X_test)
        y_real = np.asarray(y_test, dtype=float).ravel()
        return {
            "mse": calcular_mse(y_real, preds),
            "mape_pct": calcular_mape(y_real, preds),
        }
