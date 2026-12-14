"""
Módulo de Entrenamiento de las Cabezas de Salida (Readout) por Descenso de Gradiente
Proyecto: Predicción de Siniestros Viales y Puntos Críticos en Cusco (SIS070 - IA - UAC)

ENFOQUE METODOLÓGICO (random-feature / reservoir):
El encoder-decoder Transformer se inicializa de forma DETERMINISTA (semilla 42) y se
CONGELA, actuando como un extractor de características no lineal fijo. Las cabezas de
salida —regresión logística para la clasificación de riesgo/punto negro y regresión
lineal para el conteo de siniestros— se AJUSTAN desde los datos mediante descenso de
gradiente programado en Python puro (sin NumPy/PyTorch/TensorFlow). Para una comparación
justa, el modelo de línea base se entrena con el mismo procedimiento sobre el último
vector observado.

Este módulo:
  1. Extrae características latentes congeladas para los conjuntos de entrenamiento y
     validación (particiones 70% / 15%, idénticas a las de 'evaluador.py').
  2. Entrena por gradiente las cabezas del Transformer y del baseline.
  3. Registra curvas de pérdida (BCE) REALES por época para train y validación.
  4. Persiste los pesos aprendidos y las curvas en 'pesos_entrenados.json'.

Uso:  python -m src.entrenador        (desde la raíz del repositorio)
"""

import math
import json
import os
from typing import List, Dict, Any, Tuple

from src.modelo_transformer import TransformerSiniestrosCusco
from src.dataset_unificado import construir_dataset_unificado


# Ruta del archivo de pesos entrenados (raíz del repositorio, junto a servidor.py)
RUTA_PESOS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "pesos_entrenados.json"
)

Vector = List[float]
Matrix = List[List[float]]


# ============================================================================
# UTILIDADES NUMÉRICAS
# ============================================================================

def _sigmoide(z: float) -> float:
    if z < -50.0:
        return 0.0
    if z > 50.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def _estandarizar(X: Matrix) -> Tuple[Matrix, Vector, Vector]:
    """Estandariza por columna (z-score). Devuelve (X', mu, sigma)."""
    n = len(X)
    d = len(X[0])
    mu = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    var = [sum((X[i][j] - mu[j]) ** 2 for i in range(n)) / n for j in range(d)]
    sigma = [math.sqrt(v) + 1e-8 for v in var]
    Xs = [[(X[i][j] - mu[j]) / sigma[j] for j in range(d)] for i in range(n)]
    return Xs, mu, sigma


def _aplicar_estandarizacion(X: Matrix, mu: Vector, sigma: Vector) -> Matrix:
    d = len(mu)
    return [[(fila[j] - mu[j]) / sigma[j] for j in range(d)] for fila in X]


def _revertir_pesos(w_s: Vector, b_s: float, mu: Vector, sigma: Vector) -> Tuple[Vector, float]:
    """
    Convierte pesos entrenados en espacio estandarizado (x' = (x-mu)/sigma) a su
    equivalente exacto en el espacio de características CRUDO, de modo que el modelo
    aplique simplemente w·x + b sobre la característica original sin re-escalar.
        w_s·x' + b_s = (w_s/sigma)·x + (b_s - sum w_s·mu/sigma)
    """
    d = len(w_s)
    w = [w_s[j] / sigma[j] for j in range(d)]
    b = b_s - sum(w_s[j] * mu[j] / sigma[j] for j in range(d))
    return w, b


def _bce(X: Matrix, y: Vector, w: Vector, b: float) -> float:
    """Entropía cruzada binaria media."""
    n = len(X)
    if n == 0:
        return 0.0
    d = len(w)
    s = 0.0
    for i in range(n):
        z = b + sum(w[j] * X[i][j] for j in range(d))
        p = min(1.0 - 1e-9, max(1e-9, _sigmoide(z)))
        s += -(y[i] * math.log(p) + (1.0 - y[i]) * math.log(1.0 - p))
    return s / n


# ============================================================================
# ENTRENADORES POR DESCENSO DE GRADIENTE (PYTHON PURO)
# ============================================================================

def entrenar_logistica(
    X: Matrix, y: Vector,
    Xv: Matrix, yv: Vector,
    epocas: int = 120, lr: float = 0.8
) -> Tuple[Vector, float, List[Dict[str, Any]]]:
    """
    Regresión logística por descenso de gradiente batch con pérdida BCE.
    Registra la pérdida de entrenamiento y validación en cada época (curva REAL).
    Gradiente: dL/dw_j = mean((p - y) * x_j), dL/db = mean(p - y).
    """
    n = len(X)
    d = len(X[0])
    w = [0.0 for _ in range(d)]
    b = 0.0
    curva: List[Dict[str, Any]] = []

    for ep in range(1, epocas + 1):
        gw = [0.0 for _ in range(d)]
        gb = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(d))
            err = _sigmoide(z) - y[i]
            for j in range(d):
                gw[j] += err * X[i][j]
            gb += err
        for j in range(d):
            w[j] -= lr * gw[j] / n
        b -= lr * gb / n

        curva.append({
            "epoca": ep,
            "loss_entrenamiento": round(_bce(X, y, w, b), 4),
            "loss_validacion": round(_bce(Xv, yv, w, b), 4)
        })

    return w, b, curva


def entrenar_lineal(
    X: Matrix, y: Vector,
    epocas: int = 200, lr: float = 0.5
) -> Tuple[Vector, float]:
    """Regresión lineal por descenso de gradiente batch con pérdida MSE."""
    n = len(X)
    d = len(X[0])
    w = [0.0 for _ in range(d)]
    b = 0.0
    for _ in range(epocas):
        gw = [0.0 for _ in range(d)]
        gb = 0.0
        for i in range(n):
            pred = b + sum(w[j] * X[i][j] for j in range(d))
            err = pred - y[i]
            for j in range(d):
                gw[j] += err * X[i][j]
            gb += err
        for j in range(d):
            w[j] -= lr * 2.0 * gw[j] / n
        b -= lr * 2.0 * gb / n
    return w, b


# ============================================================================
# ORQUESTACIÓN: EXTRAER CARACTERÍSTICAS, ENTRENAR Y PERSISTIR
# ============================================================================

def entrenar_y_guardar(semilla: int = 42, verbose: bool = True) -> Dict[str, Any]:
    """
    Flujo completo de entrenamiento. Mantiene la MISMA partición que evaluador.py:
    train = [:70%], val = [70%:85%], test = [85%:] (test jamás se toca aquí).
    """
    dataset = construir_dataset_unificado(semilla=semilla)
    n = len(dataset)
    ntr = int(n * 0.70)
    nv = int(n * 0.15)
    train = dataset[:ntr]
    val = dataset[ntr:ntr + nv]

    if verbose:
        print(f"[1/4] Dataset: {n} muestras | train={len(train)} val={len(val)} test={n - ntr - nv}")

    # --- Extractor Transformer CONGELADO (semilla determinista) ---
    extractor = TransformerSiniestrosCusco(semilla=semilla)

    def feats_tf(ds: List[Dict[str, Any]]) -> Matrix:
        return [extractor.extraer_vector_latente(d["secuencia_encoder"], d["secuencia_decoder"]) for d in ds]

    if verbose:
        print("[2/4] Extrayendo características latentes congeladas (Transformer)...")
    Xtr = feats_tf(train)
    Xv = feats_tf(val)

    y_bin_tr = [float(d["y_punto_negro"]) for d in train]
    y_bin_v = [float(d["y_punto_negro"]) for d in val]
    y_cnt_tr = [float(d["y_conteo_accidentes"]) for d in train]

    # --- Entrenamiento de las cabezas del Transformer ---
    if verbose:
        print("[3/4] Entrenando cabezas (riesgo logística + conteo lineal) por gradiente...")
    Xtr_s, mu, sigma = _estandarizar(Xtr)
    Xv_s = _aplicar_estandarizacion(Xv, mu, sigma)

    w_r_s, b_r_s, curva = entrenar_logistica(Xtr_s, y_bin_tr, Xv_s, y_bin_v, epocas=200, lr=0.3)
    w_riesgo, b_riesgo = _revertir_pesos(w_r_s, b_r_s, mu, sigma)

    w_c_s, b_c_s = entrenar_lineal(Xtr_s, y_cnt_tr, epocas=400, lr=0.03)
    w_conteo, b_conteo = _revertir_pesos(w_c_s, b_c_s, mu, sigma)

    # --- Entrenamiento del BASELINE sobre el último vector observado (8-dim crudo) ---
    Xtr_b = [d["secuencia_encoder"][-1] for d in train]
    Xv_b = [d["secuencia_encoder"][-1] for d in val]
    Xtrb_s, mub, sigb = _estandarizar(Xtr_b)
    Xvb_s = _aplicar_estandarizacion(Xv_b, mub, sigb)

    wb_s, bb_s, _ = entrenar_logistica(Xtrb_s, y_bin_tr, Xvb_s, y_bin_v, epocas=200, lr=0.3)
    w_bl_logit, b_bl_logit = _revertir_pesos(wb_s, bb_s, mub, sigb)
    wbc_s, bbc_s = entrenar_lineal(Xtrb_s, y_cnt_tr, epocas=400, lr=0.03)
    w_bl_conteo, b_bl_conteo = _revertir_pesos(wbc_s, bbc_s, mub, sigb)

    datos = {
        "meta": {
            "descripcion": "Pesos de las cabezas de salida ajustados por descenso de gradiente en Python puro.",
            "enfoque": "Encoder-Decoder Transformer congelado (extractor de caracteristicas) + readout entrenado.",
            "semilla": semilla,
            "epocas_logistica": 200,
            "epocas_lineal": 400,
            "lr_logistica": 0.3,
            "lr_lineal": 0.03,
            "n_train": len(train),
            "n_val": len(val)
        },
        "transformer_heads": {
            "w_riesgo": [round(v, 6) for v in w_riesgo],
            "b_riesgo": round(b_riesgo, 6),
            "w_conteo": [round(v, 6) for v in w_conteo],
            "b_conteo": round(b_conteo, 6)
        },
        "baseline": {
            "w_logit": [round(v, 6) for v in w_bl_logit],
            "b_logit": round(b_bl_logit, 6),
            "w_conteo": [round(v, 6) for v in w_bl_conteo],
            "b_conteo": round(b_bl_conteo, 6)
        },
        "curvas_aprendizaje": curva
    }

    if verbose:
        print("[4/4] Guardando pesos y curvas...")
    with open(RUTA_PESOS, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"      -> {RUTA_PESOS}")
        print(f"      BCE train: {curva[0]['loss_entrenamiento']:.4f} -> {curva[-1]['loss_entrenamiento']:.4f}")
        print(f"      BCE val:   {curva[0]['loss_validacion']:.4f} -> {curva[-1]['loss_validacion']:.4f}")

    return datos


if __name__ == "__main__":
    entrenar_y_guardar(semilla=42, verbose=True)
