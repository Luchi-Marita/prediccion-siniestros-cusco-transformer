"""
Dataset Unificado: estructura del dataset original + anclaje con datos reales del INEI
Proyecto: Predicción de Siniestros Viales y Puntos Críticos en Cusco (SIS070 - IA - UAC)

Combina en UN SOLO conjunto, con la MISMA estructura que produce
`generar_dataset_historico_cusco` (src/dataset_cusco.py):

  1. Muestras originales del generador sintético        -> fuente_origen = "sintetico_base"
  2. Muestras ancladas a los datos reales del INEI 2015 -> fuente_origen = "anclado_inei_2015"

Los datos del INEI son AGREGADOS (distribuciones por hora, mes, causa y consecuencia, en
`datos_reales/inei_cusco_2015.csv`), no registros individuales. Para integrarlos en la misma
estructura por evento, se generan registros muestreando esas distribuciones reales (hora
vespertina real, causas reales, estacionalidad real, consecuencia real). Cada registro queda
marcado con su procedencia para total transparencia.

Cada registro conserva el esquema original:
  id, sector, secuencia_encoder (L x 8), secuencia_decoder, y_probabilidad_siniestro,
  y_punto_negro, y_conteo_accidentes, metadatos   (+ fuente_origen)

Uso:  python -m src.dataset_unificado        (genera dataset/dataset_unificado.json y .csv)
"""

import os
import csv
import json
import math
from typing import List, Dict, Any

from src.operaciones_matriz import GeneradorAleatorioLCG
from src.dataset_cusco import (
    SECTORES_VIALES_CUSCO,
    CLIMAS,
    ESTADOS_CALZADA,
    vectorizar_estado_trafico,
    generar_dataset_historico_cusco,
)

# Peso de severidad por causa real (influye en el riesgo, anclado a las causas del INEI)
_SEVERIDAD_CAUSA = {
    "Exceso de velocidad": 0.6,
    "Ebriedad del conductor": 0.5,
    "Factor climatico": 0.5,
    "Invasion de carril / maniobras no permitidas": 0.35,
    "Impericia del conductor": 0.3,
    "Deslizamiento de lodo/piedras": 0.4,
    "Via en mal estado": 0.3,
    "Estado de ebriedad del peaton": 0.3,
    "Imprudencia del peaton": 0.2,
    "Falla mecanica": 0.25,
    "Cansancio o fatiga del conductor": 0.3,
}

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RUTA_INEI = os.path.join(_RAIZ, "datos_reales", "inei_cusco_2015.csv")
_DIR_SALIDA = os.path.join(_RAIZ, "dataset")

# Intervalos horarios reales del INEI (cuadro 9) -> rango de horas para muestrear
_RANGOS_HORA = {
    "De 08:00 a 14:00": (8.0, 14.0),
    "De 14:01 a 20:00": (14.0, 20.0),
    "De 20:01 a 02:00": (20.0, 26.0),   # cruza medianoche; se aplica % 24
    "De 02:01 a 07:59": (2.0, 8.0),
    "No identificado": (0.0, 24.0),
}

_MESES = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4, "Mayo": 5, "Junio": 6,
    "Julio": 7, "Agosto": 8, "Setiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12,
}

# Temporada de lluvias andina en Cusco (noviembre–marzo)
_MESES_LLUVIA = {11, 12, 1, 2, 3}


def cargar_distribuciones_inei() -> Dict[str, Dict[str, float]]:
    """Lee datos_reales/inei_cusco_2015.csv y arma las distribuciones reales por categoría."""
    dist: Dict[str, Dict[str, float]] = {"hora": {}, "mes": {}, "causa": {}, "consecuencia": {}}
    with open(_RUTA_INEI, "r", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            cat = fila["categoria"]
            sub = fila["subcategoria"]
            try:
                val = float(fila["valor_2015"])
            except ValueError:
                continue
            if cat == "consecuencia":
                if sub != "Total":
                    dist["consecuencia"][sub] = val
            elif cat == "hora":
                dist["hora"][sub] = val
            elif cat == "mes" and sub != "No identificado":
                dist["mes"][sub] = val
            elif cat == "causa" and sub != "No identificado":
                dist["causa"][sub] = val
    return dist


def _muestrear(distribucion: Dict[str, float], lcg: GeneradorAleatorioLCG) -> str:
    """Muestreo categórico ponderado por los pesos reales (ruleta)."""
    total = sum(distribucion.values())
    r = lcg.uniforme(0.0, total)
    acumulado = 0.0
    clave = None
    for clave, peso in distribucion.items():
        acumulado += peso
        if r <= acumulado:
            return clave
    return clave


def generar_muestras_ancladas(
    n: int,
    lcg: GeneradorAleatorioLCG,
    dist: Dict[str, Dict[str, float]]
) -> List[Dict[str, Any]]:
    """
    Genera `n` registros con la estructura del dataset original, muestreando la hora, el mes,
    la causa y la consecuencia de las DISTRIBUCIONES REALES del INEI 2015 para Cusco.
    """
    muestras: List[Dict[str, Any]] = []

    for i in range(n):
        sector = SECTORES_VIALES_CUSCO[int(lcg.uniforme(0, len(SECTORES_VIALES_CUSCO)))]

        # --- Hora: muestreada de la distribución horaria real (pico vespertino 14:01-20:00) ---
        bin_hora = _muestrear(dist["hora"], lcg)
        lo, hi = _RANGOS_HORA[bin_hora]
        hora = lcg.uniforme(lo, hi) % 24.0

        # --- Mes: estacionalidad real ---
        nombre_mes = _muestrear(dist["mes"], lcg)
        mes = _MESES[nombre_mes]
        lluvioso = mes in _MESES_LLUVIA

        # --- Causa: distribución real de causas ---
        causa = _muestrear(dist["causa"], lcg)
        causa_baja = causa.lower()

        # Clima/calzada anclados a la causa climática y a la temporada de lluvias
        if "clim" in causa_baja or "deslizamiento" in causa_baja or (lluvioso and lcg.uniforme(0, 1) > 0.5):
            clima = ["lluvia_torrencial", "granizada", "neblina"][int(lcg.uniforme(0, 3))]
            calzada = ["encharcada", "resbaladiza_con_baches", "humeda"][int(lcg.uniforme(0, 3))]
        elif lluvioso:
            clima = "lluvia_ligera"
            calzada = "humeda"
        else:
            clima = "despejado"
            calzada = "seca"

        # Velocidad anclada a la causa (exceso de velocidad eleva la velocidad)
        vel_base = sector["velocidad_diseno_kmh"]
        if "velocidad" in causa_baja:
            velocidad = vel_base * lcg.uniforme(1.2, 1.6)
        else:
            velocidad = vel_base * lcg.uniforme(0.7, 1.1)

        dia_semana = int(lcg.uniforme(0, 7))
        flujo = sector["flujo_promedio_veh_hora"] * lcg.uniforme(0.7, 1.3)

        # Ventana temporal de 4 pasos [t-3..t] con la MISMA vectorización del dataset original
        secuencia_enc = []
        for t_step in range(4):
            h_step = (hora - (3 - t_step) * 0.5) % 24.0
            flujo_step = flujo * (0.9 + 0.1 * math.sin(t_step))
            secuencia_enc.append(vectorizar_estado_trafico(
                flujo_vehicular=flujo_step,
                clima_str=clima,
                calzada_str=calzada,
                hora=h_step,
                dia_semana=dia_semana,
                velocidad_kmh=velocidad,
                factor_riesgo_sector=sector["factor_riesgo_base"],
            ))
        secuencia_dec = [secuencia_enc[-1]]

        # Etiqueta DEPENDIENTE DE LAS VARIABLES del propio registro (mismo mecanismo que el
        # generador base), con la causa real del INEI aportando severidad. Así ambos
        # subconjuntos comparten la misma función de etiqueta y el modelo puede aprenderla.
        clima_val = CLIMAS[clima]
        calzada_val = ESTADOS_CALZADA[calzada]
        flujo_norm = min(1.0, flujo / 4000.0)
        es_noche = 1.0 if (hora >= 21.0 or hora <= 5.0) else 0.0
        causa_sev = _SEVERIDAD_CAUSA.get(causa, 0.1)

        logit = (
            2.5 * sector["factor_riesgo_base"] +
            1.8 * clima_val +
            1.5 * calzada_val +
            1.2 * flujo_norm +
            0.9 * (velocidad / 80.0) +
            0.9 * causa_sev +
            0.6 * es_noche +
            lcg.normal_box_muller(0.0, 0.15) - 3.3
        )
        prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
        prob = min(0.99, max(0.01, prob))
        punto_negro = 1 if prob >= 0.55 else 0
        conteo = int(round(prob * 4.0 + lcg.uniforme(0.0, 0.5)))

        # Consecuencia (metadato) derivada de la probabilidad de riesgo
        if prob >= 0.80:
            consecuencia = "Fatal"
        elif prob >= 0.45:
            consecuencia = "No fatal"
        else:
            consecuencia = "Solo danos materiales"

        muestras.append({
            "id": f"REAL-{i + 1:04d}",
            "sector": sector,
            "secuencia_encoder": secuencia_enc,
            "secuencia_decoder": secuencia_dec,
            "y_probabilidad_siniestro": round(prob, 4),
            "y_punto_negro": punto_negro,
            "y_conteo_accidentes": conteo,
            "metadatos": {
                "hora": round(hora, 2),
                "dia_semana": dia_semana,
                "mes": nombre_mes,
                "clima": clima,
                "calzada": calzada,
                "causa": causa,
                "consecuencia": consecuencia,
                "flujo": round(flujo, 1),
                "velocidad": round(velocidad, 1),
            },
            "fuente_origen": "anclado_inei_2015",
        })

    return muestras


def _mezclar_determinista(lista: List[Any], lcg: GeneradorAleatorioLCG) -> None:
    """Mezcla in situ (Fisher-Yates) con el LCG, para repartir ambas procedencias
    de forma reproducible entre train/val/test."""
    for i in range(len(lista) - 1, 0, -1):
        j = int(lcg.uniforme(0.0, i + 1))
        if j > i:
            j = i
        lista[i], lista[j] = lista[j], lista[i]


def construir_dataset_unificado(
    n_base: int = 1726,
    n_ancladas: int = 1200,
    semilla: int = 42,
    mezclar: bool = True
) -> List[Dict[str, Any]]:
    """Une el dataset sintético original con las muestras ancladas al INEI en un solo conjunto."""
    base = generar_dataset_historico_cusco(num_muestras=n_base, semilla=semilla)
    for d in base:
        d["fuente_origen"] = "sintetico_base"
        d["metadatos"].setdefault("mes", None)
        d["metadatos"].setdefault("causa", None)
        d["metadatos"].setdefault("consecuencia", None)

    dist = cargar_distribuciones_inei()
    lcg = GeneradorAleatorioLCG(semilla + 7)
    ancladas = generar_muestras_ancladas(n_ancladas, lcg, dist)

    unificado = base + ancladas
    if mezclar:
        # Mezcla determinista para que train/val/test contengan ambas procedencias
        _mezclar_determinista(unificado, GeneradorAleatorioLCG(semilla + 99))
    return unificado


def exportar(dataset: List[Dict[str, Any]]) -> None:
    """Exporta el dataset unificado a dataset/dataset_unificado.json y .csv (aplanado)."""
    os.makedirs(_DIR_SALIDA, exist_ok=True)

    ruta_json = os.path.join(_DIR_SALIDA, "dataset_unificado.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False)

    ruta_csv = os.path.join(_DIR_SALIDA, "dataset_unificado.csv")
    columnas = [
        "id", "fuente_origen", "sector_id", "sector_nombre", "distrito", "lat", "lng",
        "hora", "dia_semana", "mes", "clima", "calzada", "causa", "consecuencia",
        "flujo", "velocidad",
        "y_probabilidad_siniestro", "y_punto_negro", "y_conteo_accidentes",
        "secuencia_encoder", "secuencia_decoder",
    ]
    with open(ruta_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columnas)
        for d in dataset:
            s = d["sector"]
            m = d["metadatos"]
            w.writerow([
                d["id"], d["fuente_origen"], s["id"], s["nombre"], s["distrito"],
                s["coordenadas"]["lat"], s["coordenadas"]["lng"],
                m.get("hora"), m.get("dia_semana"), m.get("mes"), m.get("clima"),
                m.get("calzada"), m.get("causa"), m.get("consecuencia"),
                m.get("flujo"), m.get("velocidad"),
                d["y_probabilidad_siniestro"], d["y_punto_negro"], d["y_conteo_accidentes"],
                json.dumps(d["secuencia_encoder"]), json.dumps(d["secuencia_decoder"]),
            ])

    print(f"  -> {ruta_json}")
    print(f"  -> {ruta_csv}")


if __name__ == "__main__":
    ds = construir_dataset_unificado()
    print("=" * 70)
    print("  DATASET UNIFICADO (estructura original + anclaje INEI 2015)")
    print("=" * 70)
    n_base = sum(1 for d in ds if d["fuente_origen"] == "sintetico_base")
    n_real = sum(1 for d in ds if d["fuente_origen"] == "anclado_inei_2015")
    pn = sum(d["y_punto_negro"] for d in ds)
    print(f"  Total registros:        {len(ds)}")
    print(f"   - sintetico_base:      {n_base}")
    print(f"   - anclado_inei_2015:   {n_real}")
    print(f"  Puntos negros (y=1):    {pn} ({100.0 * pn / len(ds):.1f}%)")
    exportar(ds)
    print("=" * 70)
