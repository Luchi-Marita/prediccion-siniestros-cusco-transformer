# Dataset Unificado — Siniestros Viales Cusco

Un **único** conjunto de datos que combina, con la **misma estructura** que el dataset original
del proyecto (`src/dataset_cusco.py`), dos procedencias:

| fuente_origen | registros | descripción |
|---|---:|---|
| `sintetico_base` | 1 726 | Muestras del generador sintético original (sin cambios de esquema). |
| `anclado_inei_2015` | 1 200 | Muestras generadas **muestreando las distribuciones reales del INEI 2015** para Cusco. |
| **Total** | **2 926** | Puntos negros (y=1): 44.6 %. |

Generado por `src/dataset_unificado.py` (reproducible, semilla 42). Para regenerarlo:

```bash
python -m src.dataset_unificado
```

Salida: `dataset/dataset_unificado.json` (estructura completa) y `dataset/dataset_unificado.csv`
(aplanado, con la secuencia serializada en JSON).

## Esquema de cada registro (idéntico al dataset original + procedencia)

- `id` — `SAMP-####` (base) o `REAL-####` (anclado).
- `fuente_origen` — `sintetico_base` | `anclado_inei_2015`. **Campo de trazabilidad.**
- `sector` — nodo vial (id, nombre, distrito, coordenadas, flujo, pendiente, factor de riesgo…).
- `secuencia_encoder` — ventana temporal `L=4 × 8` características `[flujo, clima, calzada, hora_sin, hora_cos, dia_sin, vel, riesgo_sector]`.
- `secuencia_decoder` — paso objetivo (shifted).
- `y_probabilidad_siniestro`, `y_punto_negro` (0/1), `y_conteo_accidentes`.
- `metadatos` — `hora, dia_semana, mes, clima, calzada, causa, consecuencia, flujo, velocidad`
  (los campos `mes/causa/consecuencia` solo están poblados en los registros `anclado_inei_2015`).

## Cómo se anclaron los registros reales

Los datos del INEI son **agregados** (totales y distribuciones), no registros individuales. Para
integrarlos en la estructura por evento, cada registro `anclado_inei_2015` se genera **muestreando
las distribuciones reales** de `datos_reales/inei_cusco_2015.csv`:

- **Hora** ← distribución horaria real → **67 % cae en 14:01–20:00** (pico vespertino real de Cusco).
- **Causa** ← distribución real → **exceso de velocidad ≈ 45 %** (causa dominante real), invasión de carril, imprudencia del peatón, ebriedad…
- **Mes** ← estacionalidad real; la temporada de lluvias (nov–mar) sesga clima/calzada adversos.
- **Consecuencia** ← distribución real (Fatal 3 % / No fatal / Solo daños) → determina la etiqueta.

> **Transparencia.** Los registros `anclado_inei_2015` **no son expedientes policiales individuales**;
> son muestras cuya **distribución estadística** proviene de datos oficiales reales del INEI. La
> procedencia y las citas están en `datos_reales/FUENTES.md`. El campo `fuente_origen` permite
> filtrar, entrenar o evaluar por separado cada subconjunto.
