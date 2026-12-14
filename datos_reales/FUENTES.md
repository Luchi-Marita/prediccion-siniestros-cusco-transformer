# Datos reales de siniestralidad vial — Cusco

Recopilación de datos **reales y verificables** sobre siniestros viales en Cusco, con su
procedencia. Este directorio NO reemplaza al generador sintético (`src/dataset_cusco.py`):
lo **ancla a cifras reales** y documenta las fuentes. Ver la nota final sobre cómo se integra.

> **Advertencia de integridad.** Solo se registran cifras que se pudieron **leer en su fuente
> original y citar**. Los datos que no se pudieron verificar NO se incluyen como dato (se listan
> abajo como "pistas por extraer"). No hay registros inventados.

## 1. Qué hay realmente disponible (y qué no)

- **No existe** un dataset público granular de Cusco (accidente por accidente, georreferenciado,
  con clima y flujo por hora). Eso es lo que el modelo idealmente necesitaría.
- Lo público es **agregado, disperso y a menudo declarativo**: totales en notas de prensa citando
  a la PNP, boletines trimestrales del INEI (PDF, tablas por departamento) y tesis universitarias.
- Muchas cifras son **parciales** ("en lo que va del año") o **sin fecha de corte** clara.

## 2. Registros verificados (ver `siniestros_cusco_reales.csv`)

| id | ámbito | periodo | accidentes | fallecidos | heridos | fuente |
|----|--------|---------|-----------:|-----------:|--------:|--------|
| R-001 | Región Cusco | 2022 ene–ago (parcial) | 106 | 124 | 70+ | PNP Región Policial Cusco vía Andina (22/08/2022) |
| R-002 | Vía Expresa Cusco (6.8 km) | ~2024–2025 | 16 | — | — | PNP Macro Región Policial Cusco vía Diario Correo (09/01/2025) |
| R-003 | **Departamento de Cusco** | **2015 (anual, oficial)** | **4 994** | 156 fatales\* | 2 704 no fatales\* | **INEI** (anexo02, cuadros 1/4/7/8/9) |
| R-004 | Departamento de Cusco | 2023 jul–set | — | **85 fallecidos** | — | INEI, boletín criminalidad (jul–set 2023) |
| R-005 | Departamento de Cusco | 2023 oct–dic | — | — | **801 heridos** | INEI, boletín criminalidad (oct–dic 2023) |

\* En R-003 "156 fatales" y "2 704 no fatales" son **accidentes** según su consecuencia, **no** número de fallecidos.

> **Sobre R-004 y R-005:** proceden de los boletines oficiales del INEI, pero el CDN de gob.pe
> **bloquea la descarga automática (HTTP 403)**, así que las cifras vienen del **motor de búsqueda
> leyendo esos boletines**, no de una lectura directa propia. Patrón real y consistente 2022–2023:
> **Cusco encabeza el país en porcentaje de atropellos** (22–29 % de sus accidentes). Para dejarlas
> como "verificadas" conviene abrir los PDF manualmente y confirmar la fila de Cusco.

**R-003 es la mejor fuente: dato oficial anual con desgloses completos** (ver `inei_cusco_2015.csv`):
- **Por hora** (señal temporal real): 08–14h: 371; **14:01–20:00: 3 104**; 20:01–02h: 224; 02:01–08h: 862 → el 67 % se concentra en la tarde.
- **Por causa:** exceso de velocidad 2 348, invasión de carril 922, imprudencia del peatón 618, ebriedad del conductor 567, impericia 141, factor climático 126.
- **Por mes** (estacionalidad) y **por tipo** (choque 1 182, atropello 1 124, despiste y volcadura 517).
- *Nota:* los valores se leyeron del `.xls` oficial del INEI y se redondearon al entero.

Desglose de causas R-001 (declaración PNP): 26 exceso de velocidad, 20 imprudencia del conductor,
12 imprudencia del peatón, 7 peatón ebrio, 6 chofer ebrio, 12 impericia, 13 en investigación.

Fuentes (enlaces):
- **INEI — Accidentes de tránsito por departamento 2015:** https://www.inei.gob.pe/media/MenuRecursivo/publicaciones_digitales/Est/Lib1461/anexo02.htm
- Andina (22/08/2022): https://andina.pe/agencia/noticia-cusco-registra-124-fallecidos-accidentes-transito-ocurridos-lo-va-del-ano-906728.aspx
- Diario Correo (09/01/2025): https://diariocorreo.pe/edicion/cusco/de-16-accidentes-en-la-via-expresa-de-cusco-14-fueron-por-imprudencia-de-los-conductores-peru-noticia/

## 3. Puntos negros / tramos reales (ver `puntos_negros_cusco.csv`)

- **Verificado:** Vía Expresa de Cusco (racha de 16 accidentes; distritos Cusco/Wanchaq/San Sebastián/San Jerónimo).
- **Por extraer** (tesis con tramos concretos de concentración de accidentes en la Vía de Evitamiento):
  UPEU, UANDINA y U. de Chile (repositorios académicos).

## 4. Descartado por no poder verificarse

- **Peru21 — "837 accidentes / Observatorio Nacional de Seguridad Vial, Cusco":** el sitio
  devuelve **HTTP 403** y no se pudo leer. **No se usa** esa cifra hasta confirmarla en la fuente.

## 5. Pistas por extraer y estado de los intentos

- ✅ **INEI 2015 por departamento** — EXTRAÍDO (ver R-003 e `inei_cusco_2015.csv`).
- ⏳ **INEI — Boletines de Seguridad Ciudadana / Censo de Comisarías ediciones más recientes**
  (2016, 2023–2024): tablas por departamento; actualizarían el 2015 con años recientes.
- ❌ **Congreso — Carpeta Geográfica Cusco 2024** (`dic-24-car-geo-cusco.pdf`): devolvió **HTTP 404**;
  habría que ubicar la URL vigente en el portal del Congreso.
- ❌ **Tesis UANDINA (Vía de Evitamiento)**: el PDF **supera 10 MB** y el lector automático no lo
  abre. Pendiente: descargarla manualmente y pasar la sección de resultados (tramos con kilometraje).
- ❌ **Tesis UPEU (Vía de Evitamiento, tramos TCA):** el PDF también **supera 10 MB**; no legible por fetch.
- ⏳ **Defensoría del Pueblo — Reporte Defensorial de accidentes de tránsito N°01 (abril 2023):**
  https://www.defensoria.gob.pe/wp-content/uploads/2023/04/Reporte-Defensorial-de-accidentes-de-transito-N01-Abril-2023.pdf — por leer.
- ⏳ **MTC / ONSV** (Observatorio Nacional de Seguridad Vial): portal oficial para totales por región.

### Techo de la recolección automática
Las fuentes de mayor detalle restantes (tesis UANDINA y UPEU de la Vía de Evitamiento, con tramos y
kilometraje) **pesan más de 10 MB** y el lector automático no las abre; varios PDF del INEI en el CDN
de gob.pe **responden 403** al fetch. Para seguir ampliando con esos documentos hace falta
**descargarlos manualmente** y pegar la sección de resultados, o leerlos con herramientas locales.
- ⏳ **Contexto nacional (por verificar en fuente MTC directa):** Perú 2023 ~87 000 accidentes,
  3 316 fallecidos, 58 000 lesionados (citado en prensa; confirmar en MTC).
- ❌ **Peru21 (≈837 accidentes Cusco):** sitio bloquea el acceso (HTTP 403); **no verificado, descartado**.

## 6. Cómo se integra con el modelo

Estos datos reales son **agregados/dispersos**, no series por hora con clima y flujo, así que NO
son un reemplazo directo del conjunto de entrenamiento. Su uso correcto:

1. **Anclaje:** sustituir las cifras inventadas de `ESTADISTICAS_OFICIALES_CUSCO` y los
   `factor_riesgo_base` de los sectores por valores derivados de estas fuentes reales, citándolas.
2. **Validación/contexto:** usar los puntos negros reales para contrastar qué sectores marca el
   modelo como críticos.
3. **Capa de incidentes real y creciente:** `siniestros_cusco_reales.csv` se amplía incidente a
   incidente conforme se recolectan y verifican más fuentes.

El generador sintético sigue produciendo las secuencias para entrenar, pero ahora **calibrado y
documentado contra datos reales**, lo que debe declararse explícitamente en el informe.
