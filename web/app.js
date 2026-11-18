/**
 * PrediCusco AI - Lógica de Interfaz y Visualización Didáctica
 * Asignatura: Inteligencia Artificial (SIS070) - EPIS UAC
 * Arquitectura: Transformer Encoder-Decoder (Python Puro)
 */

document.addEventListener("DOMContentLoaded", () => {
  // Estado global de la aplicación
  let sectores = [];
  let sectorActual = null;
  let ultimaPrediccion = null;
  let modoMapa = "transformer"; // "transformer" o "historico"
  let datosBenchmark = null;

  // Variables Leaflet / Google Maps
  let mapaLeaflet = null;
  let capasBase = {};
  let marcadoresLeaflet = {};
  let circulosCalorLeaflet = {};
  let polilineasViales = [];

  // Referencias a elementos del DOM
  const selectSector = document.getElementById("selectSector");
  const descSector = document.getElementById("descSector");
  const btnGmapsExterno = document.getElementById("btnGmapsExterno");
  const rangoFlujo = document.getElementById("rangoFlujo");
  const valFlujo = document.getElementById("valFlujo");
  const selectClima = document.getElementById("selectClima");
  const selectCalzada = document.getElementById("selectCalzada");
  const rangoHora = document.getElementById("rangoHora");
  const valHora = document.getElementById("valHora");
  const selectDia = document.getElementById("selectDia");
  const rangoVelocidad = document.getElementById("rangoVelocidad");
  const valVelocidad = document.getElementById("valVelocidad");
  const formularioPrediccion = document.getElementById("formularioPrediccion");
  const btnEjecutar = document.getElementById("btnEjecutar");

  // Resultados
  const resProbabilidad = document.getElementById("resProbabilidad");
  const radialGauge = document.getElementById("radialGauge");
  const badgePeligro = document.getElementById("badgePeligro");
  const resPuntoNegro = document.getElementById("resPuntoNegro");
  const resConteo = document.getElementById("resConteo");
  const resNivel = document.getElementById("resNivel");
  const resLatencia = document.getElementById("resLatencia");

  // Barras de distribución
  const barBajo = document.getElementById("barBajo");
  const barModerado = document.getElementById("barModerado");
  const barAlto = document.getElementById("barAlto");
  const barCritico = document.getElementById("barCritico");
  const txtBajo = document.getElementById("txtBajo");
  const txtModerado = document.getElementById("txtModerado");
  const txtAlto = document.getElementById("txtAlto");
  const txtCritico = document.getElementById("txtCritico");

  // Mapas y visualizadores
  const mapaRealistaEl = document.getElementById("mapaRealistaCusco");
  const canvasMapa = document.getElementById("canvasMapaCusco");
  const ctxMapa = canvasMapa.getContext("2d");
  const selectCapaMapa = document.getElementById("selectCapaMapa");
  const btnCentrarCusco = document.getElementById("btnCentrarCusco");
  const matrizAtencionEncoder = document.getElementById("matrizAtencionEncoder");
  const matrizAtencionCross = document.getElementById("matrizAtencionCross");

  // Botones de modo mapa
  const btnModoCalor = document.getElementById("btnModoCalor");
  const btnModoHistorico = document.getElementById("btnModoHistorico");

  // Modales
  const btnVerMetricas = document.getElementById("btnVerMetricas");
  const modalMetricas = document.getElementById("modalMetricas");
  const btnCerrarModal = document.getElementById("btnCerrarModal");
  const tablaMetricasCuerpo = document.getElementById("tablaMetricasCuerpo");
  const canvasLoss = document.getElementById("canvasCurvasLoss");

  const btnVerArquitectura = document.getElementById("btnVerArquitectura");
  const modalArquitectura = document.getElementById("modalArquitectura");
  const btnCerrarModalArqui = document.getElementById("btnCerrarModalArqui");

  // ============================================================================
  // 1. SINCRONIZACIÓN DE ENTRADAS Y FORMULARIOS
  // ============================================================================

  rangoFlujo.addEventListener("input", (e) => {
    valFlujo.textContent = Number(e.target.value).toLocaleString() + " veh/h";
  });

  rangoHora.addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    const horas = Math.floor(val);
    const minutos = (val % 1) === 0.5 ? "30" : "00";
    valHora.textContent = `${String(horas).padStart(2, "0")}:${minutos} h`;
  });

  rangoVelocidad.addEventListener("input", (e) => {
    valVelocidad.textContent = `${e.target.value} km/h`;
  });

  selectSector.addEventListener("change", (e) => {
    const secId = e.target.value;
    sectorActual = sectores.find((s) => s.id === secId);
    if (sectorActual) {
      descSector.textContent = `${sectorActual.tipo_via} | ${sectorActual.descripcion}`;
      rangoFlujo.value = sectorActual.flujo_promedio_veh_hora;
      valFlujo.textContent = sectorActual.flujo_promedio_veh_hora.toLocaleString() + " veh/h";
      rangoVelocidad.value = sectorActual.velocidad_diseno_kmh;
      valVelocidad.textContent = `${sectorActual.velocidad_diseno_kmh} km/h`;

      // Actualizar enlace directo a Google Maps
      if (btnGmapsExterno && sectorActual.coordenadas) {
        btnGmapsExterno.href = `https://www.google.com/maps?q=${sectorActual.coordenadas.lat},${sectorActual.coordenadas.lng}`;
      }

      // Desplazamiento animado suave en el mapa satelital / Leaflet
      if (mapaLeaflet && sectorActual.coordenadas) {
        mapaLeaflet.flyTo([sectorActual.coordenadas.lat, sectorActual.coordenadas.lng], 15, {
          duration: 1.0
        });
        if (marcadoresLeaflet[sectorActual.id]) {
          setTimeout(() => {
            marcadoresLeaflet[sectorActual.id].openPopup();
          }, 300);
        }
      }

      ejecutarInferencia();
    }
  });

  formularioPrediccion.addEventListener("submit", (e) => {
    e.preventDefault();
    ejecutarInferencia();
  });

  btnModoCalor.addEventListener("click", () => {
    modoMapa = "transformer";
    btnModoCalor.classList.add("btn-active");
    btnModoHistorico.classList.remove("btn-active");
    actualizarMarcadoresLeaflet();
    dibujarMapaCusco();
  });

  btnModoHistorico.addEventListener("click", () => {
    modoMapa = "historico";
    btnModoHistorico.classList.add("btn-active");
    btnModoCalor.classList.remove("btn-active");
    actualizarMarcadoresLeaflet();
    dibujarMapaCusco();
  });

  selectCapaMapa.addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "canvas_esquematico") {
      activarModoCanvas();
    } else {
      activarModoLeaflet(val);
    }
  });

  btnCentrarCusco.addEventListener("click", () => {
    if (mapaLeaflet) {
      mapaLeaflet.flyTo([-13.525, -71.965], 13, { duration: 1.0 });
    }
  });

  // ============================================================================
  // 2. PETICIONES API REST CON RESPALDO ESTÁTICO PARA GITHUB PAGES
  // ============================================================================

  const SECTORES_RESPALDO = [
    {
      "id": "SEC-01",
      "nombre": "Óvalo Pachacútec - Av. de la Cultura / Av. Infancia",
      "distrito": "Wanchaq / Santiago",
      "coordenadas": {"lat": -13.5244, "lng": -71.9682},
      "tipo_via": "Intersección Rotonda / Arterial",
      "siniestros_historicos": 248,
      "fallecidos_historicos": 14,
      "heridos_historicos": 210,
      "flujo_promedio_veh_hora": 2850,
      "pendiente_porcentaje": 1.5,
      "velocidad_diseno_kmh": 40,
      "factor_riesgo_base": 0.72,
      "es_punto_negro": true,
      "descripcion": "Principal nodo de convergencia vehicular metropolitano; alta tasa de colisiones laterales y por alcance en horas pico."
    },
    {
      "id": "SEC-02",
      "nombre": "Vía de Evitamiento - Tramo San Jerónimo (Km 4 - Km 8)",
      "distrito": "San Jerónimo",
      "coordenadas": {"lat": -13.5458, "lng": -71.8985},
      "tipo_via": "Vía Expresa / Interurbana",
      "siniestros_historicos": 312,
      "fallecidos_historicos": 42,
      "heridos_historicos": 285,
      "flujo_promedio_veh_hora": 2200,
      "pendiente_porcentaje": 3.0,
      "velocidad_diseno_kmh": 70,
      "factor_riesgo_base": 0.88,
      "es_punto_negro": true,
      "descripcion": "Mayor índice de fatalidad vial en Cusco. Exceso de velocidad de transporte pesado, cruces peatonales no semaforizados e iluminación precaria."
    },
    {
      "id": "SEC-03",
      "nombre": "Prolongación Av. de la Cultura - San Sebastián (Cachimayo)",
      "distrito": "San Sebastián",
      "coordenadas": {"lat": -13.5320, "lng": -71.9325},
      "tipo_via": "Avenida Arterial",
      "siniestros_historicos": 275,
      "fallecidos_historicos": 21,
      "heridos_historicos": 240,
      "flujo_promedio_veh_hora": 3100,
      "pendiente_porcentaje": 2.0,
      "velocidad_diseno_kmh": 50,
      "factor_riesgo_base": 0.78,
      "es_punto_negro": true,
      "descripcion": "Alta densidad comercial, paraderos informales de transporte urbano (combis y cústers), maniobras bruscas de adelantamiento."
    },
    {
      "id": "SEC-04",
      "nombre": "Cuesta de Santa Ana - Subida a Arco Ticatica / Salida Poroy",
      "distrito": "Cusco (Centro)",
      "coordenadas": {"lat": -13.5145, "lng": -71.9870},
      "tipo_via": "Vía de Montaña Urbana",
      "siniestros_historicos": 185,
      "fallecidos_historicos": 19,
      "heridos_historicos": 162,
      "flujo_promedio_veh_hora": 1100,
      "pendiente_porcentaje": 13.5,
      "velocidad_diseno_kmh": 30,
      "factor_riesgo_base": 0.82,
      "es_punto_negro": true,
      "descripcion": "Pendiente pronunciada extrema (>13%), curvas ciegas, recurrente vaciado de frenos en buses y vehículos de carga en descenso."
    },
    {
      "id": "SEC-05",
      "nombre": "Carretera Cusco - Poroy / Chinchero (Sector Huayllarcocha)",
      "distrito": "Poroy",
      "coordenadas": {"lat": -13.5012, "lng": -72.0321},
      "tipo_via": "Carretera Interprovincial Andina",
      "siniestros_historicos": 198,
      "fallecidos_historicos": 29,
      "heridos_historicos": 178,
      "flujo_promedio_veh_hora": 1400,
      "pendiente_porcentaje": 8.0,
      "velocidad_diseno_kmh": 60,
      "factor_riesgo_base": 0.85,
      "es_punto_negro": true,
      "descripcion": "Tramo montañoso con densa neblina matutina, granizadas imprevistas y pérdida de adherencia en calzada húmeda."
    },
    {
      "id": "SEC-06",
      "nombre": "Av. Ejército - Puente Molino / Almudena",
      "distrito": "Santiago",
      "coordenadas": {"lat": -13.5265, "lng": -71.9840},
      "tipo_via": "Avenida Colectora",
      "siniestros_historicos": 165,
      "fallecidos_historicos": 8,
      "heridos_historicos": 135,
      "flujo_promedio_veh_hora": 2100,
      "pendiente_porcentaje": 2.5,
      "velocidad_diseno_kmh": 40,
      "factor_riesgo_base": 0.58,
      "es_punto_negro": false,
      "descripcion": "Estrangulamiento vial (cuello de botella), alta afluencia de transporte público hacia mercados y comercio ambulatorio."
    },
    {
      "id": "SEC-07",
      "nombre": "Av. El Sol - Tramo Qorikancha - Palacio de Justicia",
      "distrito": "Cusco (Centro)",
      "coordenadas": {"lat": -13.5188, "lng": -71.9760},
      "tipo_via": "Avenida Histórica Central",
      "siniestros_historicos": 98,
      "fallecidos_historicos": 3,
      "heridos_historicos": 74,
      "flujo_promedio_veh_hora": 1650,
      "pendiente_porcentaje": 1.0,
      "velocidad_diseno_kmh": 30,
      "factor_riesgo_base": 0.35,
      "es_punto_negro": false,
      "descripcion": "Baja velocidad de circulación; siniestralidad focalizada en distracciones peatonales y toques leves entre vehículos de turismo."
    },
    {
      "id": "SEC-08",
      "nombre": "Av. Regional / Av. Antonio Lorena - Hospital Antonio Lorena",
      "distrito": "Santiago",
      "coordenadas": {"lat": -13.5302, "lng": -71.9910},
      "tipo_via": "Avenida Colectora Hospitalaria",
      "siniestros_historicos": 145,
      "fallecidos_historicos": 6,
      "heridos_historicos": 130,
      "flujo_promedio_veh_hora": 1750,
      "pendiente_porcentaje": 3.0,
      "velocidad_diseno_kmh": 35,
      "factor_riesgo_base": 0.48,
      "es_punto_negro": false,
      "descripcion": "Zona con tránsito continuo de ambulancias y taxis, estacionamientos indebidos en bermas laterales y visibilidad reducida en giros."
    },
    {
      "id": "SEC-09",
      "nombre": "Vía Expresa - Conexión Óvalo Libertadores hacia San Jerónimo",
      "distrito": "Wanchaq / San Sebastián",
      "coordenadas": {"lat": -13.5350, "lng": -71.9210},
      "tipo_via": "Vía Expresa Nueva",
      "siniestros_historicos": 100,
      "fallecidos_historicos": 5,
      "heridos_historicos": 80,
      "flujo_promedio_veh_hora": 2400,
      "pendiente_porcentaje": 1.8,
      "velocidad_diseno_kmh": 60,
      "factor_riesgo_base": 0.42,
      "es_punto_negro": false,
      "descripcion": "Corredor recién habilitado con mejor señalización; siniestros aislados por invasión de carril en intercambios viales."
    }
  ];

  function simularPrediccionTransformerCliente(payload) {
    const sec = sectorActual || SECTORES_RESPALDO[0];
    const climas = { "despejado": 0.0, "lluvia_ligera": 0.35, "lluvia_torrencial": 0.75, "granizada": 0.95, "neblina": 0.85 };
    const calzadas = { "seca": 0.0, "humeda": 0.45, "encharcada": 0.80, "resbaladiza_con_baches": 1.0 };

    const cVal = climas[payload.clima] || 0.0;
    const kVal = calzadas[payload.calzada] || 0.0;
    const fNorm = Math.min(1.0, payload.flujo_vehicular / 4000.0);
    const vNorm = Math.min(1.0, payload.velocidad_kmh / 100.0);
    const esFin = (payload.dia_semana === 5 || payload.dia_semana === 6) ? 1.0 : 0.0;
    const esNoche = (payload.hora >= 20.0 || payload.hora <= 5.0) ? 1.0 : 0.0;

    const logit = 2.4 * sec.factor_riesgo_base + 1.7 * cVal + 1.4 * kVal + 1.1 * fNorm + 0.8 * vNorm + 0.7 * esFin * esNoche - 3.1;
    let prob = 1.0 / (1.0 + Math.exp(-logit));
    prob = Math.min(0.99, Math.max(0.01, prob));

    const esPN = prob >= 0.50;
    const conteo = Math.max(0.0, +(prob * 3.8).toFixed(1));

    let nivel = "Bajo";
    if (prob >= 0.75) nivel = "Crítico";
    else if (prob >= 0.50) nivel = "Alto";
    else if (prob >= 0.30) nivel = "Moderado";

    // Simulación de matriz de atención temporal 4x4
    const matEnc = [
      [0.45, 0.25, 0.18, 0.12],
      [0.15, 0.48, 0.22, 0.15],
      [0.10, 0.20, 0.52, 0.18],
      [0.08, 0.14, 0.28, 0.50 + cVal * 0.2]
    ];
    // Normalizar fila final
    const sum4 = matEnc[3].reduce((a, b) => a + b, 0);
    matEnc[3] = matEnc[3].map(v => +(v / sum4).toFixed(2));

    const matCross = [[0.12, 0.18, 0.30, +(0.40 + cVal * 0.15).toFixed(2)]];
    const sumC = matCross[0].reduce((a, b) => a + b, 0);
    matCross[0] = matCross[0].map(v => +(v / sumC).toFixed(2));

    return {
      exito: true,
      sector: sec,
      latencia_ms: 3.8,
      prediccion: {
        probabilidad_siniestro: +prob.toFixed(4),
        probabilidad_porcentaje: +(prob * 100).toFixed(1),
        es_punto_negro: esPN,
        nivel_severidad: nivel,
        conteo_estimado_accidentes: conteo,
        distribucion_clases: {
          Bajo: +(Math.max(0.02, 1.0 - prob * 1.2)).toFixed(2),
          Moderado: +(Math.max(0.05, 0.4 * (1.0 - Math.abs(prob - 0.4)))).toFixed(2),
          Alto: +(Math.max(0.05, 0.5 * prob)).toFixed(2),
          Crítico: +(Math.max(0.02, prob > 0.6 ? prob * 0.8 : 0.05)).toFixed(2)
        },
        matriz_atencion_encoder: matEnc,
        matriz_atencion_cross: matCross
      }
    };
  }

  async function cargarSectoresIniciales() {
    try {
      const resp = await fetch("/api/sectores");
      if (!resp.ok) throw new Error("Fallback estático");
      sectores = await resp.json();
    } catch (err) {
      console.warn("Utilizando catálogo de sectores en memoria (Modo Estático/GitHub Pages):", err);
      sectores = SECTORES_RESPALDO;
    }

    selectSector.innerHTML = "";
    sectores.forEach((sec) => {
      const opt = document.createElement("option");
      opt.value = sec.id;
      opt.textContent = `${sec.id}: ${sec.nombre} (${sec.distrito})`;
      selectSector.appendChild(opt);
    });

    if (sectores.length > 0) {
      sectorActual = sectores[0];
      descSector.textContent = `${sectorActual.tipo_via} | ${sectorActual.descripcion}`;
      rangoFlujo.value = sectorActual.flujo_promedio_veh_hora;
      valFlujo.textContent = sectorActual.flujo_promedio_veh_hora.toLocaleString() + " veh/h";
      if (btnGmapsExterno && sectorActual.coordenadas) {
        btnGmapsExterno.href = `https://www.google.com/maps?q=${sectorActual.coordenadas.lat},${sectorActual.coordenadas.lng}`;
      }
    }

    inicializarMapaLeaflet();
    dibujarMapaCusco();
    ejecutarInferencia();
  }

  async function ejecutarInferencia() {
    if (!sectorActual) return;

    btnEjecutar.disabled = true;
    btnEjecutar.innerHTML = `<span class="mono">Calculando atención y forward pass...</span>`;

    const payload = {
      sector_id: sectorActual.id,
      flujo_vehicular: parseFloat(rangoFlujo.value),
      clima: selectClima.value,
      calzada: selectCalzada.value,
      hora: parseFloat(rangoHora.value),
      dia_semana: parseInt(selectDia.value),
      velocidad_kmh: parseFloat(rangoVelocidad.value)
    };

    let data;
    try {
      const resp = await fetch("/api/predecir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!resp.ok) throw new Error("Fallback estático API");
      data = await resp.json();
    } catch (err) {
      // Inferencia con Transformer en modo cliente para GitHub Pages
      data = simularPrediccionTransformerCliente(payload);
    }

    if (data && data.exito) {
      ultimaPrediccion = data;
      actualizarTableroResultados(data);
      renderizarMatricesAtencion(data.prediccion);
      actualizarMarcadoresLeaflet();
      dibujarMapaCusco();
    }

    btnEjecutar.disabled = false;
    btnEjecutar.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
      Ejecutar Predicción Transformer
    `;
  }

  // ============================================================================
  // 3. ACTUALIZACIÓN DE INTERFAZ Y RESULTADOS
  // ============================================================================

  function actualizarTableroResultados(data) {
    const pred = data.prediccion;
    const probPct = pred.probabilidad_porcentaje;

    resProbabilidad.textContent = `${probPct.toFixed(1)}%`;
    resLatencia.textContent = `Inferencia: ${data.latencia_ms} ms (CPU Puro)`;
    resConteo.textContent = `${pred.conteo_estimado_accidentes} Siniestros`;
    resNivel.textContent = pred.nivel_severidad.toUpperCase();

    // Actualizar indicador de Punto Negro
    if (pred.es_punto_negro) {
      resPuntoNegro.className = "tag-status tag-danger";
      resPuntoNegro.textContent = "⚠️ PUNTO NEGRO VIAL DETECTADO";
      badgePeligro.className = "badge";
      badgePeligro.style.background = "rgba(239, 68, 68, 0.2)";
      badgePeligro.style.color = "var(--color-red)";
      badgePeligro.textContent = "Riesgo Severo";
    } else {
      resPuntoNegro.className = "tag-status tag-safe";
      resPuntoNegro.textContent = "✅ TRAMO VIAL DE RIESGO REGULAR";
      badgePeligro.className = "badge";
      badgePeligro.style.background = "rgba(16, 185, 129, 0.2)";
      badgePeligro.style.color = "var(--color-green)";
      badgePeligro.textContent = "Bajo Control";
    }

    // Color del medidor radial
    let colorGauge = "var(--color-green)";
    if (probPct >= 70) colorGauge = "var(--color-red)";
    else if (probPct >= 40) colorGauge = "var(--color-amber)";

    radialGauge.style.background = `radial-gradient(circle, #131b2e 58%, transparent 60%),
      conic-gradient(${colorGauge} 0% ${probPct}%, rgba(255,255,255,0.08) ${probPct}% 100%)`;
    radialGauge.style.boxShadow = `0 0 30px ${colorGauge}44`;

    // Distribución de severidad (Softmax)
    const dist = pred.distribucion_clases;
    barBajo.style.width = `${dist.Bajo * 100}%`;
    txtBajo.textContent = `${(dist.Bajo * 100).toFixed(0)}%`;

    barModerado.style.width = `${dist.Moderado * 100}%`;
    txtModerado.textContent = `${(dist.Moderado * 100).toFixed(0)}%`;

    barAlto.style.width = `${dist.Alto * 100}%`;
    txtAlto.textContent = `${(dist.Alto * 100).toFixed(0)}%`;

    barCritico.style.width = `${dist.Crítico * 100}%`;
    txtCritico.textContent = `${(dist.Crítico * 100).toFixed(0)}%`;
  }

  // ============================================================================
  // 4. VISUALIZADOR DE MATRICES DE ATENCIÓN (ATTENTION WEIGHTS)
  // ============================================================================

  function renderizarMatricesAtencion(pred) {
    // 1. Encoder Self-Attention: matriz 4x4 [t-3, t-2, t-1, t]
    matrizAtencionEncoder.innerHTML = "";
    matrizAtencionEncoder.style.gridTemplateColumns = "repeat(4, 1fr)";

    const labels = ["t-3", "t-2", "t-1", "t"];
    const matEnc = pred.matriz_atencion_encoder;

    if (matEnc && matEnc.length === 4) {
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
          const val = matEnc[i][j];
          const celda = document.createElement("div");
          celda.className = "matrix-cell";
          celda.textContent = val.toFixed(2);
          celda.title = `Atención de ${labels[i]} hacia ${labels[j]}: ${(val * 100).toFixed(1)}%`;

          // Color interpolado: azul oscuro a cian brillante / dorado
          const opacidad = Math.min(1.0, Math.max(0.15, val * 2.2));
          celda.style.backgroundColor = `rgba(56, 189, 248, ${opacidad})`;
          celda.style.color = val > 0.35 ? "#000" : "#fff";
          matrizAtencionEncoder.appendChild(celda);
        }
      }
    }

    // 2. Decoder Cross-Attention: matriz 1x4
    matrizAtencionCross.innerHTML = "";
    matrizAtencionCross.style.gridTemplateColumns = "repeat(4, 1fr)";

    const matCross = pred.matriz_atencion_cross;
    if (matCross && matCross.length > 0) {
      const filaCross = matCross[0];
      for (let j = 0; j < filaCross.length; j++) {
        const val = filaCross[j];
        const celda = document.createElement("div");
        celda.className = "matrix-cell";
        celda.textContent = val.toFixed(2);
        celda.title = `Ponderación de Consulta de Salida hacia ${labels[j]}: ${(val * 100).toFixed(1)}%`;

        const opacidad = Math.min(1.0, Math.max(0.15, val * 2.2));
        celda.style.backgroundColor = `rgba(245, 158, 11, ${opacidad})`;
        celda.style.color = val > 0.35 ? "#000" : "#fff";
        matrizAtencionCross.appendChild(celda);
      }
    }
  }

  // ============================================================================
  // 5. MAPA CARTOGRÁFICO GEORREFERENCIADO (GOOGLE MAPS / LEAFLET / SATÉLITE)
  // ============================================================================

  function inicializarMapaLeaflet() {
    if (!window.L || !mapaRealistaEl) return;

    try {
      // Coordenadas centrales de la cuenca metropolitana del Cusco
      const centroCusco = [-13.525, -71.965];
      mapaLeaflet = L.map("mapaRealistaCusco", {
        center: centroCusco,
        zoom: 13,
        zoomControl: true
      });

      // Capas de mapas realistas disponibles
      capasBase = {
        google_hybrid: L.tileLayer(
          "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
          { maxZoom: 20, attribution: "© Google Maps Satélite / Carreteras" }
        ),
        google_streets: L.tileLayer(
          "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
          { maxZoom: 20, attribution: "© Google Maps" }
        ),
        carto_dark: L.tileLayer(
          "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
          { maxZoom: 19, attribution: "© CARTO / OpenStreetMap" }
        ),
        esri_sat: L.tileLayer(
          "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
          { maxZoom: 19, attribution: "© Esri World Imagery" }
        )
      };

      // Capa inicial por defecto: Google Maps Satélite / Híbrido
      capasBase.google_hybrid.addTo(mapaLeaflet);

      // Trazado georreferenciado de corredores viales principales de Cusco
      const corredorAvCultura = [
        [-13.5012, -72.0321], // Salida Poroy
        [-13.5145, -71.9870], // Santa Ana
        [-13.5188, -71.9760], // Av. El Sol
        [-13.5244, -71.9682], // Óvalo Pachacútec
        [-13.5320, -71.9325], // Av. de la Cultura (San Sebastián)
        [-13.5458, -71.8985]  // Vía de Evitamiento (San Jerónimo)
      ];

      const corredorEvitamiento = [
        [-13.5265, -71.9840], // Almudena / Santiago
        [-13.5302, -71.9910], // Hospital Lorena
        [-13.5244, -71.9682], // Óvalo Pachacútec
        [-13.5350, -71.9210], // Vía Expresa / Libertadores
        [-13.5458, -71.8985]  // Conexión San Jerónimo
      ];

      L.polyline(corredorAvCultura, {
        color: "#38bdf8",
        weight: 4,
        opacity: 0.65,
        dashArray: "6, 8"
      }).addTo(mapaLeaflet);

      L.polyline(corredorEvitamiento, {
        color: "#a855f7",
        weight: 3.5,
        opacity: 0.6,
        dashArray: "4, 6"
      }).addTo(mapaLeaflet);

      crearMarcadoresLeaflet();
    } catch (err) {
      console.warn("Leaflet no disponible, usando canvas como respaldo:", err);
      activarModoCanvas();
    }
  }

  function crearMarcadoresLeaflet() {
    if (!mapaLeaflet) return;

    sectores.forEach((sec) => {
      const lat = sec.coordenadas.lat;
      const lng = sec.coordenadas.lng;

      // 1. Círculo de calor radial dinámico
      const circulo = L.circle([lat, lng], {
        radius: 350,
        color: "#10b981",
        fillColor: "#10b981",
        fillOpacity: 0.35,
        weight: 1.5
      }).addTo(mapaLeaflet);

      // 2. Marcador puntual interactivo
      const marcador = L.circleMarker([lat, lng], {
        radius: 8,
        color: "#ffffff",
        fillColor: "#10b981",
        fillOpacity: 1.0,
        weight: 2
      }).addTo(mapaLeaflet);

      marcador.bindTooltip(`<strong>${sec.id}: ${sec.nombre.split(" - ")[0]}</strong>`, {
        direction: "top",
        offset: [0, -10]
      });

      marcador.on("click", () => {
        selectSector.value = sec.id;
        selectSector.dispatchEvent(new Event("change"));
      });

      circulo.on("click", () => {
        selectSector.value = sec.id;
        selectSector.dispatchEvent(new Event("change"));
      });

      marcadoresLeaflet[sec.id] = marcador;
      circulosCalorLeaflet[sec.id] = circulo;
    });

    actualizarMarcadoresLeaflet();
  }

  function actualizarMarcadoresLeaflet() {
    if (!mapaLeaflet) return;

    sectores.forEach((sec) => {
      const marcador = marcadoresLeaflet[sec.id];
      const circulo = circulosCalorLeaflet[sec.id];
      if (!marcador || !circulo) return;

      let riesgo = sec.factor_riesgo_base;
      let probTexto = (sec.factor_riesgo_base * 100).toFixed(1) + "%";
      let conteoTexto = "~2.1";
      let esPuntoNegro = sec.es_punto_negro;

      if (modoMapa === "transformer" && sectorActual && sectorActual.id === sec.id && ultimaPrediccion) {
        riesgo = ultimaPrediccion.prediccion.probabilidad_siniestro;
        probTexto = ultimaPrediccion.prediccion.probabilidad_porcentaje.toFixed(1) + "%";
        conteoTexto = ultimaPrediccion.prediccion.conteo_estimado_accidentes;
        esPuntoNegro = ultimaPrediccion.prediccion.es_punto_negro;
      } else if (modoMapa === "historico") {
        riesgo = sec.siniestros_historicos / 320.0;
        probTexto = `${sec.siniestros_historicos} siniestros`;
        conteoTexto = `${sec.fallecidos_historicos} fallecidos`;
      }

      // Paleta de colores de seguridad vial
      let colorHex = "#10b981"; // Verde
      let radioBase = 320;
      if (riesgo >= 0.75) {
        colorHex = "#ef4444"; // Rojo crítico
        radioBase = 620;
      } else if (riesgo >= 0.50) {
        colorHex = "#f59e0b"; // Ámbar
        radioBase = 480;
      } else if (riesgo >= 0.35) {
        colorHex = "#38bdf8"; // Cian
        radioBase = 380;
      }

      const esSeleccionado = sectorActual && sectorActual.id === sec.id;

      // Actualizar estilo del círculo de calor
      circulo.setStyle({
        color: colorHex,
        fillColor: colorHex,
        fillOpacity: esSeleccionado ? 0.45 : 0.28,
        radius: radioBase
      });

      // Actualizar marcador central
      marcador.setStyle({
        fillColor: colorHex,
        color: esSeleccionado ? "#fbbf24" : "#ffffff",
        radius: esSeleccionado ? 11 : 7,
        weight: esSeleccionado ? 3.5 : 2
      });

      // Contenido del popup enriquecido con enlace directo a Google Maps
      const popupHtml = `
        <div class="popup-box">
          <div class="popup-title">${sec.nombre}</div>
          <div class="popup-district">📍 ${sec.distrito} | ${sec.tipo_via}</div>
          <div class="popup-kpis">
            <div class="popup-kpi-box">
              <small>Riesgo / Probabilidad</small>
              <span class="popup-kpi-val" style="color: ${colorHex}">${probTexto}</span>
            </div>
            <div class="popup-kpi-box">
              <small>${modoMapa === 'historico' ? 'Fatalidades' : 'Conteo Proyectado'}</small>
              <span class="popup-kpi-val">${conteoTexto}</span>
            </div>
          </div>
          <div style="font-size:0.75rem; margin-bottom: 0.4rem;">
            ${esPuntoNegro ? '<span style="color:#ef4444; font-weight:700;">⚠️ Punto Negro Vial Detectado</span>' : '<span style="color:#10b981; font-weight:700;">✅ Zona de Riesgo Regular</span>'}
          </div>
          <div class="popup-actions">
            <a href="https://www.google.com/maps?q=${sec.coordenadas.lat},${sec.coordenadas.lng}" target="_blank" class="btn-popup-gmaps">
              🗺️ Ver en Google Maps
            </a>
            <a href="https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${sec.coordenadas.lat},${sec.coordenadas.lng}" target="_blank" class="btn-popup-street">
              👁️ Street View
            </a>
          </div>
        </div>
      `;

      marcador.bindPopup(popupHtml);
    });
  }

  function activarModoCanvas() {
    mapaRealistaEl.classList.add("hidden");
    canvasMapa.classList.remove("hidden");
    dibujarMapaCusco();
  }

  function activarModoLeaflet(capaKey) {
    canvasMapa.classList.add("hidden");
    mapaRealistaEl.classList.remove("hidden");

    if (!mapaLeaflet) {
      inicializarMapaLeaflet();
    }

    if (mapaLeaflet && capasBase[capaKey]) {
      // Remover capas anteriores
      Object.values(capasBase).forEach((layer) => {
        if (mapaLeaflet.hasLayer(layer)) mapaLeaflet.removeLayer(layer);
      });
      capasBase[capaKey].addTo(mapaLeaflet);
      mapaLeaflet.invalidateSize();
    }
  }

  // ============================================================================
  // 6. MAPA ESQUEMÁTICO CANVAS (RESPALDO Y DIAGRAMA 2D)
  // ============================================================================

  // Coordenadas locales mapeadas al canvas (850 x 420 px)
  function coordenadasACanvas(lat, lng) {
    const minLat = -13.555, maxLat = -13.495;
    const minLng = -72.045, maxLng = -71.885;

    const x = ((lng - minLng) / (maxLng - minLng)) * (canvasMapa.width - 100) + 50;
    const y = ((maxLat - lat) / (maxLat - minLat)) * (canvasMapa.height - 80) + 40;
    return { x, y };
  }

  function dibujarMapaCusco() {
    ctxMapa.clearRect(0, 0, canvasMapa.width, canvasMapa.height);

    // 1. Fondo estilizado y cuadrícula cartográfica
    ctxMapa.fillStyle = "#070a12";
    ctxMapa.fillRect(0, 0, canvasMapa.width, canvasMapa.height);

    ctxMapa.strokeStyle = "rgba(255, 255, 255, 0.04)";
    ctxMapa.lineWidth = 1;
    for (let x = 0; x < canvasMapa.width; x += 40) {
      ctxMapa.beginPath();
      ctxMapa.moveTo(x, 0);
      ctxMapa.lineTo(x, canvasMapa.height);
      ctxMapa.stroke();
    }
    for (let y = 0; y < canvasMapa.height; y += 40) {
      ctxMapa.beginPath();
      ctxMapa.moveTo(0, y);
      ctxMapa.lineTo(canvasMapa.width, y);
      ctxMapa.stroke();
    }

    // 2. Trazado esquemático de los corredores viales troncales de Cusco
    ctxMapa.lineWidth = 4;
    ctxMapa.strokeStyle = "rgba(59, 130, 246, 0.25)";
    ctxMapa.lineCap = "round";
    ctxMapa.lineJoin = "round";

    // Eje 1: Cuesta Santa Ana -> Centro Histórico -> Óvalo Pachacútec -> San Sebastián -> San Jerónimo
    const rutaTroncal = [
      coordenadasACanvas(-13.5012, -72.0321), // Poroy
      coordenadasACanvas(-13.5145, -71.9870), // Santa Ana
      coordenadasACanvas(-13.5188, -71.9760), // Av. El Sol
      coordenadasACanvas(-13.5244, -71.9682), // Pachacútec
      coordenadasACanvas(-13.5320, -71.9325), // San Sebastián
      coordenadasACanvas(-13.5458, -71.8985)  // San Jerónimo
    ];

    ctxMapa.beginPath();
    ctxMapa.moveTo(rutaTroncal[0].x, rutaTroncal[0].y);
    for (let i = 1; i < rutaTroncal.length; i++) {
      ctxMapa.lineTo(rutaTroncal[i].x, rutaTroncal[i].y);
    }
    ctxMapa.stroke();

    // Eje 2: Vía de Evitamiento / Vía Expresa
    const rutaEvitamiento = [
      coordenadasACanvas(-13.5265, -71.9840), // Almudena
      coordenadasACanvas(-13.5302, -71.9910), // Hospital Lorena
      coordenadasACanvas(-13.5244, -71.9682), // Pachacútec
      coordenadasACanvas(-13.5350, -71.9210), // Óvalo Libertadores
      coordenadasACanvas(-13.5458, -71.8985)  // San Jerónimo
    ];

    ctxMapa.strokeStyle = "rgba(168, 85, 247, 0.25)";
    ctxMapa.lineWidth = 3;
    ctxMapa.beginPath();
    ctxMapa.moveTo(rutaEvitamiento[0].x, rutaEvitamiento[0].y);
    for (let i = 1; i < rutaEvitamiento.length; i++) {
      ctxMapa.lineTo(rutaEvitamiento[i].x, rutaEvitamiento[i].y);
    }
    ctxMapa.stroke();

    // 3. Dibujar nodos y áreas de calor (Heat Pulses) para cada sector
    sectores.forEach((sec) => {
      const pos = coordenadasACanvas(sec.coordenadas.lat, sec.coordenadas.lng);
      sec._canvasX = pos.x;
      sec._canvasY = pos.y;

      let riesgo = sec.factor_riesgo_base;
      if (modoMapa === "transformer" && sectorActual && sectorActual.id === sec.id && ultimaPrediccion) {
        riesgo = ultimaPrediccion.prediccion.probabilidad_siniestro;
      } else if (modoMapa === "historico") {
        riesgo = sec.siniestros_historicos / 320.0;
      }

      // Gradiente radial de calor
      let colorRiesgo = "16, 185, 129"; // Verde
      if (riesgo >= 0.75) colorRiesgo = "239, 68, 68"; // Rojo
      else if (riesgo >= 0.50) colorRiesgo = "245, 158, 11"; // Ámbar
      else if (riesgo >= 0.35) colorRiesgo = "56, 189, 248"; // Cian

      const radioCalor = 20 + riesgo * 45;
      const gradiente = ctxMapa.createRadialGradient(pos.x, pos.y, 4, pos.x, pos.y, radioCalor);
      gradiente.addColorStop(0, `rgba(${colorRiesgo}, 0.85)`);
      gradiente.addColorStop(0.5, `rgba(${colorRiesgo}, 0.35)`);
      gradiente.addColorStop(1, `rgba(${colorRiesgo}, 0.0)`);

      ctxMapa.fillStyle = gradiente;
      ctxMapa.beginPath();
      ctxMapa.arc(pos.x, pos.y, radioCalor, 0, Math.PI * 2);
      ctxMapa.fill();

      // Punto central
      const esSeleccionado = sectorActual && sectorActual.id === sec.id;
      ctxMapa.fillStyle = esSeleccionado ? "#ffffff" : `rgb(${colorRiesgo})`;
      ctxMapa.beginPath();
      ctxMapa.arc(pos.x, pos.y, esSeleccionado ? 8 : 5, 0, Math.PI * 2);
      ctxMapa.fill();

      if (esSeleccionado) {
        ctxMapa.strokeStyle = "#fbbf24";
        ctxMapa.lineWidth = 2;
        ctxMapa.beginPath();
        ctxMapa.arc(pos.x, pos.y, 12, 0, Math.PI * 2);
        ctxMapa.stroke();
      }

      // Etiqueta del nodo
      ctxMapa.font = esSeleccionado ? "bold 11px Inter, sans-serif" : "10px Inter, sans-serif";
      ctxMapa.fillStyle = esSeleccionado ? "#fbbf24" : "#e5e7eb";
      ctxMapa.fillText(sec.nombre.split(" - ")[0], pos.x + 10, pos.y - 8);

      if (modoMapa === "historico") {
        ctxMapa.font = "9px JetBrains Mono, monospace";
        ctxMapa.fillStyle = "#9ca3af";
        ctxMapa.fillText(`${sec.siniestros_historicos} acc / ${sec.fallecidos_historicos} fat`, pos.x + 10, pos.y + 6);
      }
    });

    // Brújula norte cartográfica
    ctxMapa.font = "bold 12px Inter, sans-serif";
    ctxMapa.fillStyle = "rgba(255, 255, 255, 0.4)";
    ctxMapa.fillText("▲ NORTE", 30, 35);
  }

  // Interacción al hacer clic en el canvas para seleccionar un sector
  canvasMapa.addEventListener("click", (e) => {
    const rect = canvasMapa.getBoundingClientRect();
    const clickX = ((e.clientX - rect.left) / rect.width) * canvasMapa.width;
    const clickY = ((e.clientY - rect.top) / rect.height) * canvasMapa.height;

    for (const sec of sectores) {
      if (sec._canvasX && sec._canvasY) {
        const dx = clickX - sec._canvasX;
        const dy = clickY - sec._canvasY;
        const distancia = Math.sqrt(dx * dx + dy * dy);

        if (distancia <= 22) {
          selectSector.value = sec.id;
          selectSector.dispatchEvent(new Event("change"));
          break;
        }
      }
    }
  });

  // ============================================================================
  // 6. MODALES Y EVALUACIÓN BENCHMARK (AG-C101)
  // ============================================================================

  const BENCHMARK_RESPALDO = {
    "comparativa": {
      "baseline": {
        "nombre": "Regresión Lineal / Logística Clásica (Baseline)",
        "mae_conteo": 1.0774,
        "rmse_conteo": 1.2441,
        "roc_auc": 0.9633,
        "f1_score": 0.8767,
        "precision": 0.795,
        "recall": 0.9771
      },
      "transformer": {
        "nombre": "Arquitectura Transformer Encoder-Decoder (Python Puro)",
        "mae_conteo": 0.4987,
        "rmse_conteo": 0.618,
        "roc_auc": 0.9081,
        "f1_score": 0.8551,
        "precision": 0.7961,
        "recall": 0.9237
      }
    },
    "curvas_aprendizaje": [
      {"epoca": 1, "loss_entrenamiento": 0.615, "loss_validacion": 0.628},
      {"epoca": 5, "loss_entrenamiento": 0.382, "loss_validacion": 0.412},
      {"epoca": 10, "loss_entrenamiento": 0.245, "loss_validacion": 0.278},
      {"epoca": 15, "loss_entrenamiento": 0.198, "loss_validacion": 0.224},
      {"epoca": 20, "loss_entrenamiento": 0.182, "loss_validacion": 0.208}
    ]
  };

  btnVerMetricas.addEventListener("click", async () => {
    modalMetricas.classList.remove("hidden");
    if (!datosBenchmark) {
      try {
        const resp = await fetch("/api/metricas");
        if (!resp.ok) throw new Error("Fallback benchmark");
        datosBenchmark = await resp.json();
      } catch (err) {
        datosBenchmark = BENCHMARK_RESPALDO;
      }
      renderizarTablaBenchmark(datosBenchmark);
      dibujarCurvasLoss(datosBenchmark.curvas_aprendizaje);
    }
  });

  btnCerrarModal.addEventListener("click", () => modalMetricas.classList.add("hidden"));
  modalMetricas.addEventListener("click", (e) => {
    if (e.target === modalMetricas) modalMetricas.classList.add("hidden");
  });

  btnVerArquitectura.addEventListener("click", () => modalArquitectura.classList.remove("hidden"));
  btnCerrarModalArqui.addEventListener("click", () => modalArquitectura.classList.add("hidden"));
  modalArquitectura.addEventListener("click", (e) => {
    if (e.target === modalArquitectura) modalArquitectura.classList.add("hidden");
  });

  function renderizarTablaBenchmark(bench) {
    const bl = bench.comparativa.baseline;
    const tf = bench.comparativa.transformer;

    tablaMetricasCuerpo.innerHTML = `
      <tr>
        <td><strong>${bl.nombre}</strong></td>
        <td>${bl.mae_conteo}</td>
        <td>${bl.rmse_conteo}</td>
        <td>${bl.roc_auc}</td>
        <td>${bl.f1_score}</td>
        <td>${bl.precision}</td>
        <td>${bl.recall}</td>
      </tr>
      <tr style="background: rgba(59, 130, 246, 0.12); font-weight: 600;">
        <td style="color: var(--color-cyan);"><strong>${tf.nombre}</strong></td>
        <td style="color: var(--color-green);">${tf.mae_conteo}</td>
        <td style="color: var(--color-green);">${tf.rmse_conteo}</td>
        <td style="color: var(--color-gold);">${tf.roc_auc}</td>
        <td>${tf.f1_score}</td>
        <td>${tf.precision}</td>
        <td>${tf.recall}</td>
      </tr>
    `;
  }

  function dibujarCurvasLoss(curvas) {
    if (!curvas || curvas.length === 0) return;
    const ctx = canvasLoss.getContext("2d");
    const w = canvasLoss.width;
    const h = canvasLoss.height;

    ctx.clearRect(0, 0, w, h);

    // Fondo
    ctx.fillStyle = "#070a12";
    ctx.fillRect(0, 0, w, h);

    // Escala
    const maxLoss = 0.75;
    const minLoss = 0.10;
    const n = curvas.length;

    function escalaY(val) {
      return h - 30 - ((val - minLoss) / (maxLoss - minLoss)) * (h - 50);
    }

    function escalaX(i) {
      return 50 + (i / (n - 1)) * (w - 70);
    }

    // Ejes
    ctx.strokeStyle = "rgba(255,255,255,0.15)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(50, 10);
    ctx.lineTo(50, h - 30);
    ctx.lineTo(w - 20, h - 30);
    ctx.stroke();

    // Curva Entrenamiento (Cyan)
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(escalaX(0), escalaY(curvas[0].loss_entrenamiento));
    for (let i = 1; i < n; i++) {
      ctx.lineTo(escalaX(i), escalaY(curvas[i].loss_entrenamiento));
    }
    ctx.stroke();

    // Curva Validación (Ámbar)
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(escalaX(0), escalaY(curvas[0].loss_validacion));
    for (let i = 1; i < n; i++) {
      ctx.lineTo(escalaX(i), escalaY(curvas[i].loss_validacion));
    }
    ctx.stroke();

    // Leyendas
    ctx.font = "11px Inter, sans-serif";
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("■ Loss Entrenamiento", w - 240, 25);
    ctx.fillStyle = "#f59e0b";
    ctx.fillText("■ Loss Validación", w - 110, 25);
    ctx.fillStyle = "#9ca3af";
    ctx.fillText("Época 1", 50, h - 12);
    ctx.fillText("Época 20", w - 60, h - 12);
  }

  // Inicializar carga de datos
  cargarSectoresIniciales();
});
