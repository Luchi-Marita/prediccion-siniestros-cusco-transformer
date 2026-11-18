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
  // 2. PETICIONES API REST (SERVIDAS EN PYTHON PURO)
  // ============================================================================

  async function cargarSectoresIniciales() {
    try {
      const resp = await fetch("/api/sectores");
      sectores = await resp.json();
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
    } catch (err) {
      console.error("Error al cargar sectores viales:", err);
    }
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

    try {
      const resp = await fetch("/api/predecir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await resp.json();
      if (data.exito) {
        ultimaPrediccion = data;
        actualizarTableroResultados(data);
        renderizarMatricesAtencion(data.prediccion);
        actualizarMarcadoresLeaflet();
        dibujarMapaCusco();
      }
    } catch (err) {
      console.error("Error durante inferencia:", err);
    } finally {
      btnEjecutar.disabled = false;
      btnEjecutar.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
        Ejecutar Predicción Transformer
      `;
    }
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

  btnVerMetricas.addEventListener("click", async () => {
    modalMetricas.classList.remove("hidden");
    if (!datosBenchmark) {
      try {
        const resp = await fetch("/api/metricas");
        datosBenchmark = await resp.json();
        renderizarTablaBenchmark(datosBenchmark);
        dibujarCurvasLoss(datosBenchmark.curvas_aprendizaje);
      } catch (err) {
        console.error("Error al obtener benchmark:", err);
      }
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
