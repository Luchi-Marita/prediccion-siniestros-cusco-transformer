/* app.js — Lógica de la app móvil PrediCusco AI (offline, on-device). */
(function () {
  "use strict";

  let modelo = null;
  let sectores = [];
  let map = null;
  let userMarker = null, userCircle = null;
  const sectorMarkers = {};
  let gpsFirstFix = false;

  const $ = (id) => document.getElementById(id);

  // -------- Carga inicial --------
  async function init() {
    try {
      const [pesos, datos] = await Promise.all([
        fetch("modelo_pesos.json").then((r) => r.json()),
        fetch("datos.json").then((r) => r.json()),
      ]);
      modelo = new window.PrediCusco.ModeloTransformer(pesos);
      sectores = datos.sectores;
    } catch (e) {
      alert("No se pudieron cargar los datos del modelo: " + e.message);
      return;
    }

    poblarSectores();
    initMapa();
    wireUI();
    startGPS();
    onSectorChange();
  }

  function poblarSectores() {
    const sel = $("sector");
    sectores.forEach((s) => {
      const o = document.createElement("option");
      o.value = s.id;
      o.textContent = `${s.id}: ${s.nombre} (${s.distrito})`;
      sel.appendChild(o);
    });
  }

  function sectorActual() {
    const id = $("sector").value;
    return sectores.find((s) => s.id === id) || sectores[0];
  }

  // -------- Mapa --------
  function initMapa() {
    map = L.map("map", { zoomControl: false, attributionControl: false }).setView([-13.5244, -71.9682], 13);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19 }).addTo(map);
    L.control.zoom({ position: "bottomleft" }).addTo(map);

    sectores.forEach((s) => {
      const color = s.es_punto_negro ? "#ef4444" : "#22c55e";
      const m = L.circleMarker([s.coordenadas.lat, s.coordenadas.lng], {
        radius: 9, color: "#0b1220", weight: 2, fillColor: color, fillOpacity: 0.9,
      }).addTo(map);
      m.bindPopup(
        `<b>${s.id}</b> — ${s.nombre}<br>${s.tipo_via}<br>` +
        `Riesgo base: ${s.factor_riesgo_base} · ${s.es_punto_negro ? "⚠️ Punto negro" : "Normal"}`
      );
      m.on("click", () => { $("sector").value = s.id; onSectorChange(); });
      sectorMarkers[s.id] = m;
    });
  }

  // -------- GPS en tiempo real --------
  function setGpsChip(cls, text) {
    const chip = $("gpsChip");
    chip.className = "chip " + cls;
    $("gpsText").textContent = text;
  }

  async function startGPS() {
    const Geo = window.Capacitor && window.Capacitor.Plugins && window.Capacitor.Plugins.Geolocation;
    setGpsChip("chip-off", "Buscando GPS…");
    if (Geo) {
      try { await Geo.requestPermissions(); } catch (e) { /* ignore */ }
      try {
        await Geo.watchPosition({ enableHighAccuracy: true, timeout: 10000 }, (pos, err) => {
          if (err) { setGpsChip("chip-err", "GPS no disp."); return; }
          if (pos && pos.coords) onPos(pos.coords);
        });
      } catch (e) { setGpsChip("chip-err", "GPS error"); }
    } else if (navigator.geolocation) {
      navigator.geolocation.watchPosition(
        (p) => onPos(p.coords),
        () => setGpsChip("chip-err", "GPS denegado"),
        { enableHighAccuracy: true, maximumAge: 5000, timeout: 15000 }
      );
    } else {
      setGpsChip("chip-err", "Sin GPS");
    }
  }

  function onPos(coords) {
    const lat = coords.latitude, lng = coords.longitude;
    setGpsChip("chip-on", "GPS activo");
    if (!userMarker) {
      userMarker = L.circleMarker([lat, lng], { radius: 7, color: "#fff", weight: 2, fillColor: "#3b82f6", fillOpacity: 1 }).addTo(map);
      userCircle = L.circle([lat, lng], { radius: coords.accuracy || 30, color: "#3b82f6", weight: 1, fillOpacity: 0.08 }).addTo(map);
    } else {
      userMarker.setLatLng([lat, lng]);
      userCircle.setLatLng([lat, lng]).setRadius(coords.accuracy || 30);
    }
    // Sector más cercano
    let best = null, bestD = Infinity;
    sectores.forEach((s) => {
      const d = haversine(lat, lng, s.coordenadas.lat, s.coordenadas.lng);
      if (d < bestD) { bestD = d; best = s; }
    });
    if (best) {
      $("nearestBox").classList.remove("hidden");
      $("nearestName").textContent = `${best.id} · ${best.nombre}`;
      $("nearestDist").textContent = formatoDist(bestD);
      if (!gpsFirstFix) {
        gpsFirstFix = true;
        $("sector").value = best.id;
        onSectorChange();
        map.setView([lat, lng], 14);
      }
    }
  }

  function haversine(la1, lo1, la2, lo2) {
    const R = 6371000, rad = Math.PI / 180;
    const dLa = (la2 - la1) * rad, dLo = (lo2 - lo1) * rad;
    const a = Math.sin(dLa / 2) ** 2 + Math.cos(la1 * rad) * Math.cos(la2 * rad) * Math.sin(dLo / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(a));
  }
  function formatoDist(m) {
    return m < 1000 ? Math.round(m) + " m" : (m / 1000).toFixed(2) + " km";
  }

  // -------- UI --------
  function wireUI() {
    $("flujo").addEventListener("input", (e) => ($("flujoVal").textContent = e.target.value));
    $("hora").addEventListener("input", (e) => ($("horaVal").textContent = e.target.value));
    $("velocidad").addEventListener("input", (e) => ($("velVal").textContent = e.target.value));
    $("sector").addEventListener("change", onSectorChange);
    $("btnPredecir").addEventListener("click", predecir);
    $("btnUbicar").addEventListener("click", () => {
      if (userMarker) map.setView(userMarker.getLatLng(), 15);
      else startGPS();
    });
  }

  function onSectorChange() {
    const s = sectorActual();
    $("sectorDesc").textContent = s.descripcion || "";
    $("flujo").value = s.flujo_promedio_veh_hora;
    $("flujoVal").textContent = s.flujo_promedio_veh_hora;
    $("velocidad").value = s.velocidad_diseno_kmh;
    $("velVal").textContent = s.velocidad_diseno_kmh;
    if (map && sectorMarkers[s.id]) {
      map.setView([s.coordenadas.lat, s.coordenadas.lng], 14);
      sectorMarkers[s.id].openPopup();
    }
  }

  // -------- Predicción --------
  function predecir() {
    const s = sectorActual();
    const params = {
      flujo_vehicular: parseFloat($("flujo").value),
      clima: $("clima").value,
      calzada: $("calzada").value,
      hora: parseFloat($("hora").value),
      dia_semana: parseInt($("dia").value, 10),
      velocidad_kmh: parseFloat($("velocidad").value),
    };
    const t0 = performance.now();
    const r = modelo.predecir(params, s);
    const ms = (performance.now() - t0).toFixed(2);
    render(r, ms);
  }

  function render(r, ms) {
    $("resultado").classList.remove("hidden");
    $("prob").textContent = r.probabilidad_porcentaje.toFixed(2) + "%";
    const badge = $("badge");
    if (r.es_punto_negro) { badge.className = "badge rojo"; badge.textContent = "⚠️ PUNTO NEGRO"; }
    else { badge.className = "badge verde"; badge.textContent = "✓ Zona normal"; }

    const colores = { Bajo: "#22c55e", Moderado: "#f59e0b", Alto: "#fb923c", "Crítico": "#ef4444" };
    const bars = $("sevBars");
    bars.innerHTML = "";
    Object.entries(r.distribucion_clases).forEach(([k, v]) => {
      const pct = (v * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML =
        `<span>${k}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${colores[k]}"></div></div><span>${pct}%</span>`;
      bars.appendChild(row);
    });

    $("conteo").textContent = r.conteo_estimado_accidentes.toFixed(2);
    $("latms").textContent = ms;

    renderHeatmap(r.matriz_atencion_encoder);
    $("resultado").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderHeatmap(mat) {
    const hm = $("heatmap");
    hm.innerHTML = "";
    if (!mat || !mat.length) { hm.textContent = "—"; return; }
    const n = mat.length;
    hm.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = mat[i][j];
        const cell = document.createElement("div");
        cell.className = "heat-cell";
        const inten = Math.min(1, Math.max(0, v));
        cell.style.background = `rgba(34,211,238,${0.12 + inten * 0.88})`;
        cell.textContent = v.toFixed(2);
        hm.appendChild(cell);
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
