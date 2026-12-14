/*
 * modelo.js — Inferencia on-device del Transformer PrediCusco AI en JavaScript puro.
 *
 * Reproduce EXACTAMENTE el forward pass de src/modelo_transformer.py + src/operaciones_matriz.py,
 * leyendo los pesos ya resueltos desde modelo_pesos.json (exportados por exportar_pesos_js.py).
 * Sin dependencias externas. Corre 100% en el teléfono, offline.
 */
(function (global) {
  "use strict";

  // ---- Constantes de vectorización (idénticas a src/dataset_cusco.py) ----
  const CLIMAS = {
    despejado: 0.0, lluvia_ligera: 0.35, lluvia_torrencial: 0.75,
    granizada: 0.95, neblina: 0.85,
  };
  const ESTADOS_CALZADA = {
    seca: 0.0, humeda: 0.45, encharcada: 0.80, resbaladiza_con_baches: 1.0,
  };

  function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }
  function mod(x, m) { return ((x % m) + m) % m; }

  function vectorizarEstadoTrafico(flujo, clima, calzada, hora, dia, vel, riesgo) {
    const flujoNorm = clamp(flujo / 4000.0, 0.0, 1.0);
    const climaScore = CLIMAS[String(clima).toLowerCase()] ?? 0.0;
    const calzadaScore = ESTADOS_CALZADA[String(calzada).toLowerCase()] ?? 0.0;
    const angH = 2.0 * Math.PI * mod(hora, 24.0) / 24.0;
    const hSin = Math.sin(angH), hCos = Math.cos(angH);
    const angD = 2.0 * Math.PI * mod(dia, 7) / 7.0;
    const dSin = Math.sin(angD);
    const velNorm = clamp(vel / 100.0, 0.0, 1.0);
    const secRisk = clamp(riesgo, 0.0, 1.0);
    return [flujoNorm, climaScore, calzadaScore, hSin, hCos, dSin, velNorm, secRisk];
  }

  // ---- Álgebra matricial (idéntica a operaciones_matriz.py) ----
  function transponer(A) {
    const f = A.length, c = A[0].length;
    const R = [];
    for (let j = 0; j < c; j++) { const fila = new Array(f); for (let i = 0; i < f; i++) fila[i] = A[i][j]; R.push(fila); }
    return R;
  }
  function matmul(A, B) {
    const fa = A.length, ca = A[0].length, cb = B[0].length;
    const BT = transponer(B);
    const R = [];
    for (let i = 0; i < fa; i++) {
      const filaA = A[i], filaR = new Array(cb);
      for (let j = 0; j < cb; j++) {
        const colB = BT[j]; let s = 0.0;
        for (let k = 0; k < ca; k++) s += filaA[k] * colB[k];
        filaR[j] = s;
      }
      R.push(filaR);
    }
    return R;
  }
  function sumaMatrices(A, B) {
    const f = A.length, c = A[0].length, R = [];
    for (let i = 0; i < f; i++) { const r = new Array(c); for (let j = 0; j < c; j++) r[j] = A[i][j] + B[i][j]; R.push(r); }
    return R;
  }
  function escalar(A, s) {
    return A.map(fila => fila.map(x => x * s));
  }
  function sumarSesgo(A, b) {
    return A.map(fila => fila.map((x, j) => x + b[j]));
  }
  function matrizRelu(A) {
    return A.map(fila => fila.map(x => (x > 0.0 ? x : 0.0)));
  }
  function sigmoide(x) {
    if (x < -50.0) return 0.0;
    if (x > 50.0) return 1.0;
    return 1.0 / (1.0 + Math.exp(-x));
  }
  function softmaxVector(v, mascara) {
    if (!v.length) return [];
    const vals = v.map((x, i) => (mascara && mascara[i]) ? -1e9 : x);
    const maxVal = Math.max(...vals);
    const exps = vals.map(x => (x > -1e8 ? Math.exp(x - maxVal) : 0.0));
    const suma = exps.reduce((a, b) => a + b, 0.0);
    if (suma === 0.0) { const n = v.length; return new Array(n).fill(1.0 / n); }
    return exps.map(e => e / suma);
  }
  function softmaxMatriz(A, mascara) {
    return A.map((fila, i) => softmaxVector(fila, mascara ? mascara[i] : null));
  }
  function layerNorm(A, gamma, beta, eps = 1e-5) {
    const d = A[0].length;
    return A.map(fila => {
      const media = fila.reduce((a, b) => a + b, 0.0) / d;
      let varianza = 0.0;
      for (let j = 0; j < d; j++) { const dv = fila[j] - media; varianza += dv * dv; }
      varianza /= d;
      const desv = Math.sqrt(varianza + eps);
      const r = new Array(d);
      for (let j = 0; j < d; j++) r[j] = ((fila[j] - media) / desv) * gamma[j] + beta[j];
      return r;
    });
  }
  function posEncoding(seqLen, dModel) {
    const pe = [];
    for (let pos = 0; pos < seqLen; pos++) {
      const fila = new Array(dModel).fill(0.0);
      for (let i = 0; i < dModel; i += 2) {
        const den = Math.pow(10000.0, (2 * i) / dModel);
        fila[i] = Math.sin(pos / den);
        if (i + 1 < dModel) fila[i + 1] = Math.cos(pos / den);
      }
      pe.push(fila);
    }
    return pe;
  }
  function mascaraCausal(seqLen) {
    const m = [];
    for (let i = 0; i < seqLen; i++) { const r = new Array(seqLen); for (let j = 0; j < seqLen; j++) r[j] = j > i; m.push(r); }
    return m;
  }

  // ---- Multi-Head Attention ----
  // Devuelve { salida, pesosPorCabeza:[matriz por cabeza] }
  function mhaForward(w, Qin, Kin, Vin, mascara, numHeads, dModel) {
    const dK = dModel / numHeads;
    const escala = 1.0 / Math.sqrt(dK);
    const Lq = Qin.length;
    const cabezas = [];
    const pesosPorCabeza = [];
    for (let h = 0; h < numHeads; h++) {
      const Qh = matmul(Qin, w.W_Q[h]);
      const Kh = matmul(Kin, w.W_K[h]);
      const Vh = matmul(Vin, w.W_V[h]);
      const scores = escalar(matmul(Qh, transponer(Kh)), escala);
      const pesos = softmaxMatriz(scores, mascara);
      pesosPorCabeza.push(pesos);
      cabezas.push(matmul(pesos, Vh));
    }
    // Concatenar cabezas -> (Lq x dModel)
    const concat = [];
    for (let i = 0; i < Lq; i++) {
      const fila = new Array(dModel); let col = 0;
      for (let h = 0; h < numHeads; h++) for (let d = 0; d < dK; d++) fila[col++] = cabezas[h][i][d];
      concat.push(fila);
    }
    const salida = sumarSesgo(matmul(concat, w.W_O), w.b_O);
    return { salida, pesosPorCabeza };
  }

  function ffnForward(w, X) {
    const h1 = matrizRelu(sumarSesgo(matmul(X, w.W_1), w.b_1));
    return sumarSesgo(matmul(h1, w.W_2), w.b_2);
  }

  class ModeloTransformer {
    constructor(pesos) {
      this.p = pesos;
      this.cfg = pesos.config;
    }
    procesarEncoderDecoder(histMatrix, targetMatrix) {
      const p = this.p, cfg = this.cfg;
      const H = cfg.num_heads, D = cfg.d_model;
      // Encoder
      let Zenc = sumaMatrices(
        sumarSesgo(matmul(histMatrix, p.W_emb_enc), p.b_emb_enc),
        posEncoding(histMatrix.length, D)
      );
      let atencionEncoderH0 = null;
      p.encoder_layers.forEach((capa, idx) => {
        const r = mhaForward(capa.self_attn, Zenc, Zenc, Zenc, null, H, D);
        if (idx === 0) atencionEncoderH0 = r.pesosPorCabeza[0];
        let sub1 = layerNorm(sumaMatrices(Zenc, r.salida), capa.gamma_1, capa.beta_1);
        let ffn = ffnForward(capa.ffn, sub1);
        Zenc = layerNorm(sumaMatrices(sub1, ffn), capa.gamma_2, capa.beta_2);
      });
      const memoria = Zenc;
      // Decoder
      let Zdec = sumaMatrices(
        sumarSesgo(matmul(targetMatrix, p.W_emb_dec), p.b_emb_dec),
        posEncoding(targetMatrix.length, D)
      );
      const masc = mascaraCausal(targetMatrix.length);
      let atencionCrossH0 = null;
      p.decoder_layers.forEach((capa, idx) => {
        const rSelf = mhaForward(capa.masked_self_attn, Zdec, Zdec, Zdec, masc, H, D);
        let sub1 = layerNorm(sumaMatrices(Zdec, rSelf.salida), capa.gamma_1, capa.beta_1);
        const rCross = mhaForward(capa.cross_attn, sub1, memoria, memoria, null, H, D);
        if (idx === 0) atencionCrossH0 = rCross.pesosPorCabeza[0];
        let sub2 = layerNorm(sumaMatrices(sub1, rCross.salida), capa.gamma_2, capa.beta_2);
        let ffn = ffnForward(capa.ffn, sub2);
        Zdec = layerNorm(sumaMatrices(sub2, ffn), capa.gamma_3, capa.beta_3);
      });
      return { Zdec, atencionEncoderH0, atencionCrossH0 };
    }
    forward(histMatrix, targetMatrix) {
      const p = this.p;
      const { Zdec, atencionEncoderH0, atencionCrossH0 } = this.procesarEncoderDecoder(histMatrix, targetMatrix);
      const latente = Zdec[Zdec.length - 1];
      const D = this.cfg.d_model;
      // Cabeza riesgo (sigmoide)
      let logitR = p.heads.b_head_riesgo[0];
      for (let i = 0; i < D; i++) logitR += latente[i] * p.heads.W_head_riesgo[i][0];
      const prob = sigmoide(logitR);
      // Cabeza clases (softmax)
      const logitsC = [];
      for (let c = 0; c < 4; c++) {
        let s = p.heads.b_head_clases[c];
        for (let i = 0; i < D; i++) s += latente[i] * p.heads.W_head_clases[i][c];
        logitsC.push(s);
      }
      const maxC = Math.max(...logitsC);
      const expC = logitsC.map(c => Math.exp(c - maxC));
      const sumC = expC.reduce((a, b) => a + b, 0.0);
      const probsC = expC.map(e => Math.round((e / sumC) * 1e4) / 1e4);
      // Cabeza conteo (lineal positiva)
      let conteo = p.heads.b_head_conteo[0];
      for (let i = 0; i < D; i++) conteo += latente[i] * p.heads.W_head_conteo[i][0];
      conteo = Math.max(0.0, conteo);

      const etiquetas = ["Bajo", "Moderado", "Alto", "Crítico"];
      let idxMax = 0; for (let c = 1; c < 4; c++) if (probsC[c] > probsC[idxMax]) idxMax = c;

      return {
        probabilidad_siniestro: Math.round(prob * 1e4) / 1e4,
        probabilidad_porcentaje: Math.round(prob * 100 * 1e2) / 1e2,
        es_punto_negro: prob >= 0.5,
        nivel_severidad: etiquetas[idxMax],
        distribucion_clases: { Bajo: probsC[0], Moderado: probsC[1], Alto: probsC[2], "Crítico": probsC[3] },
        conteo_estimado_accidentes: Math.round(conteo * 1e2) / 1e2,
        matriz_atencion_encoder: atencionEncoderH0 || [],
        matriz_atencion_cross: atencionCrossH0 || [],
        vector_latente: latente.map(x => Math.round(x * 1e4) / 1e4),
      };
    }
    // Construye la ventana [t-3..t] y el prompt del decoder (idéntico a servidor.py)
    predecir(params, sector) {
      const flujo = params.flujo_vehicular;
      const enc = [];
      for (let step = 0; step < 4; step++) {
        const horaStep = mod(params.hora - (3 - step) * 0.5, 24.0);
        const flujoStep = flujo * (0.85 + 0.05 * step);
        enc.push(vectorizarEstadoTrafico(
          flujoStep, params.clima, params.calzada, horaStep,
          params.dia_semana, params.velocidad_kmh, sector.factor_riesgo_base
        ));
      }
      const dec = [enc[enc.length - 1]];
      return this.forward(enc, dec);
    }
  }

  global.PrediCusco = { ModeloTransformer, vectorizarEstadoTrafico, CLIMAS, ESTADOS_CALZADA };
})(typeof window !== "undefined" ? window : globalThis);
