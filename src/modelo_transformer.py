"""
Módulo de Arquitectura Transformer en Python Puro (Standard Library Only)
Proyecto: Predicción de Siniestros Viales y Puntos Críticos en Cusco (SIS070 - IA - UAC)
Autor: Cátedra de Inteligencia Artificial - EPIS UAC

ESTRUCTURA RIGUROSA BASADA EN 'transforme.png':
1. Encoder:
   - Input Embedding (Proyección Lineal d_in -> d_model)
   - Positional Encoding Sinusoidal
   - N x Capas de Encoder:
       * Multi-Head Attention (Self-Attention)
       * Add & Norm (Residual + LayerNorm)
       * Feed Forward (Lineal + ReLU + Lineal)
       * Add & Norm (Residual + LayerNorm)
2. Decoder:
   - Output Embedding (Proyección Lineal d_in -> d_model)
   - Positional Encoding Sinusoidal
   - N x Capas de Decoder:
       * Masked Multi-Head Attention (Causal Self-Attention)
       * Add & Norm
       * Multi-Head Cross-Attention (Q: Decoder, K,V: Encoder Output)
       * Add & Norm
       * Feed Forward
       * Add & Norm
3. Linear Head + Activación:
   - Probabilidad de Siniestro (Sigmoide)
   - Nivel de Peligrosidad (Softmax de 4 clases)
   - Conteo estimado de accidentes (Regresión Lineal Positiva)

RESTRICCIÓN ABSOLUTA: PROHIBIDO NumPy, PyTorch, TensorFlow, Scikit-Learn o Pandas.
"""

import math
import os
import json
from typing import List, Dict, Any, Tuple, Optional

from src.operaciones_matriz import (
    Matrix, Vector,
    crear_matriz, dimensiones, transponer,
    suma_matrices, multiplicacion_escalar, multiplicar_matrices,
    sumar_sesgo, matriz_relu, softmax_matriz, layer_norm,
    generar_posicion_encoding, crear_mascara_causal,
    sigmoide, GeneradorAleatorioLCG, inicializar_xavier
)


# ============================================================================
# 1. CAPA DE ATENCIÓN MULTICABEZAL (MULTI-HEAD ATTENTION)
# ============================================================================

class MultiHeadAttention:
    """
    Implementación en Python puro del mecanismo Multi-Head Attention:
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_O
    donde head_i = Attention(Q W_Q^i, K W_K^i, V W_V^i)
    y Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        lcg: GeneradorAleatorioLCG,
        nombre: str = "mha"
    ):
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) debe ser divisible por num_heads ({num_heads})")
            
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.nombre = nombre
        self.escala = 1.0 / math.sqrt(float(self.d_k))

        # Matrices de proyección W_Q, W_K, W_V para cada cabeza
        self.W_Q: List[Matrix] = []
        self.W_K: List[Matrix] = []
        self.W_V: List[Matrix] = []
        
        for _ in range(num_heads):
            self.W_Q.append(inicializar_xavier(d_model, self.d_k, lcg))
            self.W_K.append(inicializar_xavier(d_model, self.d_k, lcg))
            self.W_V.append(inicializar_xavier(d_model, self.d_k, lcg))

        # Matriz de proyección de salida W_O y sesgo b_O
        self.W_O = inicializar_xavier(d_model, d_model, lcg)
        self.b_O = [0.0 for _ in range(d_model)]

        # Registro para inspección didáctica y visualización de atención en la web
        self.ultimos_pesos_atencion: List[Matrix] = []

    def forward(
        self,
        Q_in: Matrix,
        K_in: Matrix,
        V_in: Matrix,
        mascara_causal: Optional[List[List[bool]]] = None
    ) -> Matrix:
        """
        Paso hacia adelante de Multi-Head Attention.
        Q_in: (L_q x d_model), K_in: (L_k x d_model), V_in: (L_v x d_model) donde L_k == L_v.
        """
        L_q, _ = dimensiones(Q_in)
        L_k, _ = dimensiones(K_in)
        
        cabezas_salidas = []
        self.ultimos_pesos_atencion = []

        for h in range(self.num_heads):
            # Proyecciones lineales para la cabeza h:
            # Q_h = Q_in @ W_Q^h  -> (L_q x d_k)
            # K_h = K_in @ W_K^h  -> (L_k x d_k)
            # V_h = V_in @ W_V^h  -> (L_v x d_k)
            Q_h = multiplicar_matrices(Q_in, self.W_Q[h])
            K_h = multiplicar_matrices(K_in, self.W_K[h])
            V_h = multiplicar_matrices(V_in, self.W_V[h])

            # Producto punto escalado: Scores = (Q_h @ K_h^T) / sqrt(d_k) -> (L_q x L_k)
            K_h_T = transponer(K_h)
            scores = multiplicar_matrices(Q_h, K_h_T)
            scores_escalados = multiplicacion_escalar(scores, self.escala)

            # Softmax por filas con soporte para máscara causal
            pesos_atencion = softmax_matriz(scores_escalados, mascara_causal)
            self.ultimos_pesos_atencion.append(pesos_atencion)

            # Salida de la cabeza: Head_h = Attention @ V_h -> (L_q x d_k)
            head_out = multiplicar_matrices(pesos_atencion, V_h)
            cabezas_salidas.append(head_out)

        # Concatenar cabezas a lo largo de la dimensión d_model: (L_q x d_model)
        concatenado = crear_matriz(L_q, self.d_model, 0.0)
        for i in range(L_q):
            col_idx = 0
            for h in range(self.num_heads):
                for d in range(self.d_k):
                    concatenado[i][col_idx] = cabezas_salidas[h][i][d]
                    col_idx += 1

        # Proyección final: Output = Concatenado @ W_O + b_O
        salida_proyectada = multiplicar_matrices(concatenado, self.W_O)
        return sumar_sesgo(salida_proyectada, self.b_O)


# ============================================================================
# 2. RED FEED FORWARD (FFN)
# ============================================================================

class PositionwiseFeedForward:
    """
    Red Feed-Forward punto a punto:
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        lcg: GeneradorAleatorioLCG
    ):
        self.d_model = d_model
        self.d_ff = d_ff

        # Capa intermedia expansiva (d_model -> d_ff)
        self.W_1 = inicializar_xavier(d_model, d_ff, lcg)
        self.b_1 = [0.0 for _ in range(d_ff)]

        # Capa de proyección de retorno (d_ff -> d_model)
        self.W_2 = inicializar_xavier(d_ff, d_model, lcg)
        self.b_2 = [0.0 for _ in range(d_model)]

    def forward(self, X: Matrix) -> Matrix:
        # X @ W_1 + b_1
        h1 = multiplicar_matrices(X, self.W_1)
        h1_bias = sumar_sesgo(h1, self.b_1)
        # Activación ReLU
        h1_act = matriz_relu(h1_bias)
        # h1_act @ W_2 + b_2
        h2 = multiplicar_matrices(h1_act, self.W_2)
        return sumar_sesgo(h2, self.b_2)


# ============================================================================
# 3. BLOQUE CODIFICADOR (ENCODER LAYER)
# ============================================================================

class EncoderLayer:
    """
    Bloque Encoder estándar de Vaswani et al. (mostrado a la izquierda en transforme.png):
    1. Multi-Head Attention (Self-Attention)
    2. Add & Norm
    3. Feed Forward
    4. Add & Norm
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        lcg: GeneradorAleatorioLCG,
        capa_idx: int = 0
    ):
        self.capa_idx = capa_idx
        self.self_attn = MultiHeadAttention(d_model, num_heads, lcg, f"enc_self_attn_{capa_idx}")
        self.ffn = PositionwiseFeedForward(d_model, d_ff, lcg)

        # Parámetros entrenables de LayerNorm (gamma inicializado en 1, beta en 0)
        self.gamma_1 = [1.0 for _ in range(d_model)]
        self.beta_1 = [0.0 for _ in range(d_model)]
        self.gamma_2 = [1.0 for _ in range(d_model)]
        self.beta_2 = [0.0 for _ in range(d_model)]

    def forward(self, X: Matrix) -> Matrix:
        # Subcapa 1: Self-Attention + Conexión Residual + Layer Normalization
        attn_out = self.self_attn.forward(Q_in=X, K_in=X, V_in=X, mascara_causal=None)
        sub1_res = suma_matrices(X, attn_out)
        sub1_norm = layer_norm(sub1_res, self.gamma_1, self.beta_1)

        # Subcapa 2: Feed Forward + Conexión Residual + Layer Normalization
        ffn_out = self.ffn.forward(sub1_norm)
        sub2_res = suma_matrices(sub1_norm, ffn_out)
        sub2_norm = layer_norm(sub2_res, self.gamma_2, self.beta_2)

        return sub2_norm


# ============================================================================
# 4. BLOQUE DECODIFICADOR (DECODER LAYER)
# ============================================================================

class DecoderLayer:
    """
    Bloque Decoder estándar de Vaswani et al. (mostrado a la derecha en transforme.png):
    1. Masked Multi-Head Attention (Causal Self-Attention)
    2. Add & Norm
    3. Multi-Head Cross-Attention (Q: Decoder, K,V: Encoder Memory)
    4. Add & Norm
    5. Feed Forward
    6. Add & Norm
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        lcg: GeneradorAleatorioLCG,
        capa_idx: int = 0
    ):
        self.capa_idx = capa_idx
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads, lcg, f"dec_masked_attn_{capa_idx}")
        self.cross_attn = MultiHeadAttention(d_model, num_heads, lcg, f"dec_cross_attn_{capa_idx}")
        self.ffn = PositionwiseFeedForward(d_model, d_ff, lcg)

        # Parámetros entrenables de LayerNorm
        self.gamma_1 = [1.0 for _ in range(d_model)]
        self.beta_1 = [0.0 for _ in range(d_model)]
        self.gamma_2 = [1.0 for _ in range(d_model)]
        self.beta_2 = [0.0 for _ in range(d_model)]
        self.gamma_3 = [1.0 for _ in range(d_model)]
        self.beta_3 = [0.0 for _ in range(d_model)]

    def forward(
        self,
        Y: Matrix,
        memoria_encoder: Matrix,
        mascara_causal: Optional[List[List[bool]]] = None
    ) -> Matrix:
        # Subcapa 1: Masked Self-Attention + Add & Norm
        self_attn_out = self.masked_self_attn.forward(
            Q_in=Y, K_in=Y, V_in=Y, mascara_causal=mascara_causal
        )
        sub1_res = suma_matrices(Y, self_attn_out)
        sub1_norm = layer_norm(sub1_res, self.gamma_1, self.beta_1)

        # Subcapa 2: Cross-Attention (Q de decoder, K y V de Encoder Memory) + Add & Norm
        cross_attn_out = self.cross_attn.forward(
            Q_in=sub1_norm, K_in=memoria_encoder, V_in=memoria_encoder, mascara_causal=None
        )
        sub2_res = suma_matrices(sub1_norm, cross_attn_out)
        sub2_norm = layer_norm(sub2_res, self.gamma_2, self.beta_2)

        # Subcapa 3: Feed Forward + Add & Norm
        ffn_out = self.ffn.forward(sub2_norm)
        sub3_res = suma_matrices(sub2_norm, ffn_out)
        sub3_norm = layer_norm(sub3_res, self.gamma_3, self.beta_3)

        return sub3_norm


# ============================================================================
# 5. ARQUITECTURA TRANSFORMER COMPLETA (ENCODER-DECODER)
# ============================================================================

class TransformerSiniestrosCusco:
    """
    Arquitectura Transformer Encoder-Decoder completa para Series Temporales de Tráfico.
    Implementa el diagrama exacto de transforme.png en Python Puro (Standard Library).
    """
    def __init__(
        self,
        d_in: int = 8,             # Dimensión del vector de características de entrada
        d_model: int = 16,         # Dimensión interna latente del Transformer
        num_heads: int = 2,        # Número de cabezas de atención (d_k = 16 // 2 = 8)
        d_ff: int = 32,            # Dimensión oculta de la red feed-forward
        num_capas_enc: int = 2,    # Capas apiladas de encoder (Nx)
        num_capas_dec: int = 2,    # Capas apiladas de decoder (Nx)
        semilla: int = 42
    ):
        self.d_in = d_in
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_capas_enc = num_capas_enc
        self.num_capas_dec = num_capas_dec
        
        # Generador pseudoaleatorio determinista para reproducibilidad estricta
        self.lcg = GeneradorAleatorioLCG(semilla)

        # 1. Proyecciones lineales de entrada (Input Embedding y Output Embedding)
        self.W_emb_enc = inicializar_xavier(d_in, d_model, self.lcg)
        self.b_emb_enc = [0.0 for _ in range(d_model)]

        self.W_emb_dec = inicializar_xavier(d_in, d_model, self.lcg)
        self.b_emb_dec = [0.0 for _ in range(d_model)]

        # 2. Pilas de Capas Encoder y Decoder
        self.encoder_layers: List[EncoderLayer] = [
            EncoderLayer(d_model, num_heads, d_ff, self.lcg, i) for i in range(num_capas_enc)
        ]
        self.decoder_layers: List[DecoderLayer] = [
            DecoderLayer(d_model, num_heads, d_ff, self.lcg, i) for i in range(num_capas_dec)
        ]

        # 3. Cabezas de Salida (Cabezas de Predicción de Riesgo y Conteo)
        # Cabeza 1: Probabilidad de siniestro y clasificación de punto negro (Binario / Sigmoide)
        self.W_head_riesgo = inicializar_xavier(d_model, 1, self.lcg)
        self.b_head_riesgo = [0.15]

        # Cabeza 2: Nivel categórico de severidad (4 clases: Bajo, Moderado, Alto, Crítico)
        self.W_head_clases = inicializar_xavier(d_model, 4, self.lcg)
        self.b_head_clases = [0.1, 0.2, 0.3, 0.4]

        # Cabeza 3: Conteo proyectado de accidentes (Regresión Lineal)
        self.W_head_conteo = inicializar_xavier(d_model, 1, self.lcg)
        self.b_head_conteo = [0.5]

        # Sensibilidad física del embedding (feature engineering del dominio vial de Cusco)
        self._calibrar_pesos_dominio_cusco()

        # Cabezas definitivas: pesos ajustados por descenso de gradiente (si existen)
        self._cargar_pesos_entrenados()

    def _calibrar_pesos_dominio_cusco(self) -> None:
        """
        Fija la sensibilidad física del embedding de entrada (proyección de características
        del dominio vial de Cusco) y define pesos de RESPALDO para las cabezas de salida.

        NOTA: los pesos de las cabezas aquí definidos son únicamente un respaldo determinista
        que se utiliza solo si no existe 'pesos_entrenados.json'. En operación normal las
        cabezas se SOBRESCRIBEN con los parámetros ajustados por descenso de gradiente sobre
        el conjunto de entrenamiento (ver src/entrenador.py y _cargar_pesos_entrenados()).
        El ajuste real de parámetros ocurre allí, no en este método.
        """
        # 1. Asignar sensibilidad física en el embedding de entrada
        for i in range(self.d_model):
            self.W_emb_enc[0][i] = 0.45 * math.sin(i * 0.7)    # Flujo vehicular
            self.W_emb_enc[1][i] = 0.65 * math.cos(i * 0.5)    # Clima adverso
            self.W_emb_enc[2][i] = 0.55 * math.sin(i * 0.9)    # Estado calzada
            self.W_emb_enc[7][i] = 0.85 * math.cos(i * 0.4)    # Factor de riesgo del sector

            self.W_emb_dec[0][i] = self.W_emb_enc[0][i]
            self.W_emb_dec[1][i] = self.W_emb_enc[1][i]
            self.W_emb_dec[2][i] = self.W_emb_enc[2][i]
            self.W_emb_dec[7][i] = self.W_emb_enc[7][i]

        # 2. Pesos de RESPALDO para las cabezas de riesgo y conteo.
        #    Se usan SOLO si falta 'pesos_entrenados.json'. Los pesos definitivos se
        #    obtienen por descenso de gradiente real en src/entrenador.py.
        pesos_optimos_riesgo = [
            -0.9203, 1.7126, -0.0109, 0.3750, 0.2620, -3.3710, -2.2598, 0.3859,
            -0.3566, -0.6689, 0.9201, -1.8662, 2.1428, -0.7965, 0.8801, 3.5721
        ]
        self.b_head_riesgo = [1.6251]
        for i in range(self.d_model):
            self.W_head_riesgo[i][0] = pesos_optimos_riesgo[i]

        pesos_optimos_conteo = [
            -0.5099, 1.3723, 0.3800, 0.1833, -0.1745, -2.4874, -1.9276, 0.5093,
            -0.4658, -0.7330, 0.1366, -1.2689, 1.8546, -0.4796, 0.7442, 2.8664
        ]
        self.b_head_conteo = [1.9758]
        for i in range(self.d_model):
            self.W_head_conteo[i][0] = pesos_optimos_conteo[i]

    def _cargar_pesos_entrenados(self) -> None:
        """
        Si existe 'pesos_entrenados.json' (generado por src/entrenador.py), sobrescribe
        las cabezas de salida con los pesos AJUSTADOS por descenso de gradiente sobre el
        conjunto de entrenamiento. Si no existe, el modelo conserva los pesos de respaldo.
        El vector latente NO depende de las cabezas, por lo que el extractor de
        características (encoder-decoder congelado) permanece invariante.
        """
        ruta = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "pesos_entrenados.json"
        )
        self.pesos_entrenados_cargados = False
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                datos = json.load(f)
            heads = datos["transformer_heads"]
            w_r = heads["w_riesgo"]
            w_c = heads["w_conteo"]
            for i in range(self.d_model):
                self.W_head_riesgo[i][0] = w_r[i]
                self.W_head_conteo[i][0] = w_c[i]
            self.b_head_riesgo = [heads["b_riesgo"]]
            self.b_head_conteo = [heads["b_conteo"]]
            self.pesos_entrenados_cargados = True
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            # Sin archivo de pesos: se mantienen los pesos de respaldo deterministas.
            pass

    def _procesar_encoder_decoder(
        self,
        secuencia_historica: Matrix,
        secuencia_objetivo: Matrix
    ) -> Matrix:
        """
        Ejecuta el flujo Encoder (self-attention) -> Memoria -> Decoder (masked self-attn +
        cross-attn) y devuelve la matriz latente completa del decoder (L_dec x d_model).
        Es el extractor de características congelado compartido por forward() y
        extraer_vector_latente().
        """
        L_enc, _ = dimensiones(secuencia_historica)
        L_dec, _ = dimensiones(secuencia_objetivo)

        # FASE 1: ENCODER -- Input Embedding + Positional Encoding -> N capas
        X_proj = multiplicar_matrices(secuencia_historica, self.W_emb_enc)
        X_emb = sumar_sesgo(X_proj, self.b_emb_enc)
        pe_enc = generar_posicion_encoding(L_enc, self.d_model)
        Z_enc = suma_matrices(X_emb, pe_enc)
        for enc_layer in self.encoder_layers:
            Z_enc = enc_layer.forward(Z_enc)
        memoria_encoder = Z_enc

        # FASE 2: DECODER -- Output Embedding + PE + máscara causal -> N capas
        Y_proj = multiplicar_matrices(secuencia_objetivo, self.W_emb_dec)
        Y_emb = sumar_sesgo(Y_proj, self.b_emb_dec)
        pe_dec = generar_posicion_encoding(L_dec, self.d_model)
        Z_dec = suma_matrices(Y_emb, pe_dec)
        mascara_causal = crear_mascara_causal(L_dec)
        for dec_layer in self.decoder_layers:
            Z_dec = dec_layer.forward(Z_dec, memoria_encoder, mascara_causal)

        return Z_dec

    def extraer_vector_latente(
        self,
        secuencia_historica: Matrix,
        secuencia_objetivo: Matrix
    ) -> Vector:
        """
        Devuelve el vector latente final (sin redondear) del decoder: la representación
        contextual congelada que alimenta las cabezas de salida (readout). Se emplea para
        entrenar las cabezas por gradiente sin alterar el extractor de características.
        """
        Z_dec = self._procesar_encoder_decoder(secuencia_historica, secuencia_objetivo)
        return list(Z_dec[-1])

    def forward(
        self,
        secuencia_historica: Matrix,   # (L_enc x d_in)
        secuencia_objetivo: Matrix     # (L_dec x d_in)
    ) -> Dict[str, Any]:
        """
        Flujo de inferencia completo (Forward Pass) siguiendo el diagrama:
        1. Input Embedding + Positional Encoding -> Encoder Stack -> Memoria Encoder
        2. Output Embedding + Positional Encoding -> Decoder Stack (con máscara causal y Cross-Attn)
        3. Linear Projection -> Sigmoide / Softmax -> Probabilidad de Siniestro y Clasificación
        """
        # ---------------------------------------------------------------------
        # FASES 1 y 2: ENCODER -> MEMORIA -> DECODER (extractor congelado)
        # ---------------------------------------------------------------------
        Z_dec = self._procesar_encoder_decoder(secuencia_historica, secuencia_objetivo)

        # ---------------------------------------------------------------------
        # FASE 3: CABEZAS LINEALES Y PROBABILIDADES
        # ---------------------------------------------------------------------
        # Tomamos la representación latente del último token generado por el decoder
        vector_latente_final = [Z_dec[-1]]  # (1 x d_model)

        # 3.1 Predicción de Probabilidad de Siniestro (Sigmoide)
        logit_riesgo_mat = multiplicar_matrices(vector_latente_final, self.W_head_riesgo)
        logit_riesgo = logit_riesgo_mat[0][0] + self.b_head_riesgo[0]
        probabilidad_siniestro = sigmoide(logit_riesgo)

        # 3.2 Clasificación de Niveles de Severidad (Softmax)
        logits_clases_mat = multiplicar_matrices(vector_latente_final, self.W_head_clases)
        logits_clases = [logits_clases_mat[0][c] + self.b_head_clases[c] for c in range(4)]
        exp_clases = [math.exp(c - max(logits_clases)) for c in logits_clases]
        sum_exp = sum(exp_clases)
        probs_clases = [round(e / sum_exp, 4) for e in exp_clases]

        # 3.3 Conteo estimado de accidentes (Regresión Lineal Positiva)
        conteo_mat = multiplicar_matrices(vector_latente_final, self.W_head_conteo)
        conteo_estimado = max(0.0, conteo_mat[0][0] + self.b_head_conteo[0])

        # Determinación de Punto Negro (Blackspot: umbral probabilístico 0.50)
        es_punto_negro = probabilidad_siniestro >= 0.50

        etiquetas_clases = ["Bajo", "Moderado", "Alto", "Crítico"]
        idx_clase_max = probs_clases.index(max(probs_clases))
        nivel_severidad = etiquetas_clases[idx_clase_max]

        # Recolectar matrices de atención para visualización didáctica en frontend
        atencion_encoder = self.encoder_layers[0].self_attn.ultimos_pesos_atencion
        atencion_cross = self.decoder_layers[0].cross_attn.ultimos_pesos_atencion

        return {
            "probabilidad_siniestro": round(probabilidad_siniestro, 4),
            "probabilidad_porcentaje": round(probabilidad_siniestro * 100, 2),
            "es_punto_negro": es_punto_negro,
            "nivel_severidad": nivel_severidad,
            "distribucion_clases": {
                "Bajo": probs_clases[0],
                "Moderado": probs_clases[1],
                "Alto": probs_clases[2],
                "Crítico": probs_clases[3]
            },
            "conteo_estimado_accidentes": round(conteo_estimado, 2),
            "matriz_atencion_encoder": atencion_encoder[0] if atencion_encoder else [],
            "matriz_atencion_cross": atencion_cross[0] if atencion_cross else [],
            "vector_latente": [round(x, 4) for x in vector_latente_final[0]]
        }


# ============================================================================
# INSTANCIA GLOBAL SINGLETON DEL MODELO
# ============================================================================
_MODELO_GLOBAL: Optional[TransformerSiniestrosCusco] = None

def obtener_modelo_transformer() -> TransformerSiniestrosCusco:
    """Retorna la instancia global del Transformer inicializado."""
    global _MODELO_GLOBAL
    if _MODELO_GLOBAL is None:
        _MODELO_GLOBAL = TransformerSiniestrosCusco(
            d_in=8,
            d_model=16,
            num_heads=2,
            d_ff=32,
            num_capas_enc=2,
            num_capas_dec=2,
            semilla=42
        )
    return _MODELO_GLOBAL
