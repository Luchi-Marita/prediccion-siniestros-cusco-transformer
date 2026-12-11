"""
Exportador de pesos del Transformer a JSON para la app móvil (inferencia on-device en JS).

Instancia el modelo EXACTO (semilla 42, con las cabezas entrenadas cargadas desde
'pesos_entrenados.json') y vuelca TODOS sus parámetros a 'app_movil/www/modelo_pesos.json'.
También exporta los sectores viales y las estadísticas a 'app_movil/www/datos.json'.

Así el JavaScript del APK reproduce el forward pass sin reimplementar el init aleatorio:
los pesos ya vienen resueltos desde Python y el resultado es bit a bit equivalente.

Uso:  python exportar_pesos_js.py   (desde la raíz del repositorio)
"""
import os
import json

from src.modelo_transformer import obtener_modelo_transformer
from src.dataset_cusco import SECTORES_VIALES_CUSCO, ESTADISTICAS_OFICIALES_CUSCO


def exportar_mha(mha):
    return {
        "W_Q": mha.W_Q,
        "W_K": mha.W_K,
        "W_V": mha.W_V,
        "W_O": mha.W_O,
        "b_O": mha.b_O,
    }


def exportar_ffn(ffn):
    return {
        "W_1": ffn.W_1,
        "b_1": ffn.b_1,
        "W_2": ffn.W_2,
        "b_2": ffn.b_2,
    }


def exportar_encoder_layer(capa):
    return {
        "self_attn": exportar_mha(capa.self_attn),
        "ffn": exportar_ffn(capa.ffn),
        "gamma_1": capa.gamma_1, "beta_1": capa.beta_1,
        "gamma_2": capa.gamma_2, "beta_2": capa.beta_2,
    }


def exportar_decoder_layer(capa):
    return {
        "masked_self_attn": exportar_mha(capa.masked_self_attn),
        "cross_attn": exportar_mha(capa.cross_attn),
        "ffn": exportar_ffn(capa.ffn),
        "gamma_1": capa.gamma_1, "beta_1": capa.beta_1,
        "gamma_2": capa.gamma_2, "beta_2": capa.beta_2,
        "gamma_3": capa.gamma_3, "beta_3": capa.beta_3,
    }


def main():
    m = obtener_modelo_transformer()

    pesos = {
        "config": {
            "d_in": m.d_in,
            "d_model": m.d_model,
            "num_heads": m.num_heads,
            "d_ff": m.d_ff,
            "num_capas_enc": m.num_capas_enc,
            "num_capas_dec": m.num_capas_dec,
        },
        "W_emb_enc": m.W_emb_enc, "b_emb_enc": m.b_emb_enc,
        "W_emb_dec": m.W_emb_dec, "b_emb_dec": m.b_emb_dec,
        "encoder_layers": [exportar_encoder_layer(c) for c in m.encoder_layers],
        "decoder_layers": [exportar_decoder_layer(c) for c in m.decoder_layers],
        "heads": {
            "W_head_riesgo": m.W_head_riesgo, "b_head_riesgo": m.b_head_riesgo,
            "W_head_clases": m.W_head_clases, "b_head_clases": m.b_head_clases,
            "W_head_conteo": m.W_head_conteo, "b_head_conteo": m.b_head_conteo,
        },
        "pesos_entrenados_cargados": getattr(m, "pesos_entrenados_cargados", False),
    }

    raiz = os.path.dirname(os.path.abspath(__file__))
    destino_dir = os.path.join(raiz, "app_movil", "www")
    os.makedirs(destino_dir, exist_ok=True)

    ruta_pesos = os.path.join(destino_dir, "modelo_pesos.json")
    with open(ruta_pesos, "w", encoding="utf-8") as f:
        json.dump(pesos, f, ensure_ascii=False)

    datos = {
        "sectores": SECTORES_VIALES_CUSCO,
        "estadisticas": ESTADISTICAS_OFICIALES_CUSCO,
    }
    ruta_datos = os.path.join(destino_dir, "datos.json")
    with open(ruta_datos, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False)

    print(f"OK -> {ruta_pesos}")
    print(f"OK -> {ruta_datos}")
    print(f"pesos_entrenados_cargados = {pesos['pesos_entrenados_cargados']}")
    print(f"sectores = {len(SECTORES_VIALES_CUSCO)}")


if __name__ == "__main__":
    main()
