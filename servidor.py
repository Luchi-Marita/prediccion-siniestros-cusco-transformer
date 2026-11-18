"""
Servidor Web HTTP y API REST en Python Puro (Standard Library Only)
Proyecto: Predicción de Siniestros Viales y Puntos Críticos en Cusco (SIS070 - IA - UAC)
Autor: Cátedra de Inteligencia Artificial - EPIS UAC

RESTRICCIÓN:
Implementado exclusivamente con la biblioteca estándar de Python (http.server, json, urllib, time).
Zero dependencias externas requeridas para su ejecución.
"""

import sys
import os
import json
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Dict, Any, List

# Asegurar importación de módulos internos desde src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset_cusco import (
    SECTORES_VIALES_CUSCO,
    ESTADISTICAS_OFICIALES_CUSCO,
    vectorizar_estado_trafico
)
from src.modelo_transformer import obtener_modelo_transformer
from src.evaluador import ejecutar_benchmark_completo


DIRECTORIO_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


class ManejadorPeticionesViales(BaseHTTPRequestHandler):
    """Manejador HTTP que sirve la interfaz web y la API REST del Transformer."""

    def _responder_json(self, datos: Any, codigo_estado: int = 200) -> None:
        """Serializa y envía una respuesta HTTP en formato JSON con cabeceras CORS."""
        cuerpo = json.dumps(datos, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(codigo_estado)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(cuerpo)

    def _responder_archivo(self, ruta_relativa: str, tipo_mime: str) -> None:
        """Sirve un archivo estático desde la carpeta web/."""
        ruta_completa = os.path.join(DIRECTORIO_WEB, ruta_relativa)
        if not os.path.exists(ruta_completa) or not os.path.isfile(ruta_completa):
            self.send_error(404, f"Archivo no encontrado: {ruta_relativa}")
            return

        with open(ruta_completa, "rb") as f:
            contenido = f.read()

        self.send_response(200)
        self.send_header("Content-Type", f"{tipo_mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(contenido)))
        self.end_headers()
        self.wfile.write(contenido)

    def do_OPTIONS(self) -> None:
        """Maneja preflight requests para CORS."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        """Enrutador de peticiones GET."""
        url_parseada = urlparse(self.path)
        ruta = url_parseada.path

        if ruta in ["/", "/index.html"]:
            self._responder_archivo("index.html", "text/html")
        elif ruta == "/style.css":
            self._responder_archivo("style.css", "text/css")
        elif ruta == "/app.js":
            self._responder_archivo("app.js", "application/javascript")
        elif ruta == "/api/sectores":
            self._responder_json(SECTORES_VIALES_CUSCO)
        elif ruta == "/api/estadisticas-cusco":
            self._responder_json(ESTADISTICAS_OFICIALES_CUSCO)
        elif ruta == "/api/metricas":
            try:
                res_benchmark = ejecutar_benchmark_completo(semilla=42)
                self._responder_json(res_benchmark)
            except Exception as e:
                self._responder_json({"error": str(e)}, 500)
        else:
            self.send_error(404, f"Ruta no encontrada: {ruta}")

    def do_POST(self) -> None:
        """Enrutador de peticiones POST."""
        url_parseada = urlparse(self.path)
        ruta = url_parseada.path

        if ruta == "/api/predecir":
            try:
                longitud_contenido = int(self.headers.get("Content-Length", 0))
                cuerpo_bytes = self.rfile.read(longitud_contenido)
                payload: Dict[str, Any] = json.loads(cuerpo_bytes.decode("utf-8"))

                # Iniciar cronómetro de inferencia
                t_inicio = time.perf_counter()

                # Obtener sector seleccionado
                sector_id = payload.get("sector_id", "SEC-01")
                sector_obj = next((s for s in SECTORES_VIALES_CUSCO if s["id"] == sector_id), SECTORES_VIALES_CUSCO[0])

                flujo = float(payload.get("flujo_vehicular", sector_obj["flujo_promedio_veh_hora"]))
                clima = str(payload.get("clima", "despejado"))
                calzada = str(payload.get("calzada", "seca"))
                hora = float(payload.get("hora", 18.0))
                dia_semana = int(payload.get("dia_semana", 5))
                velocidad = float(payload.get("velocidad_kmh", sector_obj["velocidad_diseno_kmh"]))

                # Construir secuencia histórica de 4 pasos temporales [t-3, t-2, t-1, t]
                secuencia_encoder = []
                for step in range(4):
                    hora_step = (hora - (3 - step) * 0.5) % 24.0
                    flujo_step = flujo * (0.85 + 0.05 * step)
                    vec = vectorizar_estado_trafico(
                        flujo_vehicular=flujo_step,
                        clima_str=clima,
                        calzada_str=calzada,
                        hora=hora_step,
                        dia_semana=dia_semana,
                        velocidad_kmh=velocidad,
                        factor_riesgo_sector=sector_obj["factor_riesgo_base"]
                    )
                    secuencia_encoder.append(vec)

                # Secuencia del decoder (shifted prompt)
                secuencia_decoder = [secuencia_encoder[-1]]

                # Ejecutar inferencia en el Transformer en Python puro
                transformer = obtener_modelo_transformer()
                resultado_modelo = transformer.forward(secuencia_encoder, secuencia_decoder)

                t_fin = time.perf_counter()
                latencia_ms = round((t_fin - t_inicio) * 1000.0, 2)

                # Ensamblar payload enriquecido
                respuesta = {
                    "exito": True,
                    "sector": sector_obj,
                    "parametros_entrada": {
                        "flujo_vehicular": flujo,
                        "clima": clima,
                        "calzada": calzada,
                        "hora": hora,
                        "dia_semana": dia_semana,
                        "velocidad_kmh": velocidad
                    },
                    "prediccion": resultado_modelo,
                    "latencia_ms": latencia_ms,
                    "marca_tiempo": time.strftime("%Y-%m-%d %H:%M:%S")
                }

                self._responder_json(respuesta)

            except Exception as e:
                self._responder_json({"exito": False, "error": str(e)}, 400)
        else:
            self.send_error(404, f"Ruta POST no encontrada: {ruta}")


def iniciar_servidor(puerto: int = 8000) -> None:
    """Inicia el servidor HTTP estándar de Python."""
    direccion = ("", puerto)
    servidor = HTTPServer(direccion, ManejadorPeticionesViales)
    print("=" * 75)
    print("  SISTEMA DE PREDICCIÓN DE SINIESTROS VIALES EN CUSCO - TRANSFORMER PURO")
    print("  Universidad Andina del Cusco - EPIS - Inteligencia Artificial (SIS070)")
    print("=" * 75)
    print(f"  -> Servidor HTTP activo en: http://localhost:{puerto}/")
    print(f"  -> API Endpoints:")
    print(f"     * GET  /api/sectores")
    print(f"     * GET  /api/estadisticas-cusco")
    print(f"     * GET  /api/metricas")
    print(f"     * POST /api/predecir")
    print("  Presione Ctrl+C para detener el servidor.")
    print("=" * 75)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nDeteniendo servidor...")
        servidor.server_close()
        print("Servidor detenido correctamente.")


if __name__ == "__main__":
    puerto_cmd = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    iniciar_servidor(puerto_cmd)
