# PrediCusco AI — App móvil Android (Capacitor)

APK Android nativa generada a partir de la web del proyecto. La inferencia del
Transformer corre **100% en el teléfono (offline)**: el modelo Python se portó a
JavaScript y sus pesos entrenados se exportaron a `www/modelo_pesos.json`.

## Características
- **Modelo on-device**: `www/modelo.js` reproduce exactamente el forward pass de
  `src/modelo_transformer.py` (verificado con paridad bit a bit frente a Python).
- **Ubicación en tiempo real**: Geolocation API (plugin `@capacitor/geolocation`
  + `navigator.geolocation`) → autoselecciona el sector vial más cercano por distancia.
- **Mapa en vivo**: Leaflet + OpenStreetMap (empaquetado en `www/leaflet/`, sin API key).
- **UI responsiva** con mapa de atención y severidad.

## Artefacto
- APK: `android/app/build/outputs/apk/debug/app-debug.apk`
  (copia con nombre amigable en la raíz del repo: `PrediCusco-AI.apk`).

## Requisitos de compilación (ya instalados en este equipo, portables, sin admin)
- Node.js + npm (Capacitor 6)
- JDK 17: `C:\Users\Lenovo\tools\jdk17\jdk-17.0.13+11`
- Android SDK: `C:\Users\Lenovo\tools\android-sdk` (platform 34, build-tools 34.0.0, platform-tools)

## Regenerar pesos y recompilar
```powershell
# 1) Exportar pesos del modelo entrenado a JS (desde la raíz del repo)
python exportar_pesos_js.py

# 2) Sincronizar assets web al proyecto Android
cd app_movil
npx cap copy android

# 3) Compilar el APK
$env:JAVA_HOME = "C:\Users\Lenovo\tools\jdk17\jdk-17.0.13+11"
$env:ANDROID_HOME = "C:\Users\Lenovo\tools\android-sdk"
cd android
.\gradlew.bat assembleDebug
```

## Instalar en el teléfono
1. Copia `PrediCusco-AI.apk` al celular (USB, Drive, WhatsApp, etc.).
2. Ábrelo; Android pedirá permitir "instalar apps de fuentes desconocidas" para esa app.
3. Al abrir, concede permiso de **ubicación** para el GPS en tiempo real.

> APK de depuración (firmada con la clave debug): sirve para instalar y demostrar.
> Para publicar en Play Store haría falta una build `release` firmada con una clave propia.
