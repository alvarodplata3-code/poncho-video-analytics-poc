# Memory - PoC Video Analytics Grupo Most

## Resumen del Proyecto

PoC de video analitica para Grupo Most (plataforma Poncho Compliance Solutions). Analisis automatizado de video de camaras CCTV en estaciones de servicio para detectar violaciones de seguridad industrial durante la descarga de combustible de camiones cisterna, usando Amazon Bedrock.

## Cliente

- Empresa: Grupo Most
- Producto: Poncho Compliance Solutions (https://poncho.grupomost.com/)
- Contacto: Lic. Guillermo F. Heroles, Director Comercial
- Industria: Compliance en seguridad industrial, operativa y medio ambiente
- Clientes de Poncho: Repsol, SEPSA, YPF
- Ubicacion: Buenos Aires, Argentina

## Escala del Proyecto

| Etapa | Alcance | Estaciones | Descargas/mes |
|-------|---------|------------|---------------|
| 1 | CABA + Provincia de Buenos Aires | 90 | 360 |
| 2 | Nacional (propias) | 130 | 520 |
| 3 | Nacional (abanderadas) | 1,500 | 6,000 |

---

## Bitacora Cronologica

### 2026-03-18 ~15:30 - Inicio del proyecto

**Contexto recibido:**
- Correo del cliente (correo_cliente.txt) solicitando PoC de video analitica para descarga de camiones
- PDF "algoritmos.pdf" con 2 checklists: descarga de camion (21 checks) y carga de vehiculos (23 checks)
- El PDF tenia una pagina sin texto extraible (pagina 2)

**Investigacion inicial:**
- Analice el sitio web de Poncho CS: plataforma de compliance para seguridad industrial
- Extraje el contenido del PDF con pypdf: dos columnas de KPIs para dos escenarios
- Identifique que el caso principal es descarga de camion cisterna

### 2026-03-18 ~15:35 - Decisiones de arquitectura

**Bedrock vs Rekognition:**
- Decidi usar Bedrock (modelos multimodales con vision) en lugar de Rekognition
- Razon: los KPIs requieren razonamiento contextual ("camion calzado con tacos?", "manguera de vapor con conexion a tierra?") que Rekognition no puede resolver
- Rekognition solo detecta objetos genericos y PPE basico

**Pipeline de 3 capas:**
- Propuse pipeline: OpenCV (filtro estatico) -> Nova 2 Lite (triage) -> Claude Sonnet (analisis)
- Objetivo: reducir costos enviando solo frames relevantes al modelo mas caro

**Streaming vs video grabado:**
- Para la PoC: video grabado (archivos mp4)
- Para produccion: Kinesis Video Streams con camaras DAHUA (RTSP)

### 2026-03-18 ~15:46 - Seleccion de modelos

**Consulta de modelos disponibles en Bedrock:**
- Busque documentacion actualizada porque mis datos estaban desactualizados
- Descubri modelos nuevos: Claude Sonnet 4.6, Nova 2 Lite, TwelveLabs Pegasus 1.2

**Evaluacion de TwelveLabs Pegasus:**
- Atractivo porque procesa video directamente (hasta 1 hora)
- Descartado: prompt max 2K tokens, output max 4K tokens - insuficiente para 21 checks detallados
- Podria servir como complemento pero no como motor principal

**Seleccion final:**
- Triage: Amazon Nova 2 Lite (context 1M, output 64K, costo bajo)
- Analisis: Claude Sonnet 4.6 (context 1M, output 64K, mejor en instrucciones estructuradas)

### 2026-03-18 ~16:03 - Construccion del proyecto

**Archivos creados:**
- src/models.py - Modelos Pydantic (CheckResult, FrameAnalysis, SessionReport)
- src/prompts.py - Prompts + 21 checks descarga + 23 checks carga
- src/analyzer.py - Pipeline 3 capas con run_pipeline()
- src/notifier.py - Alertas SNS + datos de semaforo
- app.py - Dashboard Streamlit con dark theme
- scripts/cost_calculator.py - Calculadora de costos por etapa
- config/config.yaml - Configuracion
- requirements.txt - Dependencias

### 2026-03-18 ~16:12 - Videos de prueba

**Video 1 - POV conductor (descartado para demo):**
- URL: https://www.youtube.com/watch?v=xU6i5EFTH-Y
- "Fuel Tanker Delivery in 4K" - POV desde cabina del camion
- Problema: no es CCTV fijo, OpenCV no filtra nada, modelo dice "no aplica" porque camion esta en transito
- Archivo: samples/descarga_combustible_sample.mp4

**Video 2 - Carga en deposito Greenergy (bueno):**
- URL: https://www.youtube.com/watch?v=-1XcvJ1Meus
- "Safe loading of a Fuel Tanker" - 2:19 min, deposito en Plymouth UK
- Resultados: 8 checks cumple, 1 falla (camion no en sentido escape), 11 no visible
- Detecto EPP correcto (casco azul, chaleco, guantes, orejeras), paneles ARM 1/ARM 2, placa DG64 VPX
- Archivo: samples/safe_loading_fuel_tanker.mp4

**Video 3 - Descarga en estacion real (el mejor):**
- URL: https://www.youtube.com/watch?v=YCk5tMieEUM
- "A Gas Truck Delivering Fuel at a Gas Station" - 17 min, estacion Caltex
- Resultados: multiples violaciones reales detectadas (sin casco, mangueras en suelo, personas cruzando)
- Este es el video principal para pruebas y demo
- Archivo: samples/gas_truck_unloading_station.mp4

### 2026-03-18 ~16:15 - Primera prueba con Bedrock

**Problema: model ID incorrecto para Claude Sonnet 4.6**
- Use `us.anthropic.claude-sonnet-4-6-20250514-v1:0` (inventado)
- Error: ValidationException - model identifier is invalid
- Solucion: consulte `bedrock list-foundation-models` y el ID correcto es `anthropic.claude-sonnet-4-6` (cross-region: `us.anthropic.claude-sonnet-4-6`)

**Prueba exitosa con video 2 (Greenergy):**
- Nova 2 Lite: filtro 1 de 7 frames (pantalla de titulo del video)
- Claude Sonnet: evaluo 21 checks correctamente, detecto EPP, paneles, placa del camion

**Prueba exitosa con video 3 (estacion Caltex):**
- OpenCV filtro 2 de 6 frames (33%)
- Detecto: operario sin casco (gorra de tela), mangueras en suelo, persona acercandose a zona de riesgo, conos naranjas

### 2026-03-18 ~18:07 - Mejoras al dashboard

**Limite de upload de Streamlit:**
- Problema: limite default de 200MB para upload de video
- Solucion: creado .streamlit/config.toml con maxUploadSize = 1024

### 2026-03-18 ~18:54 - Prueba 1 completa (video 17 min)

**Problemas identificados:**
1. Tiempo de analisis mayor que duracion del video (517s vs 1065s del video)
2. Sin metricas de tiempo ni costo en el dashboard
3. Resumen por lote innecesario (parrafo largo en cada lote)

**Cambios realizados:**
- Paralelizacion con ThreadPoolExecutor (5 workers) para triage y analisis
- Agregado tracking de tiempo por etapa y costo estimado al dashboard
- Eliminado resumen por lote del prompt (reduce tokens de output)
- Agregados campos a SessionReport: tiempo_total_seg, tiempo_extraccion_seg, etc.

### 2026-03-18 ~18:57 - Precios de Bedrock

**Problema: precios estimados incorrectos para Nova 2 Lite**
- Tenia: $0.06/$0.24 por 1M tokens (extrapolacion de Nova Lite gen 1)
- Real: $0.30/$2.50 por 1M tokens (5x mas caro de lo estimado)
- Claude Sonnet 4.6: $3.00/$15.00 confirmado (igual a Sonnet 4 y 4.5)
- Fuente: precios proporcionados por el usuario desde la pagina de pricing de Bedrock

**Impacto:** El costo de Nova subio pero sigue siendo <4% del costo total (Claude domina ~96%)

### 2026-03-18 ~19:13 - Prueba 1 con resultados guardados

**Resultados (results/prueba_1.json):**
- 533 frames, OpenCV filtro 395 (74%), triage filtro 1, analizados 137
- Score: 50%, tiempo: 517s, costo: $2.10
- 6 alertas criticas: EPP, celular, mangueras, personas no autorizadas, extinguidor

### 2026-03-18 ~19:25 - Logging de latencias

**Necesidad:** Saber si el tiempo se debe a latencia del modelo o throttling de Bedrock

**Cambios:**
- Agregado api_latency_seg a FrameAnalysis y TriageResult
- Agregado triage_latencies_seg y analysis_latencies_seg a SessionReport
- Agregado api_errors a SessionReport (con tipo de excepcion)
- Dashboard muestra avg/min/max latencia por modelo y conteo de errores

### 2026-03-18 ~19:40 - Prueba 2 (results/prueba_2.json)

**Resultados con logging de latencias:**
- Claude: avg 43.0s, min 35.2s, max 51.2s (35 llamadas)
- Nova: avg 3.3s, min 2.0s, max 5.5s (138 llamadas)
- 0 errores de API (sin throttling)
- Tiempo total: 450s (mejora vs 517s de prueba 1 por paralelizacion)
- Score: 40% (DC05 guantes y DC07 tacos cambiaron vs prueba 1)

**Conclusion clave:** El cuello de botella es la latencia de Claude (~43s por llamada con 4 imagenes 1080p), no throttling.

### 2026-03-18 ~19:49 - Prueba 3 (results/prueba_3.json)

**Comparacion con prueba 2 (mismo video, misma config):**
- Tiempos identicos: 452s vs 450s
- Latencias identicas: Claude avg 43.3s vs 43.0s
- 0 errores en ambas
- Score: 50% vs 40% - 2 checks cambiaron (DC05 guantes, DC07 tacos)
- 19 de 21 checks (90%) consistentes entre ejecuciones

**Conclusion:** Pipeline reproducible en performance. Variabilidad en checks de baja confianza (guantes, tacos) por ambiguedad visual.

### 2026-03-18 ~19:36 - Analisis del pipeline

**Hallazgo critico sobre el triage:**
- Nova 2 Lite solo filtro 1 de 138 frames (0.7%) en todas las pruebas
- OpenCV ya filtra los frames estaticos (74%), los restantes tienen actividad
- El triage agrega 95-100s de tiempo y $0.075 de costo sin valor real
- Recomendacion: omitir triage para camaras fijas en zona de descarga

**Guia de parametros documentada:**
- Intervalo 2s->4s: -50% tiempo y costo, impacto minimo en calidad
- Omitir triage: -100s tiempo, sin impacto en calidad
- Combinados: ~3 min en vez de ~8.5 min para video de 17 min

---

## Model IDs Verificados (Bedrock us-east-1)

- Triage: `us.amazon.nova-2-lite-v1:0` (Amazon Nova 2 Lite)
- Analisis: `us.anthropic.claude-sonnet-4-6` (Claude Sonnet 4.6)

## Precios Verificados (marzo 2026)

| Modelo | Input/1M tokens | Output/1M tokens |
|--------|----------------|-----------------|
| Nova 2 Lite | $0.30 | $2.50 |
| Claude Sonnet 4.6 | $3.00 | $15.00 |
| S3 Standard | $0.023/GB/mes | - |

## Estructura del Proyecto

```
.
├── app.py                      # Dashboard Streamlit
├── requirements.txt
├── memory.md                   # Este archivo
├── README.md                   # Documentacion de uso
├── .streamlit/config.toml      # Config Streamlit (upload 1GB)
├── config/config.yaml          # Config del pipeline
├── docs/ARCHITECTURE.md        # Documento de arquitectura completo
├── results/
│   ├── prueba_1.json           # Primera prueba (sin latencias)
│   ├── prueba_2.json           # Con latencias, 0 errores
│   └── prueba_3.json           # Reproducibilidad, 90% consistente
├── samples/
│   ├── descarga_combustible_sample.mp4  # POV conductor (menos util)
│   ├── safe_loading_fuel_tanker.mp4     # Greenergy UK (EPP correcto)
│   └── gas_truck_unloading_station.mp4  # Caltex (violaciones reales)
├── scripts/cost_calculator.py
└── src/
    ├── __init__.py
    ├── analyzer.py             # Pipeline 3 capas con concurrencia
    ├── models.py               # Pydantic models con latencias
    ├── notifier.py             # Alertas SNS + semaforos
    └── prompts.py              # Prompts + checklists
```

## Pendientes

- [ ] Probar con intervalo 4s para comparar tiempo vs calidad
- [ ] Probar con triage desactivado para confirmar ahorro
- [ ] Obtener video real del cliente (camaras DAHUA CCTV fijas)
- [ ] Ajustar prompts segun feedback de operadores del cliente
- [ ] Evaluar umbral de confianza minimo para checks ambiguos
- [ ] Disenar integracion con API de Poncho CS
- [ ] Evaluar tier Flex de Bedrock (50% descuento) para procesamiento batch
- [ ] Solicitar aumento de quotas de Bedrock si se necesita mas concurrencia
- [ ] Agregar resultados de pruebas adicionales a docs/ARCHITECTURE.md

### 2026-03-19 ~10:50 - Prueba con Nova 2 Lite como modelo de analisis

**Objetivo:** Evaluar si Nova 2 Lite puede reemplazar a Claude Sonnet para reducir costos.

**Resultados (results/prueba_nova2lite.json):**

| Metrica | Claude Sonnet 4.6 | Nova 2 Lite | Diferencia |
|---------|-------------------|-------------|------------|
| Tiempo total | 452s (7.5 min) | 120s (2.0 min) | 3.8x mas rapido |
| Latencia/llamada | 43.3s avg | 9.9s avg | 4.4x mas rapido |
| Costo | $2.10 | $0.29 | 7.2x mas barato |
| Score compliance | 50% | 65% | +15pp |
| Errores JSON | 0 | 1 (lote perdido) | Nova menos confiable |

**Hallazgos:**
- Nova detecta las mismas violaciones criticas (casco, celular, mangueras)
- Pero es menos conservador: marca como "cumple" checks que Claude marca como "no_visible" (material absorbente, extinguidor, conexion a tierra)
- 1 error de JSON parsing (lote 6) - Nova menos consistente en output estructurado
- Evidencia descriptiva mas corta y menos detallada

**Conclusion:** Nova viable para monitoreo rutinario de alto volumen. Claude para auditorias formales. Ofrecer ambos tiers al cliente.

### 2026-03-19 ~14:36 - Investigacion exhaustiva de estrategias alternativas

**Estrategias evaluadas:**

1. **Nuestra actual (Frames + LLM via Converse API)** - Funciona, probada, pero compleja
2. **Amazon Bedrock Data Automation (BDA)** - Servicio managed para video, blueprints custom, bounding boxes nativos, $0.050/min
3. **Amazon Rekognition** - PPE detection nativo, Custom Labels, streaming via Kinesis
4. **Hibrido Rekognition + LLM** - Mejor de ambos mundos pero mas complejo
5. **Nova Pro/Premier con video nativo** - Pipeline mas simple, menos control

**Hallazgo clave: BDA con video blueprints es potencialmente la mejor opcion para produccion.**
- No necesita OpenCV, frame extraction, ni batching
- Bounding boxes nativos con entidades
- Procesamiento async
- Precio comparable (~$2.00 para 40 min)

### 2026-03-19 ~14:40 - Intento de prueba con BDA

**Recursos creados:**
- Bucket S3: poncho-video-analytics-poc-alvarodp
- Video subido: s3://poncho-video-analytics-poc-alvarodp/input/video-1.mov
- Blueprint: arn:aws:bedrock:us-east-1:585008053526:blueprint/613766383091 (fuel-compliance-v3)
- Proyecto (consola): arn:aws:bedrock:us-east-1:585008053526:data-automation-project/a37f9f1bf00f (GrowlatPOC)

**Profile ARN correcto:** arn:aws:bedrock:us-east-1:aws:data-automation-profile/us.data-automation-v1

**Problema:** AccessDeniedException al invocar BDA programaticamente. El profile ARN es valido (no da "invalid") pero el servicio rechaza el acceso. Se agregaron permisos IAM pero el error persiste. Probablemente requiere habilitacion/aceptacion de terminos desde la consola de Bedrock, o un service-linked role que no se creo automaticamente.

**Estado:** Pendiente de resolver desde la consola de Bedrock. La configuracion programatica de BDA para video es compleja y la documentacion no es clara para este caso.

**Policy IAM agregada al usuario AdminCLI:** BDAInvokeAccess (bedrock:InvokeDataAutomation*, bedrock:GetDataAutomation*, etc.)

---

## Pendientes Actualizados

- [ ] Resolver acceso a BDA desde consola y probar video con blueprint de compliance
- [ ] Comparar resultados BDA vs nuestra estrategia actual
- [ ] Probar con intervalo 4s para comparar tiempo vs calidad
- [ ] Obtener video real del cliente (camaras DAHUA CCTV fijas)
- [ ] Ajustar prompts segun feedback de operadores del cliente
- [ ] Evaluar umbral de confianza minimo para checks ambiguos
- [ ] Disenar integracion con API de Poncho CS
- [ ] Evaluar tier Flex de Bedrock (50% descuento) para procesamiento batch
- [ ] Limpiar recursos AWS creados para pruebas (blueprints, proyectos BDA)

### 2026-03-19 ~15:15 - Requerimiento confirmado: Near Real-Time

**El cliente requiere análisis near real-time, no solo batch post-descarga.**

Esto cambia decisiones clave:

1. **BDA descartado para el flujo principal** - es async/batch, no sirve para alertas inmediatas. Puede servir para reportes mensuales de auditoría.

2. **Nuestra estrategia de 1 pasada (frames + checklist directo) es la correcta** - no separar en transcript + análisis porque agrega latencia.

3. **Nova 2 Lite es el modelo preferido para near real-time** - 10s por llamada vs 43s de Claude. Alerta en ~15s vs ~50s.

4. **Arquitectura de producción confirmada:**
```
Cámara DAHUA (RTSP) → Kinesis Video Streams → Lambda (frame cada 2-4s)
    → Bedrock Converse API (Nova 2 Lite) → si violación → SNS → celular supervisor
```

5. **Blog de referencia encontrado:** https://aws.amazon.com/blogs/machine-learning/video-security-analysis-for-privileged-access-management-using-generative-ai-and-amazon-bedrock/
   - Valida nuestra estrategia de frames + LLM como patrón reconocido por AWS
   - Usan Step Functions + Lambda + S3 + DynamoDB + Bedrock + Streamlit
   - Diferencia: ellos hacen 2 etapas (transcript + análisis) porque no necesitan real-time

**Implicaciones para la PoC:**
- La demo con Streamlit sigue siendo válida para mostrar el concepto
- Para producción, el pipeline debe ser event-driven (Kinesis → Lambda → Bedrock → SNS)
- Nova 2 Lite como modelo principal (costo-efectivo + rápido), Claude como opción para auditorías formales
- El approach de 2 etapas del blog NO aplica para este caso por el requerimiento de latencia

### 2026-03-19 ~15:17 - Correccion: ambos modelos siguen siendo validos

**Claude Sonnet NO se descarta del flujo near real-time.** 43 segundos de latencia sigue siendo aceptable para una descarga de 40 minutos.

**Estrategia de modelos para produccion:**

| Escenario | Modelo | Latencia | Costo | Justificacion |
|-----------|--------|----------|-------|---------------|
| Alertas inmediatas (near real-time) | Nova 2 Lite | ~10s | $0.29/video | Velocidad y costo |
| Alertas inmediatas (alta precision) | Claude Sonnet 4.6 | ~43s | $2.10/video | Precision y 0 errores JSON |
| Reporte mensual de auditoria (batch) | Claude Sonnet 4.6 o BDA | Minutos | Variable | Detalle y confiabilidad |

La decision de modelo es configurable en el codigo. El cliente elige segun su prioridad (costo vs precision). Ambos son viables para near real-time en el contexto de descargas de 40 minutos.

### 2026-03-19 ~15:22 - Optimizacion: batch size 4 -> 20

**Hallazgo:** Claude Sonnet 4.6 soporta hasta 100 imagenes por request (no 20 como Claude 3). El blog de referencia usaba 20 por limitacion de Claude 3.

**Pruebas realizadas:**

| Batch size | Lotes | Tiempo | Costo | Errores | Resultado |
|-----------|-------|--------|-------|---------|-----------|
| 4 (anterior) | 35 | 452s (7.5 min) | $2.10 | 0 | OK |
| 20 | 7 | 155s (2.6 min) | $0.81 | 0 | OK - sweet spot |
| 50 | 3 | 374s | $0.67 | 2 timeouts | Demasiado grande |

**Batch 20 es el nuevo default:**
- 3x mas rapido que batch 4
- 2.6x mas barato (menos overhead de prompt repetido)
- 0 errores
- Mismo score de compliance

**Cambios realizados:**
- app.py: slider default 4 -> 20, rango 1-30
- config.yaml: batch_size 4 -> 20
- analyzer.py: timeout de boto3 aumentado a 300s para soportar lotes grandes

### 2026-03-19 ~16:24 - Modo Near Real-Time agregado al dashboard

**Cambios en app.py:**
- Agregado selector de modo: "Batch (post-descarga)" vs "Near Real-Time"
- Modo Near Real-Time simula procesamiento incremental:
  - Badge LIVE pulsante
  - Frame actual del video se actualiza conforme avanza el analisis
  - Semaforos se actualizan en vivo conforme llegan resultados de cada lote
  - Score de compliance se recalcula incrementalmente
  - Event log estilo terminal con alertas en rojo, OK en verde
  - Metricas de latencia y progreso en tiempo real
- Sidebar muestra diagrama de arquitectura segun el modo seleccionado
- Modo Batch mantiene funcionalidad anterior intacta
- skip_triage default cambiado a True (recomendacion basada en pruebas)

### 2026-03-20 ~04:00 - Prueba de batch sizes para Near Real-Time

**Objetivo:** Validar batch_size optimo para near RT donde la prioridad es latencia de alerta, no throughput.

**Prueba:** Primeros 5 min del video (76 frames -> 25 despues de OpenCV). Batch sizes 3, 5, 10.

**Resultados:**

| BS | Lat avg | Lat max | Peor caso alerta | Score | Costo | Errores |
|----|---------|---------|-----------------|-------|-------|---------|
| 3 | 45.1s | 61.8s | 68s | 73% | $0.49 | 0 |
| **5** | **40.3s** | **41.0s** | **51s** | **82%** | **$0.31** | **0** |
| 10 | 60.7s | 74.9s | 95s | 73% | $0.24 | 0 |

**Hallazgos:**
- Batch 5 tiene la latencia mas baja Y mas consistente (varianza minima)
- Batch 3 NO es mas rapido que 5 - menos contexto visual = respuestas mas lentas y variables
- Batch 10 sube a 60-75s por llamada, peor caso alerta ~95s
- Batch 5 detecta mas checks correctamente (82% vs 73%)
- DC08 y DC14 son FALLA consistente en los 3 (violaciones reales)

**Defaults actualizados:**
- Near RT: batch_size=5 (latencia ~51s peor caso)
- Batch: batch_size=20 (costo optimo)
- Frame interval: 2s (ambos modos)
- OpenCV threshold: 0.02 (ambos modos)
- skip_triage: True (ambos modos)

**Archivos modificados:**
- app.py: batch_size dinamico segun modo (5 para NRT, 20 para batch)
- config/config.yaml: separado en secciones batch y near_realtime

### 2026-03-27 ~10:00 - Nuevo requerimiento: bounding boxes sobre video

**Contexto:** El cliente envio video de referencia de Infinity Neural (Upon Group) - solucion competidora que muestra bounding boxes en tiempo real sobre CCTV de estacion de servicio. El cliente confirmo que bounding boxes sobre video es un requerimiento competitivo.

**Video de referencia:** referencias/demo video analitica.mp4 (5.1 min, 848x478)
- Infinity Neural: object detection con bounding boxes, panel de compliance lateral (OK/NC), zone detection, multi-bay monitoring
- Checks que monitorea: Cones, Posts, Headlights, Earthing bag, Fire extinguisher, Drip Bucket
- Camara: AXE-PLRM-CORS BONPLAND, 15-Descarga, 2025-07-01

**Feedback del cliente:**
1. Near real-time es prioridad - alertas inmediatas para cancelar operacion si falta elemento critico
2. Checklist del sistema debe mapear 1:1 con checklist manual del supervisor
3. Integracion con Poncho para guardar evidencia de auditoria
4. Bounding boxes sobre video = requerimiento (presion competitiva de Infinity Neural)

### 2026-03-27 ~09:30 - Investigacion exhaustiva de opciones para bounding boxes

**Opciones evaluadas:**

| Opcion | Entrenamiento | Latencia/frame | Precision bbox | Viabilidad NRT |
|--------|--------------|----------------|----------------|----------------|
| Nova 2 Lite (bbox nativo) | Ninguno | ~10s/batch | Aproximada | No (lento) |
| Claude Sonnet (coordenadas) | Ninguno | ~43s/batch | Aproximada | No (lento) |
| Rekognition DetectLabels | Ninguno | ~200-500ms | Buena (comunes) | Marginal |
| Rekognition PPE | Ninguno | ~200-500ms | Buena (PPE) | Marginal |
| YOLO-World (SageMaker) | Ninguno (open-vocab) | ~26-50ms | Alta | Si |
| Grounding DINO (SageMaker) | Ninguno (open-vocab) | ~200-400ms | Muy alta | Marginal |
| Florence-2 (SageMaker) | Ninguno (open-vocab) | ~100-200ms | Alta | Marginal |
| BDA con OSOD | Ninguno (open-vocab) | Async | Alta | No (batch) |
| Rekognition Custom Labels | Si (~250 img/clase) | ~100ms | Muy alta | Si |

**Hallazgo clave:** Nova 2 Lite y Nova Pro tienen bounding box detection nativo (escala [0,1000]). Pero la latencia de LLMs no permite overlay fluido sobre video.

**Decision:** YOLO-World es la mejor opcion para bounding boxes en tiempo real. Grounding DINO es mas preciso pero demasiado lento para video.

### 2026-03-27 ~10:00 - Pruebas de YOLO-World (yolov8s-worldv2)

**Prueba 1: Objetos simples en video-1.mov (1080p diurno)**

| Objeto | Confianza | Resultado |
|--------|-----------|-----------|
| safety cone | 0.65-0.80 | Detecta correctamente todos los conos |
| fuel tanker truck | 0.75-0.84 | Detecta correctamente |
| person | 0.60-0.88 | Detecta operario y personas al fondo |
| car | 0.43-0.65 | Detecta correctamente |

**Prueba 2: Checks contextuales**
- "person without helmet": 0.41 - FUNCIONA, detecto personas sin casco
- "fuel hose" / "orange hose" / "hose" / "pipe" / "rubber hose" / "tube on the ground" / "flexible pipe": NINGUNA variacion detecta la manguera naranja (7 prompts probados, 0 detecciones)
- "hazmat diamond placard": No detecta
- "fire extinguisher": No detecta (no visible en frames probados)
- "grounding cable", "earthing bag", "drip bucket", "wheel chock": No detecta

**Prueba 3: CCTV nocturno (frame de Infinity Neural con overlays)**
- Solo detecto truck (0.36) y car (0.23) con baja confianza
- NOTA: frame tenia UI overlay de Infinity Neural que probablemente confundio al modelo - no es prueba justa

**Latencia en CPU (MacBook):** 90-170ms por frame (en GPU SageMaker seria ~26-50ms)

**Conclusion:**
- YOLO-World zero-shot cubre objetos genericos (conos, camion, personas, autos) con buena precision
- NO detecta objetos de dominio especifico (manguera, hazmat placard, earthing bag, grounding cable, drip bucket)
- Para objetos especificos: Claude Sonnet sigue siendo necesario (checks contextuales)
- Para produccion con CCTV nocturno: probablemente necesitara fine-tuning con datos reales del cliente

**Arquitectura hibrida confirmada:**
```
Frame → YOLO-World (~30ms, GPU) → bounding boxes: conos, camion, personas, autos
      → Rekognition PPE (~200ms) → bounding boxes: casco, chaleco, guantes
      → Claude Sonnet (~40s/batch) → 21 checks contextuales + panel compliance
      → Merge → overlay video + panel OK/NC + alertas SNS
```

### 2026-03-27 ~10:30 - Integracion YOLO-World en dashboard Streamlit

**Archivos creados:**
- src/detector.py - Wrapper YOLO-World (load_model, detect, draw_detections, detect_and_draw)

**Archivos modificados:**
- app.py - Modo NRT reescrito: video streaming frame a frame con YOLO-World + Claude

**Cambios en modo Near Real-Time:**
- Ya no extrae frames por adelantado - lee video frame a frame con cv2.VideoCapture (simula streaming)
- Cada frame pasa por YOLO-World (~72ms en CPU) para bounding boxes en vivo
- Filtro OpenCV inline (descarta frames estaticos)
- Cada batch_size frames, envia a Claude para checks contextuales
- Panel de compliance se actualiza conforme llegan resultados de Claude
- Nuevo slider: "Confianza YOLO-World" (0.05-0.50, default 0.15)
- Eliminado slider de "Velocidad de simulacion" (ya no se simula, se procesa en tiempo real)
- Nuevo indicador: "Objetos YOLO-World" (conteo de detecciones por frame)

**Modelo YOLO-World:**
- yolov8s-worldv2 (338MB)
- Clases: safety cone, fire extinguisher, fuel tanker truck, person, car, hard hat, high visibility vest
- Singleton cacheado (primera carga ~10s, luego ~72ms/frame en CPU)
- Colores por clase para bounding boxes

**Pendiente:**
- [ ] Probar el dashboard completo con video-1.mov
- [ ] Agregar Rekognition PPE como capa adicional
- [ ] Evaluar si agregar mas clases a YOLO-World mejora deteccion
- [ ] Considerar fine-tuning para CCTV nocturno cuando tengamos datos del cliente

### 2026-03-27 ~12:00 - Nuevo requerimiento del cliente: bounding boxes + video de referencia competidor

**Video de referencia recibido:** referencias/demo video analitica.mp4 (5.1 min, 848x478)
- Solucion de Infinity Neural (Upon Group - upongroup.com)
- Object detection con bounding boxes en tiempo real sobre CCTV de estacion de servicio
- Panel de compliance lateral (OK/NC) con 7 checks: Cones, Posts, Headlights, Earthing bag, Fire extinguisher, Drip Bucket
- Zone detection (poligono verde delimitando area de descarga)
- Multi-bay monitoring (indicadores bn, ln, rn, gn, tn, rn, nn)
- Camara: AXE-PLRM-CORS BONPLAND, 15-Descarga, 2025-07-01
- GDPR Compliant badge

**Feedback del cliente (preguntas y respuestas):**
1. Near real-time es prioridad absoluta - alertas inmediatas para cancelar operacion si falta elemento critico de seguridad
2. Checklist del sistema debe mapear 1:1 con checklist manual del supervisor de playa
3. Integracion con Poncho para guardar evidencia de auditoria
4. Bounding boxes sobre video = requerimiento competitivo (Infinity Neural lo muestra, sin esto quedamos en desventaja)

### 2026-03-27 ~09:30 - Investigacion exhaustiva de opciones para bounding boxes

**Opciones evaluadas (10 alternativas):**

| Opcion | Entrenamiento | Latencia/frame | Precision bbox | Viabilidad NRT |
|--------|--------------|----------------|----------------|----------------|
| Nova 2 Lite (bbox nativo) | Ninguno | ~10s/batch | Aproximada | No (lento) |
| Claude Sonnet (coordenadas) | Ninguno | ~43s/batch | Aproximada | No (lento) |
| Rekognition DetectLabels | Ninguno | ~200-500ms | Buena (comunes) | Marginal |
| Rekognition PPE | Ninguno | ~200-500ms | Buena (PPE) | Marginal |
| **YOLO-World (SageMaker)** | **Ninguno (open-vocab)** | **~26-50ms** | **Alta** | **Si** |
| Grounding DINO (SageMaker) | Ninguno (open-vocab) | ~200-400ms | Muy alta | Marginal |
| Florence-2 (SageMaker) | Ninguno (open-vocab) | ~100-200ms | Alta | Marginal |
| BDA con OSOD | Ninguno (open-vocab) | Async | Alta | No (batch) |
| Rekognition Custom Labels | Si (~250 img/clase) | ~100ms | Muy alta | Si |
| YOLO custom (SageMaker) | Si (~500+ img/clase) | ~20ms | Muy alta | Muy alta |

**Hallazgos clave:**
- Nova 2 Lite tiene bounding box detection nativo (escala [0,1000]) pero latencia de LLM no permite overlay fluido
- Grounding DINO es mas preciso pero 8-15x mas lento que YOLO-World, no viable para real-time
- BDA tiene OSOD integrado (blog AWS sept 2025) pero es async y tuvimos problemas de acceso
- YOLO-World es el sweet spot: zero-shot, ~26ms/frame, open vocabulary, facil deploy en SageMaker

**Decision: YOLO-World como capa visual + Claude como capa de inteligencia**

### 2026-03-27 ~10:00 - Pruebas de YOLO-World (yolov8s-worldv2)

**Modelo:** yolov8s-worldv2 (338MB), descargado de Ultralytics
**Latencia en CPU (MacBook):** 90-170ms por frame (primera carga ~10s, luego ~72ms cached)

**Prueba 1: Objetos simples en video-1.mov (1080p diurno)**

| Objeto | Confianza | Resultado |
|--------|-----------|-----------|
| safety cone | 0.65-0.80 | Detecta correctamente todos los conos |
| fuel tanker truck | 0.75-0.84 | Detecta correctamente |
| person | 0.60-0.88 | Detecta operario y personas al fondo |
| car | 0.43-0.65 | Detecta correctamente |

**Prueba 2: Checks contextuales**
- "person without helmet": 0.41 - FUNCIONA, detecto personas sin casco correctamente
- "fuel hose" / "orange hose" / "hose" / "pipe" / "rubber hose" / "tube on the ground" / "flexible pipe": 7 variaciones probadas, 0 detecciones. La manguera naranja ocupa un tercio del frame y YOLO-World no la ve.
- "hazmat diamond placard", "fire extinguisher", "grounding cable", "earthing bag", "drip bucket", "wheel chock": No detecta

**Prueba 3: CCTV nocturno (frame de Infinity Neural con overlays de UI)**
- Solo detecto truck (0.36) y car (0.23) con baja confianza
- NOTA: frame tenia UI overlay de Infinity Neural que probablemente confundio al modelo - no es prueba justa

**Conclusion de pruebas:**
- YOLO-World zero-shot cubre objetos genericos (conos, camion, personas, autos) con buena precision
- NO detecta objetos de dominio especifico (manguera, hazmat placard, earthing bag, grounding cable, drip bucket)
- Para objetos especificos: Claude Sonnet sigue siendo necesario (checks contextuales)
- Para produccion con CCTV nocturno: probablemente necesitara fine-tuning con datos reales del cliente

### 2026-03-27 ~10:30 - Integracion YOLO-World en dashboard Streamlit

**Archivos creados:**
- src/detector.py - Wrapper YOLO-World (load_model, detect, draw_detections, detect_and_draw)
  - Clases: safety cone, fire extinguisher, fuel tanker truck, person, car, hard hat, high visibility vest
  - Colores distintos por clase para bounding boxes
  - Singleton cacheado (primera carga ~10s, luego ~72ms/frame en CPU)

**Archivos modificados:**
- app.py - Modo NRT completamente reescrito para streaming con YOLO-World + Claude

**Cambios principales en modo Near Real-Time:**
1. Video se lee frame a frame con cv2.VideoCapture (simula streaming RTSP)
2. Dos loops separados corriendo en paralelo:
   - Loop rapido (YOLO-World): cada frame mostrado, ~72ms, overlay visual continuo
   - Loop lento (Claude): cada batch de N frames, ~40s, actualiza panel de compliance
3. Claude corre en ThreadPoolExecutor (background) para que video no se pause
4. Control de velocidad de reproduccion: 1x (tiempo real), 2x, 5x, 10x, Max
5. Filtro OpenCV inline (descarta frames estaticos sin interrumpir el flujo)

**Nuevos controles en sidebar:**
- "Velocidad de reproduccion" (1x, 2x, 5x, 10x, Max)
- "Confianza YOLO-World" (0.05-0.50, default 0.15)
- Eliminado slider de "Velocidad de simulacion" (ya no se simula)

**Nuevos indicadores:**
- "Objetos YOLO-World" (conteo de detecciones por frame)
- "Fase Actual" con color de la fase

### 2026-03-27 ~11:30 - Cambio de paradigma: compliance until proven otherwise

**Concepto:** El sistema es un buscador de no-compliance. Todo es compliance hasta que se alerte lo contrario.
- Los 21 checks arrancan en verde con "[OK - Monitoreando]"
- Solo cambian a rojo cuando Claude detecta una violacion
- La evidencia solo se muestra en checks que fallan

### 2026-03-27 ~12:00 - Fases condicionales y deteccion de fase por Claude

**Archivo creado:** src/phases.py - Definicion de fases y reglas condicionales

**4 fases definidas:**

| # | Fase | Trigger YOLO | Checks que aplican | Color |
|---|------|-------------|-------------------|-------|
| 0 | Llegada | Camion detectado | DC01, DC07, DC20 | Azul |
| 1 | Preparacion Zona | Camion + conos | DC09, DC10, DC11, DC19 | Violeta |
| 2 | Conexion | Camion + conos + persona | DC03, DC05, DC06, DC08, DC13, DC14, DC21 | Amarillo |
| 3 | Descarga Activa | Siempre (una vez pasada conexion) | DC02, DC04, DC08, DC12, DC14, DC15, DC16, DC17, DC18 | Rojo |

**Checks acumulativos:** en fase "Descarga Activa" aplican los de esa fase + todas las anteriores.

**Prompt de Claude modificado (src/prompts.py):**
- Paso 1: Claude determina la fase (llegada/preparacion/conexion/descarga_activa/sin_actividad)
- Paso 2: Evalua solo los checks relevantes a esa fase + fases anteriores
- Devuelve `fase` y `fase_justificacion` en el JSON

**Modelo actualizado (src/models.py):**
- FrameAnalysis ahora incluye campos `fase` y `fase_justificacion`

**Flujo de deteccion de fase:**
- YOLO hace estimacion rapida de fase (por deteccion de objetos) → actualiza UI inmediatamente
- Claude confirma/corrige la fase con razonamiento contextual → actualiza UI con mayor precision
- Ambos alimentan el mismo indicador, pero Claude tiene la ultima palabra

### 2026-03-27 ~13:00 - Diagrama de Gantt en tiempo real

**Gantt chart implementado con Plotly:**
- Se actualiza cada 10s de video durante el monitoreo
- Barras segmentadas por tiempo: verde semi-transparente (monitoreando) → verde/rojo solido (evaluado por Claude)
- Checks inactivos: barras oscuras (#1e293b) con borde, hover "[No activo en fase actual]"
- Transiciones de fase: lineas verticales de color + labels con flechas
- Bandas de color de fondo por fase (opacity 0.12)
- Linea blanca vertical = posicion actual del video
- Lineas rojas punteadas = alertas disparadas
- Leyenda en la parte inferior

**Tracking temporal:** check_timeline dict almacena (check_id -> [(time, status)]) para dibujar segmentos de color que cambian cuando Claude detecta cambios de estado.

### Arquitectura hibrida final confirmada:

```
Video stream (frame cada ~33ms)
    │
    ├─ YOLO-World (~72ms/frame CPU, ~30ms GPU)
    │   → Bounding boxes: conos, camion, personas, autos
    │   → Deteccion de fase (estimacion rapida)
    │   → Overlay visual continuo sobre el video
    │
    ├─ Rekognition PPE (pendiente, cada N frames, ~200ms)
    │   → Bounding boxes: casco, chaleco, guantes
    │
    └─ Claude Sonnet (Bedrock, cada batch de 5 frames, ~40s, background thread)
        → Determina fase del proceso de descarga
        → Evalua checks contextuales relevantes a la fase
        → Panel lateral OK/NC + alertas criticas
        → Actualiza Gantt timeline
```

### Pendientes actualizados:

- [ ] Probar el dashboard completo con video-1.mov en diferentes velocidades
- [ ] Implementar YOLO grounding para Claude (pasar detecciones YOLO como contexto al prompt)
- [ ] Agregar Rekognition PPE como capa adicional de deteccion
- [ ] Evaluar si agregar mas clases a YOLO-World mejora deteccion
- [ ] Fine-tuning de YOLO-World para CCTV nocturno cuando tengamos datos del cliente
- [ ] Obtener video real del cliente (camaras DAHUA CCTV fijas)
- [ ] Ajustar prompts segun feedback de operadores del cliente
- [ ] Disenar integracion con API de Poncho CS
- [ ] Evaluar tier Flex de Bedrock (50% descuento) para procesamiento batch
- [ ] Deploy de YOLO-World en SageMaker para produccion
- [ ] Limpiar recursos AWS creados para pruebas (blueprints, proyectos BDA)

### 2026-03-27 ~14:30 - Gantt reemplazado: de Plotly a HTML/CSS puro

**Problema detectado:** El Gantt de Plotly dentro de Streamlit tenia limitaciones de renderizado:
- Barras segmentadas con diferencia visual muy sutil entre "monitoreando" y "evaluado OK"
- Labels del eje Y se cortaban si eran muy largos
- Interactividad (hover, zoom) lenta con muchas barras
- Anotaciones de fase se solapaban en transiciones rapidas
- Dependencia pesada de Plotly para un componente visual relativamente simple

**Solucion implementada:** Reemplazo completo del Gantt de Plotly por uno en HTML/CSS puro, renderizado via `st.components.v1.html()` dentro de un iframe de Streamlit.

**Cambios en app.py - funcion `update_gantt()`:**
- Eliminada dependencia de `plotly.graph_objects`
- Nuevo import: `streamlit.components.v1 as stc`
- Layout de dos columnas: labels (250px fijo) + barras (flex)
- Cada barra es un div con posicion absoluta, con segmentos de color superpuestos
- Renderizado via `stc.html(html, height=...)` dentro de `gantt_ph.container()`

**Elementos visuales del nuevo Gantt:**

| Elemento | Representacion visual |
|----------|----------------------|
| Check monitoreando (sin evaluar) | Barra verde semi-transparente (rgba 0.3) |
| Check evaluado OK (cumple) | Barra verde solida (#22c55e) |
| Check con violacion (no_cumple) | Barra roja solida (#ef4444) |
| Check no visible | Barra gris (#475569) |
| Check inactivo (no aplica en fase) | Barra oscura (#1e293b), opacity 0.4, texto gris italica |
| Fase actual | Badge con color de fase en el titulo |
| Transicion de fase | Linea vertical del color de la fase + label |
| Posicion actual del video | Linea blanca vertical |
| Alerta disparada | Linea roja punteada vertical |

**Ventajas del nuevo enfoque:**
- Renderizado mas rapido (no carga Plotly)
- Control total de estilos CSS
- Labels nunca se cortan (text-overflow: ellipsis con tooltip nativo del browser)
- Colores y opacidades exactos sin limitaciones de libreria
- Mas ligero en memoria
- Fondo oscuro (#0f172a) consistente con el tema del dashboard

**Sobre las lineas rojas punteadas verticales:**
Son marcadores de alertas. Cada vez que Claude detecta una violacion (check con status "no_cumple"), se registra un evento de tipo "alert" en el event log con el timestamp del video. El Gantt dibuja una linea roja punteada en esa posicion temporal para indicar visualmente el momento exacto en que se disparo cada alerta.

### 2026-03-27 ~16:30 - Comparacion exhaustiva de modelos y migracion a Grounding DINO

**Contexto:** Se cuestiono si YOLO-World aportaba valor real al proyecto. Se decidio hacer una comparacion exhaustiva con otros modelos open-vocabulary.

**Inventario de objetos en video-1.mov (verificado visualmente):**

| Objeto | Presente | Frames |
|--------|----------|--------|
| Camion cisterna | Si | Todos |
| Persona/operador | Si | Todos |
| Conos de seguridad | Si | 120s-720s |
| Manguera de combustible (naranja corrugada) | Si | 300s-720s |
| Placa hazmat (diamante 1203) | Si | Todos |
| Panel/compartimento abierto | Si | 300s-720s |
| Tapa tanque subterraneo | Si | 300s-720s |
| Cable de tierra | No visible | - |
| Balde de goteo | No visible | - |
| Calzas de rueda | No visible | - |
| Extintor | No claro | - |

**Resultados comparacion (solo objetos confirmados presentes):**

| Objeto | YOLO-World S | YOLO-World L | Grounding DINO | OWLv2 |
|--------|-------------|-------------|----------------|-------|
| Manguera | 0 dets | 0 dets | 0.75 conf | 0.57 conf |
| Placa hazmat | 0.38 conf | 0.42 conf | 0.78 conf | 0.35 conf |
| Manhole cover | 0.13 conf | 0 dets | 0.54 conf | 0.38 conf |
| Conos (control) | 0.94 / 77ms | 0.87 / 189ms | 0.81 / 1065ms | 0.85 / 3373ms |
| Cisterna (control) | 0.75 / 80ms | 0.75 / 185ms | 0.87 / 1052ms | 0.38 / 3352ms |
| Persona (control) | 0.83 / 84ms | 0.89 / 185ms | 0.85 / 1063ms | 0.22 / 3381ms |

**Conclusion:** YOLO-World no puede detectar la manguera de combustible (10 prompts, 3 tamanos, 0 detecciones) a pesar de ser un objeto grande y prominente. Grounding DINO la detecta con 0.75 de confianza. OWLv2 tambien detecta pero es 3x mas lento y genera demasiados falsos positivos.

**Migracion a Grounding DINO:**

Archivos modificados:
- `src/detector.py` - Reescrito completamente:
  - Modelo: IDEA-Research/grounding-dino-tiny (via transformers)
  - 11 clases: fuel tanker, traffic cone, person, car, fuel hose, diamond sign on truck, open hatch on truck, manhole cover, fire extinguisher, hard hat, safety vest
  - NMS per-class integrado (IoU threshold 0.5)
  - Cache con TTL 0.8s (timestamp se graba al FINAL de la deteccion)
  - Misma interfaz: detect(), draw_detections(), detect_and_draw()
  - Usa MPS (Apple Silicon) si disponible, fallback a CPU
  - Latencia: ~2s primera deteccion, 0ms cache hit

- `src/phases.py` - Labels actualizados:
  - "fuel tanker truck" -> "fuel tanker"
  - "safety cone" -> "traffic cone"
  - "person" sin cambio

- `app.py` - Referencias actualizadas de YOLO-World a Grounding DINO, slider de confianza default 0.25

**Detecciones en frame 300s (descarga activa):**
- fuel hose: 0.46 conf, bbox cubre la manguera naranja
- fuel tanker: 0.61 conf
- traffic cone: 6 detectados (0.58-0.26)
- person: 0.78 conf
- manhole cover: 0.48 conf
- diamond sign: 0.36 conf (placa hazmat)
- safety vest: 0.43 conf

**Scripts de comparacion:**
- `scripts/model_comparison.py` - Version original con todos los objetos
- `scripts/model_comparison_v2.py` - Version corregida solo con objetos confirmados presentes
- `test_frames/comparison_v2.json` - Resultados raw
