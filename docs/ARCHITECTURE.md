# Documento de Arquitectura - Video Analytics PoC

## Poncho CS - Compliance en Estaciones de Servicio

**Cliente:** Grupo Most (Poncho Compliance Solutions)
**Fecha:** Marzo 2026
**Autor:** Alvaro Plata (SA), AWS

---

## 1. Contexto del Problema

Grupo Most opera Poncho Compliance Solutions, una plataforma de compliance en seguridad industrial, operativa y medio ambiente utilizada por empresas como Repsol, SEPSA y YPF.

El cliente necesita una solucion de video analitica para auditar automaticamente el proceso de descarga de combustible de camiones cisterna en estaciones de servicio, evaluando 21 checks de seguridad industrial definidos en su checklist operativo.

### Parametros operativos

- Camaras DAHUA 1080p 4Mbps, circuito CCTV existente
- 4 descargas mensuales por estacion, 40 minutos cada una
- Escala: 90 -> 130 -> 1,500 estaciones de servicio
- Integracion requerida con plataforma Poncho CS

### Checks de compliance (21 para descarga de camion)

Incluyen verificacion de EPP (casco, guantes, calzado), calzado del camion con tacos, conos perimetrales, extinguidor, material absorbente, conexion a tierra, sentido de escape, uso de celular, presencia de personas fumando, entre otros.

---

## 2. Decisiones de Arquitectura

### 2.1 Amazon Bedrock (Vision) vs Amazon Rekognition

**Decision:** Usar Amazon Bedrock con modelos multimodales (vision) en lugar de Amazon Rekognition.

**Razon:** Los KPIs del checklist requieren razonamiento visual contextual que va mas alla de la deteccion de objetos:

| Tipo de check | Ejemplo | Rekognition | Bedrock Vision |
|---------------|---------|-------------|----------------|
| Deteccion simple de objetos | Hay conos? | Posible (custom labels) | Si |
| Razonamiento espacial | El camion esta calzado con tacos bajo las ruedas? | No | Si |
| Evaluacion de compliance | El operario tiene casco Y guantes Y calzado de seguridad? | Parcial (PPE detection) | Si |
| Contexto temporal | Hay demora excesiva del playero? | No | Si |
| Juicio de seguridad | La manguera de vapor tiene conexion a tierra? | No | Si |

Rekognition puede detectar personas, objetos y PPE basico, pero no puede evaluar si "el camion esta en sentido de escape" o si "la manguera de recuperacion de vapor tiene conexion a tierra". Estos checks requieren comprension contextual que solo un LLM multimodal puede proporcionar.

**Alternativa descartada:** Usar Rekognition para deteccion basica + Bedrock para razonamiento. Se descarto porque agrega complejidad sin beneficio claro: si de todas formas necesitamos Bedrock para los checks complejos, enviar la imagen una sola vez a Bedrock es mas simple y costo-efectivo.

### 2.2 Modelo de analisis: Claude Sonnet 4.6

**Decision:** Claude Sonnet 4.6 (Anthropic) como modelo principal de analisis.

**Razon:**
- Superior en seguir instrucciones estructuradas complejas (21 checks con formato JSON especifico)
- Consistencia en output JSON estructurado
- Context window de 1M tokens (soporta multiples imagenes por llamada)
- Capacidad de razonamiento visual detallado con evidencia descriptiva

**Alternativas evaluadas:**

| Modelo | Vision | Fortaleza | Limitacion para este caso |
|--------|--------|-----------|--------------------------|
| Claude Sonnet 4.6 | Si | Razonamiento + JSON estructurado | Costo medio |
| Nova Pro | Si | Balance costo/rendimiento, nativo AWS | Menos preciso en instrucciones complejas |
| Nova Premier | Si | Razonamiento complejo | Costo alto |
| Llama 4 Maverick/Scout | Si | Open source | Menos consistente en JSON estructurado |
| Pixtral Large (Mistral) | Si | Vision | Menos probado en compliance industrial |
| TwelveLabs Pegasus 1.2 | Video nativo | Comprension de video completo | Prompt max 2K tokens, output max 4K tokens - insuficiente para 21 checks detallados |

**Sobre TwelveLabs Pegasus:** Se evaluo como opcion atractiva porque procesa video directamente (hasta 1 hora). Sin embargo, las limitaciones de prompt (2,000 tokens) y output (4,096 tokens) hacen inviable evaluar 21 checks con evidencia detallada en una sola llamada. Podria servir como complemento para un resumen general del video, pero no como motor principal de compliance.

### 2.3 Modelo de triage: Amazon Nova 2 Lite

**Decision:** Nova 2 Lite como modelo de triage (filtro de actividad relevante).

**Razon:**
- Costo muy bajo ($0.30/1M input tokens vs $3.00 de Claude)
- Multimodal (imagen + video + texto)
- Context window de 1M tokens
- Nativo AWS (sin dependencia de terceros)
- Suficiente para una pregunta simple: "hay actividad de descarga en este frame?"

**Resultado en pruebas reales:** En un video de 17 minutos de descarga real, Nova 2 Lite solo filtro 1 de 138 frames (0.7%). Esto indica que para camaras CCTV fijas apuntando a la zona de descarga, el triage con Nova agrega poco valor despues del filtro OpenCV. Ver seccion 3.3 para recomendacion.

### 2.4 Procesamiento por frames vs video directo

**Decision:** Extraer frames del video y procesarlos individualmente.

**Razon:**
- Control granular sobre que frames analizar
- Permite el pipeline de filtrado (OpenCV -> triage -> analisis)
- Compatible con cualquier modelo de vision (no requiere soporte de video nativo)
- Permite agrupar frames en lotes para contexto temporal

**Alternativa considerada:** Enviar el video completo a un modelo con soporte de video (Nova Pro, Pegasus). Se descarto porque:
- Menor control sobre que momentos del video se analizan
- No permite el pipeline de optimizacion de costos
- Los modelos de video tienen limitaciones de output que dificultan evaluar 21 checks con evidencia

---

## 3. Arquitectura del Pipeline

### 3.1 Diagrama del pipeline

```
Video (40 min, 1080p)
    |
    v
[Capa 1] Extraccion de frames (OpenCV, local)
    |  1 frame cada N segundos (configurable, default 2s)
    |  Resultado: ~1,200 frames para 40 min
    v
[Capa 2] Filtro de cambio visual (OpenCV, local, $0)
    |  Compara frames consecutivos pixel a pixel
    |  Descarta frames sin cambio significativo
    |  Resultado: ~50-74% filtrado en camaras fijas
    v
[Capa 3] Triage de actividad (Nova 2 Lite, opcional)
    |  Pregunta simple: "hay actividad relevante?"
    |  Resultado: ~0-30% filtrado adicional
    v
[Capa 4] Analisis de compliance (Claude Sonnet 4.6)
    |  Lotes de 4 frames con checklist completo
    |  Resultado: JSON estructurado con 21 checks
    v
Reporte + Alertas + Dashboard
```

### 3.2 Que es OpenCV y como funciona el filtro

OpenCV (Open Source Computer Vision Library) es una biblioteca de procesamiento de imagenes. En este proyecto se usa para dos funciones:

**Extraccion de frames:** Lee el archivo de video y extrae un frame cada N segundos usando `cv2.VideoCapture`. El intervalo es configurable (default 2 segundos).

**Filtro de cambio visual:** Compara cada frame con el anterior para detectar si hubo cambio significativo:

1. Convierte ambos frames a escala de grises
2. Calcula la diferencia absoluta pixel a pixel (`cv2.absdiff`)
3. Cuenta los pixeles que cambiaron mas de un umbral (25 de intensidad)
4. Si el porcentaje de pixeles cambiados es menor al umbral configurado (default 2%), descarta el frame

Esto funciona porque las camaras CCTV son fijas. Si nada se mueve en la escena, los frames consecutivos son casi identicos. Durante una descarga de 40 minutos hay largos periodos donde el operario esta parado supervisando sin movimiento - esos frames se descartan.

**Resultado en pruebas:** Con un video real de 17 minutos (533 frames), OpenCV filtro el 74% de los frames. Este es el componente mas costo-efectivo del pipeline.

### 3.3 Recomendacion sobre el triage (Nova 2 Lite)

Basado en pruebas reales, el triage con Nova 2 Lite agrega poco valor para camaras CCTV fijas en zona de descarga:

- OpenCV ya elimina frames estaticos (74% en pruebas)
- Los frames restantes tienen cambio visual, que en una zona de descarga casi siempre implica actividad relevante
- Nova solo filtro 1 de 138 frames (0.7%) pero costo $0.075 y 100 segundos

**Recomendacion:** Para camaras fijas en zona de descarga, omitir el triage (checkbox "Omitir triage" en la app). Mantener como opcion configurable para escenarios donde la camara capture areas mas amplias con actividad no relacionada a la descarga.

### 3.4 Procesamiento por lotes

Los frames que pasan los filtros se agrupan en lotes de 4 (configurable) y se envian a Claude Sonnet en una sola llamada. Esto tiene dos beneficios:

- **Reduce overhead:** El prompt del checklist (~2,000 tokens) se envia una vez por lote en lugar de una vez por frame
- **Contexto temporal:** El modelo puede comparar frames consecutivos ("en el frame 1 no habia conos, en el frame 3 ya los colocaron")

### 3.5 Concurrencia

Las llamadas a Bedrock se ejecutan en paralelo usando `ThreadPoolExecutor` con 5 workers concurrentes (configurable). Esto aplica tanto al triage como al analisis.

**Limitacion observada:** La latencia por llamada a Claude con 4 imagenes 1080p es de ~40-55 segundos. Con 5 workers concurrentes, el throughput efectivo depende de las quotas de la cuenta de Bedrock.

---

## 4. Guia de Configuracion de Parametros

### Parametros del sidebar (Streamlit)

| Parametro | Default | Rango | Impacto |
|-----------|---------|-------|---------|
| Intervalo entre frames | 2s | 1-10s | Mas alto = menos frames, menos costo, menos granularidad |
| Frames por lote (Claude) | 4 | 1-8 | Mas alto = menos llamadas pero menos detalle por frame |
| Umbral OpenCV | 0.02 | 0.01-0.10 | Mas alto = mas agresivo, filtra mas frames |
| Omitir triage | Off | On/Off | On = salta Nova 2 Lite, ahorra tiempo y costo |

### Configuraciones recomendadas por escenario

**Demo rapida (2-5 min de video):**
- Intervalo: 2s, Lote: 4, OpenCV: 0.02, Triage: Off

**Video largo (15-40 min):**
- Intervalo: 4s, Lote: 4, OpenCV: 0.03, Triage: Off

**Maxima precision (video corto, critico):**
- Intervalo: 1s, Lote: 2, OpenCV: 0.01, Triage: Off

**Minimo costo (monitoreo rutinario):**
- Intervalo: 6s, Lote: 8, OpenCV: 0.05, Triage: Off

---

## 5. Resultados de Pruebas

### Prueba 1: Video de 17 minutos - Descarga en estacion Caltex

| Metrica | Valor |
|---------|-------|
| Duracion video | 17.7 min (1065 seg) |
| Frames extraidos | 533 (intervalo 2s) |
| Filtrados OpenCV | 395 (74%) |
| Filtrados triage | 1 (0.7%) |
| Frames analizados | 137 |
| Lotes a Claude | 35 |
| Tiempo total | 517 seg (8.6 min) |
| Costo total | $2.10 USD |
| Score compliance | 50% |

**Violaciones detectadas:**
- EPP incompleto (sin casco) - detectado consistentemente en todos los lotes
- Uso de celular - detectado en multiples momentos por diferentes personas
- Desplazamiento sobre mangueras - detectado repetidamente
- Mangueras en contacto directo con el suelo
- Personas no autorizadas en zona de descarga
- Extinguidor sin bolsa amarilla

**Detecciones notables del modelo:**
- Leyo la placa de un vehiculo (Toyota Corolla 5LKZ421) estacionado sobre las mangueras
- Identifico auriculares/earbuds blancos como indicador de uso de celular
- Detecto una mujer con saco gris usando celular en t=918s
- Noto la presencia de tapete absorbente negro (positivo)
- Identifico la marca de la estacion (Caltex/Chevron)
- Detecto tacos naranjas bajo las ruedas en un lote especifico

---

## 6. Estimacion de Costos

### Precios de Bedrock (verificados marzo 2026)

| Modelo | Input (por 1M tokens) | Output (por 1M tokens) |
|--------|----------------------|----------------------|
| Nova 2 Lite | $0.30 | $2.50 |
| Claude Sonnet 4.6 | $3.00 | $15.00 |

### Proyeccion mensual con pipeline optimizado (OpenCV + Claude, sin triage)

| Etapa | Estaciones | Costo/mes | Por estacion | Por descarga |
|-------|-----------|-----------|-------------|-------------|
| 1 - CABA + Buenos Aires | 90 | ~$2,200 | ~$24.50 | ~$6.12 |
| 2 - Nacional (propias) | 130 | ~$3,200 | ~$24.50 | ~$6.12 |
| 3 - Nacional (abanderadas) | 1,500 | ~$36,700 | ~$24.50 | ~$6.12 |

### Comparacion con y sin pipeline

| Escenario | Frames a Claude/mes (Etapa 1) | Costo/mes |
|-----------|-------------------------------|-----------|
| Sin optimizacion (todos los frames) | 432,000 | ~$20,350 |
| Con OpenCV (74% filtrado) | ~112,000 | ~$5,290 |
| Con OpenCV + intervalo 4s | ~56,000 | ~$2,645 |

---

## 7. Arquitectura de Produccion (Referencia)

Para streaming en tiempo real desde camaras DAHUA:

```
Camara DAHUA (RTSP)
    |
    v
Amazon Kinesis Video Streams
    |
    v
AWS Lambda (extrae frames a intervalo)
    |
    v
Amazon S3 (almacena frames)
    |
    v
AWS Lambda (pipeline: OpenCV + Bedrock)
    |
    v
Amazon DynamoDB (resultados por check)
    |
    +---> Amazon SNS (alertas criticas: SMS, email)
    |
    +---> Amazon API Gateway (integracion Poncho CS)
    |
    v
Amazon QuickSight / Dashboard BI
```

### Consideraciones para produccion

- **Kinesis Video Streams** soporta RTSP nativo de camaras DAHUA
- **Lambda** tiene limite de 15 min de ejecucion - suficiente para procesar lotes de frames
- **DynamoDB** para almacenar resultados con TTL de 30 dias (requerimiento del cliente)
- **SNS** para alertas inmediatas ante violaciones criticas
- **API Gateway** para exponer resultados a Poncho CS via REST API
- **Tier Flex de Bedrock** ofrece 50% de descuento para cargas no sensibles al tiempo (procesamiento batch post-descarga)

---

## 8. Limitaciones Conocidas

1. **Angulo de camara:** Muchos checks dependen del angulo. Elementos como tacos bajo ruedas, conexion a tierra, y extinguidor frecuentemente resultan "no_visible" si la camara no tiene el angulo correcto. Recomendacion: multiples camaras o camara con vista cenital.

2. **Resolucion y distancia:** Checks como guantes y calzado de seguridad son dificiles de verificar a distancia. La resolucion 1080p es adecuada pero la distancia de la camara al operario es el factor limitante.

3. **Condiciones de luz:** El check de "luces encendidas" es imposible de verificar durante el dia. El modelo correctamente reporta "no_visible" en estas condiciones.

4. **Falsos positivos en uso de celular:** El modelo a veces interpreta posturas ambiguas (cabeza inclinada, manos frente al cuerpo) como posible uso de celular con confianza moderada. Esto es conservador y preferible a no detectar, pero genera ruido.

5. **Tiempo de procesamiento:** Para videos largos (>15 min), el analisis toma mas tiempo que la duracion del video. Esto es aceptable para procesamiento post-descarga pero no para alertas en tiempo real. Para tiempo real se requiere la arquitectura de produccion con Kinesis.


---

## 9. Alternativa: Amazon Bedrock Data Automation (BDA)

### Que es BDA

Amazon Bedrock Data Automation es un servicio managed que transforma contenido no estructurado (documentos, imagenes, video, audio) en datos estructurados. Soporta "blueprints" custom que definen que campos extraer, con granularidad por capitulo de video y entidades con bounding boxes nativos.

### Por que es relevante para este caso

BDA con video blueprints podria reemplazar todo nuestro pipeline (OpenCV + frame extraction + batching + Converse API) con una sola llamada API:

1. Subir video a S3
2. Invocar BDA con blueprint de compliance (21 checks como campos)
3. Recibir output estructurado con entidades y bounding boxes

### Comparacion con nuestra estrategia actual

| Aspecto | Frames + Converse API | BDA con Video Blueprint |
|---------|----------------------|------------------------|
| Complejidad de codigo | Alta (OpenCV, batching, concurrencia) | Baja (1 llamada API) |
| Frame extraction | Manual con OpenCV | Automatico (BDA lo maneja) |
| Bounding boxes | No nativo (requiere prompt adicional) | Nativo con entidades |
| Procesamiento | Sincrono, bloqueante | Async (InvokeDataAutomationAsync) |
| Costo (40 min video) | ~$2.10 (Claude) / ~$0.29 (Nova) | ~$2.00 ($0.050/min) |
| Control granular | Alto (intervalo, batch size, umbral) | Bajo (BDA decide internamente) |
| Madurez para video | Probado en este proyecto | Video blueprints lanzados mayo 2025 |

### Estado de la evaluacion

- Blueprint creado exitosamente via API
- Proyecto creado desde consola de Bedrock
- Profile ARN identificado: `us.data-automation-v1`
- Bloqueado por AccessDeniedException al invocar programaticamente
- Pendiente: resolver acceso desde consola y comparar resultados

### Recomendacion

Para la PoC/demo actual, la estrategia de frames + Converse API es funcional y esta probada. Para produccion, BDA deberia evaluarse como alternativa principal por su simplicidad arquitectonica y bounding boxes nativos. La decision final depende de la calidad de los resultados de BDA para checks de compliance industrial, que aun no hemos podido verificar.


### Estrategia de modelos para produccion

El sistema soporta multiples modelos de forma configurable. La eleccion depende de la prioridad del cliente:

| Escenario | Modelo | Latencia | Costo/video 17min | Precision |
|-----------|--------|----------|-------------------|-----------|
| Alertas near real-time (costo) | Nova 2 Lite | ~10s/lote | $0.29 | Buena (detecta violaciones obvias, 1 error JSON en 35 lotes) |
| Alertas near real-time (precision) | Claude Sonnet 4.6 | ~43s/lote | $2.10 | Alta (0 errores JSON, conservador con checks ambiguos) |
| Reporte mensual batch | Claude Sonnet 4.6 o BDA | Minutos | $2.00-2.10 | Alta |

Ambos modelos son viables para near real-time en el contexto de descargas de 40 minutos. 43 segundos de latencia con Claude sigue siendo aceptable para generar alertas durante el proceso.

**Requerimiento confirmado:** El cliente necesita analisis near real-time con alertas inmediatas a dispositivos moviles (SMS, WhatsApp, email) cuando se detecta una violacion critica. Esto descarta BDA como flujo principal (es async/batch) pero no descarta Claude Sonnet (43s es aceptable).


### Parametros optimizados por modo

Las prioridades cambian segun el modo de operacion:

| Prioridad | Batch | Near Real-Time |
|-----------|-------|----------------|
| 1 | Costo | Latencia de alerta |
| 2 | Precision | Precision |
| 3 | Tiempo total | Costo |

Parametros validados con pruebas (video-1.mov, primeros 5 min, Claude Sonnet 4.6):

| Parametro | Batch | Near RT | Justificacion |
|-----------|-------|---------|---------------|
| batch_size | 20 | 5 | NRT: 51s peor caso vs 95s con BS=10. Batch: 3x mas rapido, 2.6x mas barato que BS=4 |
| frame_interval | 2s | 2s | Violaciones persistentes en CCTV fijo. OpenCV filtra redundancia |
| opencv_threshold | 0.02 | 0.02 | Filtra 67-74% de frames en camaras fijas |
| skip_triage | true | true | Nova triage filtra <1% adicional despues de OpenCV |

Nota: batch_size=3 NO es mas rapido que 5. Con menos contexto visual, Claude tarda mas y es mas variable (45.1s avg, hasta 61.8s). Batch 5 es el sweet spot: latencia baja (40.3s avg), consistente (max 41.0s), y mejor precision (82% vs 73%).
