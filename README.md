# Poncho Video Analytics - PoC

Sistema de analisis de video CCTV para monitoreo de compliance en descarga de combustible en gasolineras. Detecta violaciones de seguridad en near real-time usando vision por computadora + razonamiento contextual con LLMs.

## Arquitectura

Tres capas de procesamiento:

1. **Grounding DINO** - Deteccion visual open-vocabulary. Dibuja bounding boxes sobre objetos de seguridad: cisterna, conos, personas, manguera de combustible, placa hazmat, tapa de tanque subterraneo, EPP.
2. **Claude Sonnet 4.6 (Bedrock)** - Razonamiento contextual de compliance. Analiza frames periodicamente, determina la fase de operacion, y evalua 21 checks de seguridad.
3. **Dashboard Streamlit** - Panel de compliance en tiempo real + Gantt temporal con progresion de checks por fase.

## Estructura

```
app.py                  # Dashboard Streamlit (Batch + Near Real-Time)
src/
  detector.py           # Grounding DINO wrapper (NMS, cache 0.8s)
  phases.py             # 4 fases de operacion + checks condicionales
  prompts.py            # Prompt de compliance para Claude (21 checks)
  analyzer.py           # Pipeline de analisis batch
  models.py             # Modelos Pydantic (FrameAnalysis, CheckResult)
  notifier.py           # Alertas SNS + semaforo
config/
  config.yaml           # Configuracion batch/near_realtime
scripts/
  model_comparison.py   # Comparacion YOLO-World vs Grounding DINO vs OWLv2
  cost_calculator.py    # Estimador de costos
```

## Requisitos

- Python 3.12+
- AWS credentials con acceso a Bedrock (Claude Sonnet 4.6)
- ~2GB RAM para Grounding DINO

```bash
pip install -r requirements.txt
```

## Uso

```bash
streamlit run app.py
```

Seleccionar modo **Near Real-Time**, cargar un video, y presionar "Iniciar Monitoreo".

## Fases de operacion

| Fase | Trigger (DINO) | Checks activos |
|------|---------------|----------------|
| 0 - Llegada | Cisterna detectada | DC01, DC07, DC20 |
| 1 - Preparacion Zona | Cisterna + conos | DC09, DC10, DC11, DC19 |
| 2 - Conexion | Cisterna + conos + persona | DC03, DC05, DC06, DC08, DC13, DC14, DC21 |
| 3 - Descarga Activa | Automatico tras conexion | DC02, DC04, DC08, DC12, DC14-DC18 |

Los checks son acumulativos: cada fase incluye los checks de las fases anteriores.

## Notas

- Los videos de prueba y modelos .pt no estan en el repo (ver .gitignore)
- El archivo `memory.md` contiene el log completo de decisiones tecnicas
- DINO tiene ~2s de latencia por frame, mitigado con cache de 0.8s
- Claude tarda ~40s por inferencia, corre en background thread
