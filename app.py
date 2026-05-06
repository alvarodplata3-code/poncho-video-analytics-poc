"""Dashboard Streamlit para demo de Video Analytics - Grupo Most / Poncho CS."""

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

from src.analyzer import (
    analyze_batch,
    extract_frames,
    filter_static_frames,
    run_pipeline,
)
from src.models import CheckStatus, Scenario
from src.notifier import get_semaphore_data
from src.prompts import build_epp_prompt


def get_frame_image(video_path, timestamp, width=640):
    """Extrae un frame del video como imagen RGB."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    h, w = frame.shape[:2]
    scale = width / w
    frame = cv2.resize(frame, (width, int(h * scale)))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def fmt_time(seconds):
    """Formatea segundos como MM:SS."""
    if isinstance(seconds, str):
        return seconds
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


# --- Configuracion de pagina ---
st.set_page_config(
    page_title="Poncho CS - Video Analytics PoC",
    page_icon="https://a0.awsstatic.com/libra-css/images/site/fav/favicon.ico",
    layout="wide",
)

# --- CSS ---
st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: #0f172a; color: #e2e8f0;
    }
    [data-testid="stSidebar"] { background: #1e293b; }
    [data-testid="stHeader"] { background: #0f172a; }
    h1, h2, h3 { color: #e2e8f0 !important; }

    .header-bar {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 16px 24px; border-bottom: 3px solid #7c3aed;
        display: flex; align-items: center; gap: 16px;
        margin: -1rem -1rem 1.5rem -1rem;
    }
    .header-bar img { height: 30px; }
    .header-bar h1 { margin: 0; font-size: 1.3rem; font-weight: 500; color: #e2e8f0; }

    .semaphore-card {
        border-radius: 10px; padding: 12px 16px; margin: 6px 0;
        border-left: 4px solid; background: #1e293b;
    }
    .sem-verde { border-color: #22c55e; }
    .sem-rojo { border-color: #ef4444; }
    .sem-amarillo { border-color: #eab308; }
    .sem-gris { border-color: #64748b; }

    .dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; margin-right: 8px; }
    .dot-verde { background: #22c55e; }
    .dot-rojo { background: #ef4444; }
    .dot-amarillo { background: #eab308; }
    .dot-gris { background: #64748b; }

    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 20px; text-align: center;
        border: 1px solid #334155;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #e2e8f0; }
    .metric-label { font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }

    .score-high { color: #22c55e !important; }
    .score-mid { color: #eab308 !important; }
    .score-low { color: #ef4444 !important; }

    .alert-box {
        background: #1e293b; border: 1px solid #ef4444; border-radius: 8px;
        padding: 12px 16px; margin: 6px 0; color: #fca5a5;
    }

    .live-badge {
        display: inline-block; background: #ef4444; color: white;
        padding: 2px 10px; border-radius: 12px; font-size: 0.75rem;
        font-weight: 700; animation: pulse 1.5s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }

    .timer-card {
        background: #1e293b; border-radius: 8px; padding: 10px 16px;
        border: 1px solid #334155; margin: 4px 0; text-align: center;
    }
    .timer-value { font-size: 1.4rem; font-weight: 700; font-family: monospace; }
    .timer-label { font-size: 0.7rem; color: #94a3b8; }

    .event-log {
        background: #0f172a; border: 1px solid #334155; border-radius: 8px;
        padding: 12px; font-family: monospace; font-size: 0.78rem;
        max-height: 250px; overflow-y: auto; color: #94a3b8;
    }
    .event-alert { color: #fca5a5; font-weight: 700; }
    .event-ok { color: #86efac; }
    .event-info { color: #93c5fd; }

    .stProgress > div > div > div { background: #7c3aed; }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div class="header-bar">
    <img src="https://a0.awsstatic.com/libra-css/images/logos/aws_smile-header-desktop-en-white_59x35.png" alt="AWS">
    <h1>Poncho CS - Video Analytics PoC | Compliance en Estaciones de Servicio</h1>
</div>
""", unsafe_allow_html=True)


# --- Sidebar ---
with st.sidebar:
    st.markdown("### Configuracion")
    mode = st.radio("Modo de analisis", ["Batch (post-descarga)", "Near Real-Time", "EPP (Proteccion Personal)"],
                    help="EPP: analisis de Equipo de Proteccion Personal en obradores")
    if mode == "EPP (Proteccion Personal)":
        epp_interval = st.slider("Intervalo entre frames (seg)", 2.0, 20.0, 5.0, 1.0,
                                 help="Cada cuantos segundos extraer un frame")
        epp_batch = st.slider("Frames por evaluacion", 1, 10, 1,
                              help="Frames enviados a Claude por evaluacion")
        epp_dino = st.checkbox("Activar Grounding DINO", value=False,
                               help="Muestra bounding boxes de EPP detectados sobre el video")
        if epp_dino:
            epp_dino_conf = st.slider("Confianza DINO", 0.10, 0.50, 0.20, 0.05)
        else:
            epp_dino_conf = 0.20
    else:
        scenario = st.selectbox("Escenario", ["descarga_camion", "carga_vehiculos"],
                                format_func=lambda x: "Descarga de Camion Cisterna" if x == "descarga_camion" else "Carga de Vehiculos")
        frame_interval = st.slider("Intervalo entre frames (seg)", 1.0, 10.0, 2.0, 0.5)
        opencv_threshold = st.slider("Umbral cambio OpenCV", 0.01, 0.10, 0.03, 0.01)

        if mode == "Near Real-Time":
            batch_size = st.slider("Frames por lote (Claude)", 1, 20, 5,
                                   help="Near RT: lotes pequenos = alertas mas rapidas")
            yolo_conf = st.slider("Confianza Deteccion", 0.10, 0.50, 0.25, 0.05,
                                  help="Umbral minimo de confianza para bounding boxes")
            enable_dino = st.checkbox("Activar Grounding DINO", value=True,
                                      help="Desactivar para video fluido sin bounding boxes")
            speed = st.select_slider("Velocidad de reproduccion", options=[1, 2, 5, 10, "Max"], value=1,
                                     help="1x = tiempo real, Max = lo mas rapido posible")
        else:
            batch_size = st.slider("Frames por lote", 1, 30, 20,
                                   help="Batch: lotes grandes = menor costo total")
            skip_triage = st.checkbox("Omitir triage (Nova 2 Lite)", value=True)

    region = st.text_input("Region AWS", value="us-east-1")

    st.markdown("---")
    if mode == "EPP (Proteccion Personal)":
        st.markdown("### Pipeline EPP")
        st.markdown("""
        1. Extraer frames (intervalo fijo)
        2. **Claude Sonnet 4.6** - Deteccion EPP
        3. Conteo + Score + Alertas
        """)
    elif mode == "Near Real-Time":
        st.markdown("### Arquitectura Near RT")
        st.markdown("""
        ```
        Camara RTSP
            |
        Kinesis Video Streams
            |
        Lambda (extract frame)
            |
        Bedrock Converse API
            |
        SNS -> Alerta movil
        ```
        _Simulacion: el video reemplaza_
        _la camara, el timing es real._
        """)
    else:
        st.markdown("### Pipeline Batch")
        st.markdown("""
        1. **OpenCV** - Filtro estatico ($0)
        2. **Claude Sonnet 4.6** - Analisis compliance
        """)

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#64748b; font-size:0.75rem;">
        Powered by Amazon Bedrock<br>Amazon Confidential
    </div>
    """, unsafe_allow_html=True)


# --- Helpers ---
def render_semaphore(s):
    st.markdown(f"""
    <div class="semaphore-card sem-{s['color']}">
        <span class="dot dot-{s['color']}"></span>
        <strong>{s['check_id']}</strong> - {s['nombre']}
        <span style="float:right; color:#94a3b8; font-size:0.8rem;">Severidad: {s['severidad']}</span>
    </div>
    """, unsafe_allow_html=True)


def render_batch_results(report):
    """Renderiza resultados completos del modo batch."""
    score_class = "score-high" if report.score_compliance >= 80 else ("score-mid" if report.score_compliance >= 50 else "score-low")
    cols = st.columns(6)
    metrics = [
        (f"{report.score_compliance:.0f}%", "Score Compliance", score_class),
        (str(report.total_frames), "Frames Totales", ""),
        (str(report.frames_filtrados_opencv), "Filtrados (OpenCV)", ""),
        (str(report.frames_filtrados_triage), "Filtrados (Triage)", ""),
        (str(report.frames_analizados), "Analizados", ""),
        (f"{report.tiempo_total_seg:.0f}s", "Tiempo Total", ""),
    ]
    for col, (value, label, css) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value {css}">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="display:flex; gap:16px; margin:12px 0;">
        <div class="metric-card" style="flex:1; padding:12px;">
            <div style="color:#94a3b8; font-size:0.8rem;">Desglose Tiempo</div>
            <div style="font-size:0.85rem; margin-top:6px;">
                Extraccion: {report.tiempo_extraccion_seg:.1f}s |
                OpenCV: {report.tiempo_opencv_seg:.1f}s |
                Analisis: {report.tiempo_analisis_seg:.1f}s
            </div>
        </div>
        <div class="metric-card" style="flex:1; padding:12px;">
            <div style="color:#94a3b8; font-size:0.8rem;">Costo Estimado</div>
            <div style="font-size:0.85rem; margin-top:6px;">
                <strong>Total: ${report.costo_estimado_usd:.4f}</strong>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if report.analysis_latencies_seg:
        avg_a = sum(report.analysis_latencies_seg) / len(report.analysis_latencies_seg)
        st.markdown(f"""
        <div class="metric-card" style="padding:12px; margin:6px 0;">
            <div style="color:#94a3b8; font-size:0.8rem;">Latencia API</div>
            <div style="font-size:0.85rem; margin-top:6px;">
                Claude Sonnet: avg {avg_a:.1f}s | min {min(report.analysis_latencies_seg):.1f}s | max {max(report.analysis_latencies_seg):.1f}s ({len(report.analysis_latencies_seg)} calls)
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    semaphores = get_semaphore_data(report)
    criticos = [s for s in semaphores if s["color"] == "rojo"]
    advertencias = [s for s in semaphores if s["color"] == "amarillo"]
    ok = [s for s in semaphores if s["color"] == "verde"]

    if report.alertas_criticas:
        st.markdown("### Alertas Criticas")
        for alerta in report.alertas_criticas:
            st.markdown(f'<div class="alert-box">{alerta}</div>', unsafe_allow_html=True)

    st.markdown("### Panel de Compliance")
    tab_all, tab_fail, tab_ok = st.tabs(["Todos", "No Cumple", "Cumple"])
    with tab_all:
        for s in semaphores:
            render_semaphore(s)
    with tab_fail:
        for s in criticos + advertencias:
            render_semaphore(s)
        if not criticos and not advertencias:
            st.info("Sin violaciones detectadas")
    with tab_ok:
        for s in ok:
            render_semaphore(s)

    if report.analisis:
        st.markdown("---")
        st.markdown("### Detalle por Lote")
        for i, analysis in enumerate(report.analisis):
            has_v = any(c.status == CheckStatus.NO_CUMPLE for c in analysis.checks)
            label = f"Lote {i+1} | t={fmt_time(analysis.timestamp_inicio)} - {fmt_time(analysis.timestamp_fin)}"
            if has_v:
                label += " [VIOLACIONES]"
            with st.expander(label, expanded=False):
                for check in analysis.checks:
                    color = {"cumple": "verde", "no_cumple": "rojo", "no_visible": "gris", "no_aplica": "gris"}[check.status.value]
                    if check.status == CheckStatus.NO_CUMPLE and check.severidad.value in ("baja", "media"):
                        color = "amarillo"
                    st.markdown(f"""
                    <div class="semaphore-card sem-{color}" style="padding:8px 12px;">
                        <span class="dot dot-{color}"></span>
                        <strong>{check.check_id}</strong> - {check.nombre}
                        <span style="float:right; font-size:0.75rem; color:#94a3b8;">Confianza: {check.confianza:.0%}</span>
                        <br><span style="color:#94a3b8; font-size:0.8rem; margin-left:20px;">{check.evidencia}</span>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("---")
    st.download_button(
        "Descargar Reporte JSON",
        data=report.model_dump_json(indent=2),
        file_name=f"reporte_{report.session_id}.json",
        mime="application/json",
        use_container_width=True,
    )


# --- Area principal ---
uploaded = st.file_uploader("Sube un video de la camara de seguridad", type=["mp4", "avi", "mov", "mkv"])

if uploaded:
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name

    st.session_state["video_path"] = video_path

    if mode == "EPP (Proteccion Personal)":
        # =====================================================
        # MODO EPP - Analisis de Equipo de Proteccion Personal
        # =====================================================
        st.video(uploaded)

        if st.button("Analizar EPP", type="primary", use_container_width=True):
            import base64
            import json

            import boto3

            status_text = st.empty()
            progress_bar = st.progress(0)

            # JSON Schema para structured output
            epp_schema = {
                "type": "object",
                "properties": {
                    "total_personas": {"type": "integer"},
                    "personas": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "ubicacion": {"type": "string"},
                                "EPP01_casco": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP02_chaleco": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP03_uniforme": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP04_calzado": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP05_guantes": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP06_gafas": {"type": "string", "enum": ["si", "no", "no_visible"]},
                                "EPP07_arnes": {"type": "string", "enum": ["si", "no", "no_aplica", "no_visible"]},
                                "EPP08_auditiva": {"type": "string", "enum": ["si", "no", "no_visible"]}
                            },
                            "required": ["id", "ubicacion", "EPP01_casco", "EPP02_chaleco", "EPP03_uniforme", "EPP04_calzado", "EPP05_guantes", "EPP06_gafas", "EPP07_arnes", "EPP08_auditiva"],
                            "additionalProperties": False
                        }
                    },
                    "resumen": {
                        "type": "object",
                        "properties": {
                            "con_epp_completo": {"type": "integer"},
                            "sin_epp_o_incompleto": {"type": "integer"},
                            "no_evaluables": {"type": "integer"},
                            "score_casco": {"type": "number"},
                            "score_chaleco": {"type": "number"}
                        },
                        "required": ["con_epp_completo", "sin_epp_o_incompleto", "no_evaluables", "score_casco", "score_chaleco"],
                        "additionalProperties": False
                    },
                    "alertas": {"type": "array", "items": {"type": "string"}},
                    "observaciones": {"type": "string"}
                },
                "required": ["total_personas", "personas", "resumen", "alertas", "observaciones"],
                "additionalProperties": False
            }

            # 1. Determinar evaluaciones a hacer
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames_vid / fps if fps > 0 else 0
            cap.release()

            interval = epp_interval
            eval_times = []
            t = 0
            while t < duration:
                eval_times.append(t)
                t += interval
            num_evals = len(eval_times)

            status_text.markdown(f"**{num_evals} evaluaciones programadas** (video {duration:.0f}s, cada {interval:.0f}s)")

            # 2. Ejecutar evaluaciones secuenciales
            bedrock = boto3.client('bedrock-runtime', region_name=region, verify=False)
            prompt = build_epp_prompt()
            timeline = []  # lista de {timestamp, result, latency, cost}
            total_cost = 0
            total_latency = 0

            # Placeholders para resultados incrementales
            timeline_chart_ph = st.empty()
            dino_frame_ph = st.empty()
            results_ph = st.empty()

            cap = cv2.VideoCapture(video_path)
            for i, eval_t in enumerate(eval_times):
                progress_bar.progress(int((i / num_evals) * 90))
                status_text.markdown(f"**Evaluacion {i+1}/{num_evals}** | t={fmt_time(eval_t)}")

                # Extraer frame(s) para esta evaluacion
                frames_b64 = []
                frames_raw = []
                for offset in range(epp_batch):
                    frame_t = eval_t + offset * 2  # frames separados 2s dentro del batch
                    if frame_t >= duration:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_t * fps))
                    ret, frame = cap.read()
                    if ret:
                        frames_raw.append(frame)
                        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        frames_b64.append(base64.b64encode(buf).decode())

                if not frames_b64:
                    continue

                # DINO: detectar y mostrar frame anotado
                if epp_dino and frames_raw:
                    from src.detector import detect_and_draw, set_preset
                    set_preset("epp")
                    annotated, dets = detect_and_draw(frames_raw[0], conf=epp_dino_conf)
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    with dino_frame_ph.container():
                        st.image(annotated_rgb, caption=f"t={fmt_time(eval_t)} | {len(dets)} detecciones DINO", use_container_width=True)

                if not frames_b64:
                    continue

                # Llamar a Claude
                content = []
                for img in frames_b64:
                    content.append({'image': {'format': 'jpeg', 'source': {'bytes': base64.b64decode(img)}}})
                content.append({'text': prompt})

                t_start = time.time()
                try:
                    response = bedrock.converse(
                        modelId='us.anthropic.claude-sonnet-4-6',
                        messages=[{'role': 'user', 'content': content}],
                        inferenceConfig={'maxTokens': 4096, 'temperature': 0},
                        outputConfig={
                            'textFormat': {
                                'type': 'json_schema',
                                'structure': {
                                    'jsonSchema': {
                                        'schema': json.dumps(epp_schema),
                                        'name': 'epp_analysis',
                                        'description': 'EPP compliance analysis'
                                    }
                                }
                            }
                        }
                    )
                    latency = time.time() - t_start
                    usage = response.get('usage', {})
                    cost = (usage.get('inputTokens', 0) * 3.0 + usage.get('outputTokens', 0) * 15.0) / 1_000_000
                    result = json.loads(response['output']['message']['content'][0]['text'])
                except Exception as e:
                    latency = time.time() - t_start
                    cost = 0
                    result = None

                total_cost += cost
                total_latency += latency

                timeline.append({
                    'timestamp': eval_t,
                    'result': result,
                    'latency': latency,
                    'cost': cost
                })

                # Actualizar chart incremental
                if result:
                    times = [fmt_time(e['timestamp']) for e in timeline if e['result']]
                    # Calcular score por cada EPP (% de "si" sobre evaluables, excluyendo no_visible)
                    epp_keys = [
                        ('EPP01_casco', 'Casco'),
                        ('EPP02_chaleco', 'Chaleco'),
                        ('EPP03_uniforme', 'Uniforme'),
                        ('EPP04_calzado', 'Calzado'),
                        ('EPP05_guantes', 'Guantes'),
                        ('EPP06_gafas', 'Gafas'),
                        ('EPP07_arnes', 'Arnes'),
                        ('EPP08_auditiva', 'Auditiva'),
                    ]
                    # Colores fijos por EPP (siempre el mismo color para cada línea)
                    epp_colors = {
                        'Casco': '#22c55e',
                        'Chaleco': '#eab308',
                        'Uniforme': '#3b82f6',
                        'Calzado': '#a855f7',
                        'Guantes': '#f97316',
                        'Gafas': '#06b6d4',
                        'Arnes': '#ec4899',
                        'Auditiva': '#64748b',
                    }
                    chart_data = {}
                    active_colors = []
                    for key, label in epp_keys:
                        scores = []
                        for e in timeline:
                            if not e['result']:
                                continue
                            personas = e['result']['personas']
                            evaluables = [p for p in personas if p.get(key) in ('si', 'no')]
                            if evaluables:
                                score = sum(1 for p in evaluables if p[key] == 'si') / len(evaluables) * 100
                            else:
                                score = None
                            scores.append(score)
                        if any(s is not None for s in scores):
                            # Reemplazar None con 0 para que la línea no se corte
                            chart_data[label] = [s if s is not None else 0 for s in scores]
                            active_colors.append(epp_colors[label])
                    with timeline_chart_ph.container():
                        st.markdown("### Score EPP en el Tiempo")
                        import pandas as pd
                        df = pd.DataFrame(chart_data, index=times)
                        st.line_chart(df, color=active_colors)

                    # Mostrar resultados de esta evaluación incrementalmente
                    with results_ph.container():
                        st.markdown("### Evaluaciones")
                        for e in timeline:
                            if not e['result']:
                                continue
                            r = e['result']
                            resumen = r['resumen']
                            alertas = r.get('alertas', [])
                            t_label = fmt_time(e['timestamp'])
                            has_alerts = len(alertas) > 0
                            label = f"t={t_label} | {r['total_personas']} personas | Casco: {resumen['score_casco']:.0f}% | Chaleco: {resumen['score_chaleco']:.0f}%"
                            if has_alerts:
                                label += f" | {len(alertas)} ALERTAS"
                            with st.expander(label, expanded=has_alerts):
                                # Desglose por EPP con cobertura
                                personas = r.get('personas', [])
                                epp_desglose = [
                                    ('EPP01_casco', 'Casco de seguridad', 'rojo'),
                                    ('EPP02_chaleco', 'Chaleco reflectante', 'rojo'),
                                    ('EPP03_uniforme', 'Uniforme de trabajo', 'amarillo'),
                                    ('EPP04_calzado', 'Calzado de seguridad', 'amarillo'),
                                    ('EPP05_guantes', 'Guantes', 'amarillo'),
                                    ('EPP06_gafas', 'Proteccion ocular', 'gris'),
                                    ('EPP07_arnes', 'Arnes de seguridad', 'gris'),
                                    ('EPP08_auditiva', 'Proteccion auditiva', 'gris'),
                                ]
                                for key, nombre, severity_color in epp_desglose:
                                    si = sum(1 for p in personas if p.get(key) == 'si')
                                    no = sum(1 for p in personas if p.get(key) == 'no')
                                    nv = sum(1 for p in personas if p.get(key) in ('no_visible', 'no_aplica'))
                                    evaluados = si + no
                                    if evaluados > 0:
                                        score = si / evaluados * 100
                                        color = "verde" if score >= 80 else ("amarillo" if score >= 50 else severity_color)
                                        st.markdown(f"""
                                        <div style="display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.85rem;">
                                            <span class="dot dot-{color}"></span>
                                            <span style="width:180px;">{nombre}</span>
                                            <strong>{score:.0f}%</strong>
                                            <span style="color:#64748b;">({si} ok / {no} falla / {nv} no visible) — evaluado en {evaluados} de {len(personas)}</span>
                                        </div>""", unsafe_allow_html=True)
                                    else:
                                        st.markdown(f"""
                                        <div style="display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.85rem;">
                                            <span class="dot dot-gris"></span>
                                            <span style="width:180px;">{nombre}</span>
                                            <span style="color:#64748b;">No evaluable (0 de {len(personas)} personas visibles)</span>
                                        </div>""", unsafe_allow_html=True)
                                # Alertas
                                if alertas:
                                    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
                                    for alerta in alertas:
                                        st.markdown(f'<div class="alert-box">{alerta}</div>', unsafe_allow_html=True)
                                obs = r.get('observaciones', '')
                                if obs:
                                    st.markdown(f"<div style='margin-top:8px; color:#94a3b8; font-size:0.82rem;'>{obs}</div>", unsafe_allow_html=True)

            cap.release()
            progress_bar.progress(100)
            status_text.markdown(f"**Completado** | {num_evals} evaluaciones | {total_latency:.1f}s total | ${total_cost:.4f}")

            st.session_state["epp_timeline"] = timeline
            st.session_state["epp_cost"] = total_cost
            st.session_state["epp_latency"] = total_latency

            # Mostrar ultima evaluacion como resultado principal
            last_valid = next((e for e in reversed(timeline) if e['result']), None)
            if last_valid:
                st.session_state["epp_result"] = last_valid['result']

    elif mode == "Near Real-Time":
        # =====================================================
        # MODO NEAR REAL-TIME - Video streaming con Grounding DINO
        # =====================================================
        st.markdown(f"""
        <div style="margin-bottom:12px;">
            <span class="live-badge">LIVE</span>
            <span style="color:#94a3b8; margin-left:8px;">
                Streaming con deteccion Grounding DINO + Compliance Bedrock
            </span>
        </div>
        """, unsafe_allow_html=True)

        col_feed, col_panel = st.columns([3, 2])

        with col_feed:
            st.markdown("**Feed de Camara (CCTV) - Grounding DINO Detection**")
            frame_placeholder = st.empty()

        with col_panel:
            timer_cols = st.columns(3)
            with timer_cols[0]:
                camera_time_ph = st.empty()
            with timer_cols[1]:
                process_time_ph = st.empty()
            with timer_cols[2]:
                delay_ph = st.empty()
            score_ph = st.empty()
            det_count_ph = st.empty()
            sem_ph = st.empty()

        log_ph = st.empty()
        progress_ph = st.empty()
        st.markdown("---")
        gantt_ph = st.empty()

        if st.button("Iniciar Monitoreo en Vivo", type="primary", use_container_width=True):
            from src.detector import detect_and_draw, load_model, set_preset
            from src.phases import PHASES, get_active_checks
            from concurrent.futures import ThreadPoolExecutor, Future
            set_preset("descarga")

            events = []
            all_analyses = []
            check_map = {}
            check_worst = {}  # worst status per check across entire session
            wall_start = time.time()
            batch_frames = []
            batch_wall_times = {}  # batch_num -> wall_time_sent
            pending_futures = []  # list of (future, batch_num) - multiple concurrent
            executor = ThreadPoolExecutor(max_workers=3)
            current_phase = [0]  # mutable wrapper
            phase_history = []  # (time, phase_idx) for Gantt

            # Incremental log file - survives crashes
            from datetime import datetime
            import json as _json
            _log_path = f"results/nrt_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
            alert_times = []  # camera times when alerts fired
            check_timeline = {}  # check_id -> [(time, status_str)] for Gantt segments

            def add_event(camera_t, msg, level="info"):
                events.append((fmt_time(camera_t), msg, level))

            def update_log():
                log_ph.markdown(
                    '<div class="event-log">' +
                    ''.join(f'<div class="event-{l}">[{t}] {m}</div>' for t, m, l in events[-20:]) +
                    '</div>', unsafe_allow_html=True)

            def update_timers(cam_t, wall_t, alert_latency=None):
                camera_time_ph.markdown(f"""
                <div class="timer-card">
                    <div class="timer-value" style="color:#93c5fd;">{fmt_time(cam_t)}</div>
                    <div class="timer-label">Tiempo Camara</div>
                </div>""", unsafe_allow_html=True)
                process_time_ph.markdown(f"""
                <div class="timer-card">
                    <div class="timer-value" style="color:#c4b5fd;">{fmt_time(wall_t)}</div>
                    <div class="timer-label">Tiempo Real</div>
                </div>""", unsafe_allow_html=True)
                if alert_latency is not None:
                    color = "#22c55e" if alert_latency < 30 else ("#eab308" if alert_latency < 60 else "#ef4444")
                    delay_ph.markdown(f"""
                    <div class="timer-card">
                        <div class="timer-value" style="color:{color};">{alert_latency:.0f}s</div>
                        <div class="timer-label">Latencia Alerta</div>
                    </div>""", unsafe_allow_html=True)

            def update_score():
                evaluated = [c for c in check_worst.values() if c.status in (CheckStatus.CUMPLE, CheckStatus.NO_CUMPLE)]
                if not evaluated:
                    return
                cumple = sum(1 for c in evaluated if c.status == CheckStatus.CUMPLE)
                score = (cumple / len(evaluated)) * 100
                sc = "score-high" if score >= 80 else ("score-mid" if score >= 50 else "score-low")
                score_ph.markdown(f"""
                <div class="metric-card" style="margin:8px 0;">
                    <div class="metric-value {sc}">{score:.0f}%</div>
                    <div class="metric-label">Score ({len(evaluated)} checks evaluados)</div>
                </div>""", unsafe_allow_html=True)

            def update_semaphores():
                from src.prompts import DESCARGA_CAMION_CHECKS
                active = get_active_checks(current_phase[0])
                html = ""
                for chk in DESCARGA_CAMION_CHECKS:
                    cid = chk["id"]
                    is_active = cid in active
                    if cid in check_map:
                        c = check_map[cid]
                        if c.status == CheckStatus.CUMPLE:
                            color, status = "verde", "OK"
                        elif c.status == CheckStatus.NO_CUMPLE:
                            color = "rojo" if c.severidad.value in ("critica", "alta") else "amarillo"
                            status = "No cumple"
                        elif c.status == CheckStatus.NO_APLICA:
                            color, status = "gris", "No aplica"
                        else:
                            color, status = "gris", "No visible"
                        evidence = f' - {c.evidencia}' if c.evidencia and c.status == CheckStatus.NO_CUMPLE else ''
                        html += f'<div class="semaphore-card sem-{color}" style="padding:6px 10px; margin:2px 0;"><span class="dot dot-{color}"></span><strong>{cid}</strong> {chk["nombre"]}<br/><small style="color:#94a3b8;">[{status}]{evidence}</small></div>'
                    elif is_active:
                        html += f'<div class="semaphore-card sem-verde" style="padding:6px 10px; margin:2px 0;"><span class="dot dot-verde"></span><strong>{cid}</strong> {chk["nombre"]}<br/><small style="color:#64748b;">[OK - Monitoreando]</small></div>'
                    else:
                        html += f'<div class="semaphore-card" style="padding:6px 10px; margin:2px 0; opacity:0.3; border-color:#334155;"><span class="dot dot-gris"></span><strong>{cid}</strong> {chk["nombre"]}<br/><small style="color:#475569;">[No aplica en esta fase]</small></div>'
                sem_ph.markdown(html, unsafe_allow_html=True)

            def update_det_count(n):
                phase_name = PHASES[current_phase[0]]["nombre"]
                phase_color = PHASES[current_phase[0]]["color"]
                det_count_ph.markdown(f"""
                <div class="metric-card" style="margin:8px 0;">
                    <div class="metric-value" style="color:#93c5fd;">{n}</div>
                    <div class="metric-label">Objetos Grounding DINO</div>
                </div>
                <div class="metric-card" style="margin:8px 0;">
                    <div class="metric-value" style="color:{phase_color}; font-size:1.1rem;">{phase_name}</div>
                    <div class="metric-label">Fase Actual</div>
                </div>""", unsafe_allow_html=True)

            def update_gantt(current_t):
                import streamlit.components.v1 as stc
                from src.prompts import DESCARGA_CAMION_CHECKS

                check_info = {c["id"]: c["nombre"] for c in DESCARGA_CAMION_CHECKS}
                active = get_active_checks(current_phase[0])
                color_map = {"cumple": "#22c55e", "no_cumple": "#ef4444", "no_visible": "#475569"}

                all_checks = []
                for phase in PHASES:
                    for cid in phase["checks"]:
                        if cid not in [c for c, _ in all_checks]:
                            all_checks.append((cid, phase["id"]))

                max_t = max(current_t * 1.1, 30)
                row_h, gap = 22, 2
                total_h = len(all_checks) * (row_h + gap)

                labels_html = ""
                bars_html = ""

                for idx, (cid, pid) in enumerate(all_checks):
                    name = check_info.get(cid, "")
                    label = f"{cid} {name}"
                    is_active = cid in active
                    top = idx * (row_h + gap)

                    lbl_color = "#e2e8f0" if is_active else "#475569"
                    lbl_extra = "font-style:italic;" if not is_active else ""
                    labels_html += (
                        f'<div style="height:{row_h}px;margin-bottom:{gap}px;line-height:{row_h}px;'
                        f'color:{lbl_color};{lbl_extra}font-size:10px;white-space:nowrap;overflow:hidden;'
                        f'text-overflow:ellipsis;text-align:right;padding-right:8px;" title="{label}">{label}</div>'
                    )

                    bar_opacity = "0.4" if not is_active else "1"
                    segs = ""

                    if is_active and cid in check_timeline:
                        tl = check_timeline[cid]
                        ft = tl[0][0]
                        if ft > 0:
                            segs += f'<div style="position:absolute;left:0;width:{ft/max_t*100:.2f}%;height:100%;background:rgba(34,197,94,0.35);"></div>'
                        for i, (t, st) in enumerate(tl):
                            et = tl[i+1][0] if i+1 < len(tl) else current_t
                            segs += (
                                f'<div style="position:absolute;left:{t/max_t*100:.2f}%;'
                                f'width:{(et-t)/max_t*100:.2f}%;height:100%;'
                                f'background:{color_map.get(st,"#22c55e")};"></div>'
                            )
                    elif is_active:
                        segs += f'<div style="position:absolute;left:0;width:{current_t/max_t*100:.2f}%;height:100%;background:rgba(34,197,94,0.3);"></div>'

                    bars_html += (
                        f'<div style="position:absolute;top:{top}px;left:0;right:0;height:{row_h}px;'
                        f'background:#1e293b;border-radius:2px;border:1px solid #334155;'
                        f'overflow:hidden;opacity:{bar_opacity};">{segs}</div>'
                    )

                # Phase markers
                markers_html = ""
                for i, (t, pidx) in enumerate(phase_history):
                    if i > 0 and t > 0:
                        lp = t / max_t * 100
                        pc = PHASES[pidx]["color"]
                        markers_html += (
                            f'<div style="position:absolute;left:{lp:.2f}%;top:0;bottom:0;'
                            f'width:2px;background:{pc};opacity:0.8;z-index:5;"></div>'
                            f'<div style="position:absolute;left:{lp:.2f}%;top:-16px;font-size:9px;'
                            f'color:{pc};font-weight:bold;white-space:nowrap;z-index:6;">'
                            f'{PHASES[pidx]["nombre"]}</div>'
                        )

                # Current time + alert markers
                markers_html += (
                    f'<div style="position:absolute;left:{current_t/max_t*100:.2f}%;top:0;bottom:0;'
                    f'width:2px;background:#fff;opacity:0.8;z-index:7;"></div>'
                )
                for t_str, msg, lvl in events:
                    if lvl == "alert":
                        parts = t_str.split(":")
                        ts = int(parts[0]) * 60 + int(parts[1])
                        markers_html += (
                            f'<div style="position:absolute;left:{ts/max_t*100:.2f}%;top:0;bottom:0;'
                            f'width:0;border-left:1px dashed #ef4444;opacity:0.5;z-index:4;"></div>'
                        )

                pn = PHASES[current_phase[0]]["nombre"]
                pc = PHASES[current_phase[0]]["color"]

                html = f'''<!DOCTYPE html><html><head><style>
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{background:#0f172a;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,sans-serif;padding:8px 12px;}}
.hdr{{font-size:13px;font-weight:600;margin-bottom:14px;display:flex;align-items:center;gap:8px;}}
.badge{{background:{pc};color:#0f172a;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;}}
.g{{display:flex;}}
.lb{{width:250px;min-width:250px;}}
.bw{{flex:1;position:relative;padding-top:20px;}}
.ba{{position:relative;height:{total_h}px;}}
.lg{{display:flex;gap:14px;margin-top:10px;font-size:10px;justify-content:center;flex-wrap:wrap;}}
.li{{display:flex;align-items:center;gap:4px;}}
.lc{{width:12px;height:12px;border-radius:2px;display:inline-block;}}
</style></head><body>
<div class="hdr">Timeline <span class="badge">{pn}</span>
<span style="color:#94a3b8;font-size:11px;">{fmt_time(current_t)}</span></div>
<div class="g"><div class="lb" style="padding-top:20px;">{labels_html}</div>
<div class="bw"><div class="ba">{bars_html}{markers_html}</div></div></div>
<div class="lg">
<span class="li"><span class="lc" style="background:rgba(34,197,94,0.35);"></span>Monitoreando</span>
<span class="li"><span class="lc" style="background:#22c55e;"></span>OK</span>
<span class="li"><span class="lc" style="background:#ef4444;"></span>No cumple</span>
<span class="li"><span class="lc" style="background:#475569;"></span>No visible</span>
<span class="li"><span class="lc" style="background:#1e293b;border:1px solid #334155;"></span>No activo</span>
<span class="li"><span class="lc" style="background:#fff;width:2px;"></span>Ahora</span>
</div></body></html>'''

                with gantt_ph.container():
                    stc.html(html, height=total_h + 90)

            def run_claude_batch(frames_copy, scen, reg):
                """Runs in background thread."""
                t0 = time.time()
                analysis = analyze_batch(frames_copy, scen, reg)
                return analysis, time.time() - t0

            def check_claude_result():
                """Check if any background Claude call finished."""
                completed = [i for i, (fut, bn) in enumerate(pending_futures) if fut.done()]
                for i in sorted(completed, reverse=True):
                    fut, bn = pending_futures.pop(i)
                    try:
                        analysis, bedrock_time = fut.result()
                        all_analyses.append(analysis)

                        video_t = analysis.timestamp_fin
                        fase_map = {"llegada": 0, "preparacion": 1, "conexion": 2, "descarga_activa": 3}
                        claude_phase = fase_map.get(analysis.fase, -1)
                        if claude_phase > current_phase[0]:
                            current_phase[0] = claude_phase
                            add_event(video_t, f"Claude: Fase '{analysis.fase}' - {analysis.fase_justificacion}", "info")

                        for check in analysis.checks:
                            prev_check = check_map.get(check.check_id)
                            if check.status in (CheckStatus.CUMPLE, CheckStatus.NO_CUMPLE):
                                check_map[check.check_id] = check
                                if check.status == CheckStatus.NO_CUMPLE:
                                    check_worst[check.check_id] = check
                                elif check.check_id not in check_worst:
                                    check_worst[check.check_id] = check
                                cid = check.check_id
                                status_str = check.status.value if hasattr(check.status, 'value') else str(check.status)
                                prev = check_timeline.get(cid, [])
                                if not prev or prev[-1][1] != status_str:
                                    check_timeline[cid] = prev + [(video_t, status_str)]
                                if check.status == CheckStatus.NO_CUMPLE and (
                                    not prev_check or prev_check.status != CheckStatus.NO_CUMPLE):
                                    add_event(video_t, f"ALERTA: {check.check_id} - {check.nombre} ({check.evidencia[:150]})", "alert")
                                if check.status == CheckStatus.CUMPLE and prev_check and prev_check.status == CheckStatus.NO_CUMPLE:
                                    add_event(video_t, f"CORREGIDO: {check.check_id} - {check.nombre}", "ok")
                            elif check.check_id not in check_map or check_map[check.check_id].status in (CheckStatus.NO_VISIBLE, CheckStatus.NO_APLICA):
                                check_map[check.check_id] = check

                        if not any(c.status == CheckStatus.NO_CUMPLE for c in analysis.checks):
                            add_event(video_t, f"Claude OK [{analysis.fase}] - {bedrock_time:.1f}s", "ok")

                        wall_t = time.time() - wall_start
                        send_time = batch_wall_times.get(bn, wall_t - bedrock_time)
                        real_latency = wall_t - send_time
                        update_timers(video_t, wall_t, real_latency)
                        update_score()
                        update_semaphores()
                        update_log()

                        try:
                            log_entry = {
                                "batch": bn,
                                "video_t_start": fmt_time(analysis.timestamp_inicio),
                                "video_t_end": fmt_time(analysis.timestamp_fin),
                                "wall_t_sent": fmt_time(batch_wall_times.get(bn, 0)),
                                "wall_t_received": fmt_time(wall_t),
                                "claude_latency_s": round(bedrock_time, 1),
                                "real_alert_latency_s": round(real_latency, 1),
                                "fase": analysis.fase,
                                "checks": [
                                    {"id": c.check_id, "status": c.status.value,
                                     "confianza": c.confianza, "evidencia": c.evidencia[:200]}
                                    for c in analysis.checks
                                ],
                            }
                            with open(_log_path, "a") as _lf:
                                _lf.write(_json.dumps(log_entry, ensure_ascii=False) + "\n")
                        except Exception:
                            pass
                    except Exception as e:
                        add_event(time.time() - wall_start, f"Error Claude: {str(e)[:80]}", "alert")
                        update_log()

            # --- Cargar modelo Grounding DINO (si está activado) ---
            if enable_dino:
                add_event(0, "Cargando modelo Grounding DINO...", "info")
                update_log()
                load_model()
                add_event(0, "Grounding DINO listo - iniciando streaming", "ok")
            else:
                add_event(0, "Grounding DINO desactivado - video fluido sin bounding boxes", "info")
            update_log()
            update_semaphores()  # Show all 21 checks as "Pendiente" from start

            # --- Abrir video como stream ---
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_duration = total_frames / fps
            frame_skip = max(1, int(fps * frame_interval))
            frame_idx = 0
            batch_num = 0
            prev_hist = None
            last_dets = []  # persist bounding boxes between DINO runs
            display_every = max(1, int(fps * 0.1))  # show ~10fps of video
            if speed == "Max":
                display_every = max(1, int(fps * 0.5))  # show ~2fps for max speed
            elif isinstance(speed, int) and speed >= 5:
                display_every = max(1, int(fps * 0.3))  # show ~3fps for fast speeds
            pbar = progress_ph.progress(0)

            add_event(0, f"Video: {fmt_time(video_duration)} | {fps:.0f}fps | DINO cada {frame_interval}s", "info")
            update_log()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                camera_t = frame_idx / fps

                # --- Display: run DINO (if enabled) + show frame ---
                if frame_idx % display_every == 0:
                    if enable_dino:
                        annotated, dets = detect_and_draw(frame, conf=yolo_conf)
                        last_dets = dets
                        display_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    else:
                        dets = []
                        display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(display_rgb, use_container_width=True)
                    elapsed = time.time() - wall_start
                    update_timers(camera_t, elapsed)
                    update_det_count(len(dets))
                    pbar.progress(min(frame_idx / total_frames, 1.0))

                    # Phase is determined exclusively by Claude (see batch handler above)
                    if not phase_history or phase_history[-1][1] != current_phase[0]:
                        phase_history.append((camera_t, current_phase[0]))

                    # --- Update Gantt every 10s of video ---
                    if int(camera_t) % 10 == 0 and int(camera_t) > 0:
                        update_gantt(camera_t)

                    # Check if Claude finished in background
                    check_claude_result()

                    # Sync playback speed
                    if speed != "Max":
                        target_t = camera_t / speed
                        wait = target_t - (time.time() - wall_start)
                        if wait > 0:
                            time.sleep(wait)

                # --- DINO analysis: only at frame_interval ---
                if frame_idx % frame_skip != 0:
                    continue

                # Filtro OpenCV (pixel diff - same as batch mode)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                passed_opencv = True
                if prev_hist is not None:
                    diff = cv2.absdiff(prev_hist, gray)
                    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                    change_ratio = cv2.countNonZero(thresh) / (gray.shape[0] * gray.shape[1])
                    if change_ratio < opencv_threshold:
                        passed_opencv = False
                prev_hist = gray

                # Heartbeat: force at least 1 frame every 120s of video regardless of OpenCV
                last_captured_t = batch_frames[-1][1] if batch_frames else (all_analyses[-1].timestamp_fin if all_analyses else 0)
                heartbeat_due = (camera_t - last_captured_t) >= 120

                if not passed_opencv and not heartbeat_due:
                    continue

                # --- DINO already ran in display block, just accumulate for Claude ---

                # --- Acumular frame para Claude (solo si no hay batch pendiente) ---
                batch_frames.append((frame_idx, camera_t, frame))

                # Send batch when: enough frames OR 60s of video without sending
                time_since_last = camera_t - (batch_frames[0][1] if batch_frames else camera_t)
                should_send = (len(batch_frames) >= batch_size) or (len(batch_frames) >= 2 and time_since_last >= 30)
                if should_send and len(pending_futures) < 3:  # max 3 concurrent
                    batch_num += 1
                    batch_wall_times[batch_num] = time.time() - wall_start
                    add_event(camera_t, f"Lote {batch_num}: enviando {len(batch_frames)} frames a Claude...", "info")
                    update_log()
                    fut = executor.submit(
                        run_claude_batch, list(batch_frames), scenario, region
                    )
                    pending_futures.append((fut, batch_num))
                    batch_frames = []

            cap.release()

            # Send remaining frames
            if batch_frames and len(pending_futures) < 3:
                batch_num += 1
                batch_wall_times[batch_num] = time.time() - wall_start
                fut = executor.submit(run_claude_batch, list(batch_frames), scenario, region)
                pending_futures.append((fut, batch_num))
                batch_frames = []

            # Wait for all pending Claude calls
            if pending_futures:
                add_event(video_duration, f"Esperando {len(pending_futures)} resultado(s) de Claude...", "info")
                update_log()
                for fut, bn in pending_futures:
                    fut.result()
                check_claude_result()

            executor.shutdown(wait=False)
            total_wall = time.time() - wall_start
            add_event(video_duration,
                      f"Monitoreo completado | Camara: {fmt_time(video_duration)} | Real: {fmt_time(total_wall)} | {batch_num} lotes", "ok")
            update_log()
            pbar.progress(1.0)
            update_gantt(video_duration)  # Final Gantt update

            # --- Save detailed session log ---
            import json as _json
            from datetime import datetime
            log_data = {
                "session": {
                    "timestamp": datetime.now().isoformat(),
                    "video_file": uploaded.name,
                    "video_duration_s": round(video_duration, 1),
                    "mode": "near_realtime",
                    "config": {
                        "frame_interval": frame_interval,
                        "batch_size": batch_size,
                        "opencv_threshold": opencv_threshold,
                        "enable_dino": enable_dino,
                        "speed": str(speed),
                        "scenario": scenario,
                        "region": region,
                    },
                },
                "metrics": {
                    "total_frames": frame_idx,
                    "frames_to_claude": sum(len(a.frame_ids) for a in all_analyses),
                    "batches": batch_num,
                    "wall_time_s": round(total_wall, 1),
                    "avg_claude_latency_s": round(sum(a.api_latency_seg for a in all_analyses) / max(len(all_analyses), 1), 1),
                    "errors": 0,
                },
                "events": [(fmt_time(t), msg, lvl) for t, msg, lvl in events],
                "check_final_state": {
                    cid: {"status": c.status.value, "evidencia": c.evidencia}
                    for cid, c in check_map.items()
                },
                "check_timeline": {
                    cid: [(fmt_time(t), s) for t, s in entries]
                    for cid, entries in check_timeline.items()
                },
                "analyses": [
                    {
                        "batch": i + 1,
                        "video_t_start": fmt_time(a.timestamp_inicio),
                        "video_t_end": fmt_time(a.timestamp_fin),
                        "wall_t_sent": fmt_time(batch_wall_times.get(i + 1, 0)),
                        "wall_t_received": fmt_time(batch_wall_times.get(i + 1, 0) + a.api_latency_seg),
                        "claude_latency_s": round(a.api_latency_seg, 1),
                        "real_alert_latency_s": round((a.timestamp_fin - a.timestamp_inicio) + a.api_latency_seg, 1),
                        "fase": a.fase,
                        "fase_justificacion": a.fase_justificacion,
                        "checks": [
                            {"id": c.check_id, "status": c.status.value,
                             "confianza": c.confianza, "evidencia": c.evidencia}
                            for c in a.checks
                        ],
                    }
                    for i, a in enumerate(all_analyses)
                ],
            }
            log_filename = f"results/nrt_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(log_filename, "w") as f:
                _json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)
            st.success(f"Log guardado: {log_filename}")

    else:
        # =====================================================
        # MODO BATCH
        # =====================================================
        st.video(uploaded)

        if st.button("Iniciar Analisis", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            steps = {"extraccion": 10, "opencv": 25, "triage": 50, "analisis": 75, "completo": 100, "error": None}

            def on_progress(step, detail):
                pct = steps.get(step, 50)
                if pct is not None:
                    progress_bar.progress(pct)
                status_text.markdown(f"**{step.upper()}**: {detail}")

            with st.spinner("Procesando video..."):
                report = run_pipeline(
                    video_path=video_path,
                    scenario=scenario,
                    frame_interval=frame_interval,
                    batch_size=batch_size,
                    opencv_threshold=opencv_threshold,
                    skip_triage=skip_triage,
                    region=region,
                    on_progress=on_progress,
                )

            progress_bar.progress(100)
            status_text.markdown("**Analisis completado**")
            st.session_state["report"] = report

# --- Resultados batch ---
if mode != "Near Real-Time" and mode != "EPP (Proteccion Personal)" and "report" in st.session_state:
    render_batch_results(st.session_state["report"])

# --- Resultados EPP ---
elif mode == "EPP (Proteccion Personal)" and "epp_timeline" in st.session_state:
    import json
    timeline = st.session_state["epp_timeline"]
    valid_evals = [e for e in timeline if e['result']]

    if not valid_evals:
        st.error("No se obtuvieron resultados validos.")
    else:
        # Metricas agregadas (promedios del timeline)
        avg_casco = sum(e['result']['resumen']['score_casco'] for e in valid_evals) / len(valid_evals)
        avg_chaleco = sum(e['result']['resumen']['score_chaleco'] for e in valid_evals) / len(valid_evals)
        total_alertas = sum(len(e['result'].get('alertas', [])) for e in valid_evals)
        avg_personas = sum(e['result']['total_personas'] for e in valid_evals) / len(valid_evals)
        avg_no_eval = sum(e['result']['resumen'].get('no_evaluables', 0) for e in valid_evals) / len(valid_evals)

        score_class_c = "score-high" if avg_casco >= 80 else ("score-mid" if avg_casco >= 50 else "score-low")
        score_class_ch = "score-high" if avg_chaleco >= 80 else ("score-mid" if avg_chaleco >= 50 else "score-low")

        cols = st.columns(6)
        metrics_epp = [
            (str(len(valid_evals)), "Evaluaciones", ""),
            (f"{avg_personas:.0f}", "Personas (prom)", ""),
            (f"{avg_no_eval:.0f}", "No Evaluables (prom)", ""),
            (f"{avg_casco:.0f}%", "Score Casco (prom)", score_class_c),
            (f"{avg_chaleco:.0f}%", "Score Chaleco (prom)", score_class_ch),
            (str(total_alertas), "Alertas Totales", ""),
        ]
        for col, metric in zip(cols, metrics_epp):
            value, label, css = metric[0], metric[1], metric[2]
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value {css}">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        # Detalle por evaluacion (expandible)
        st.markdown("### Evaluaciones")
        for e in valid_evals:
            r = e['result']
            resumen = r['resumen']
            alertas = r.get('alertas', [])
            t_label = fmt_time(e['timestamp'])
            has_alerts = len(alertas) > 0
            label = f"t={t_label} | {r['total_personas']} personas | Casco: {resumen['score_casco']:.0f}% | Chaleco: {resumen['score_chaleco']:.0f}%"
            if has_alerts:
                label += f" | {len(alertas)} ALERTAS"

            with st.expander(label, expanded=has_alerts):
                personas = r.get('personas', [])
                epp_desglose = [
                    ('EPP01_casco', 'Casco de seguridad', 'rojo'),
                    ('EPP02_chaleco', 'Chaleco reflectante', 'rojo'),
                    ('EPP03_uniforme', 'Uniforme de trabajo', 'amarillo'),
                    ('EPP04_calzado', 'Calzado de seguridad', 'amarillo'),
                    ('EPP05_guantes', 'Guantes', 'amarillo'),
                    ('EPP06_gafas', 'Proteccion ocular', 'gris'),
                    ('EPP07_arnes', 'Arnes de seguridad', 'gris'),
                    ('EPP08_auditiva', 'Proteccion auditiva', 'gris'),
                ]
                for key, nombre, severity_color in epp_desglose:
                    si = sum(1 for p in personas if p.get(key) == 'si')
                    no = sum(1 for p in personas if p.get(key) == 'no')
                    nv = sum(1 for p in personas if p.get(key) in ('no_visible', 'no_aplica'))
                    evaluados = si + no
                    if evaluados > 0:
                        score = si / evaluados * 100
                        color = "verde" if score >= 80 else ("amarillo" if score >= 50 else severity_color)
                        st.markdown(f"""
                        <div style="display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.85rem;">
                            <span class="dot dot-{color}"></span>
                            <span style="width:180px;">{nombre}</span>
                            <strong>{score:.0f}%</strong>
                            <span style="color:#64748b;">({si} ok / {no} falla / {nv} no visible) — evaluado en {evaluados} de {len(personas)}</span>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.85rem;">
                            <span class="dot dot-gris"></span>
                            <span style="width:180px;">{nombre}</span>
                            <span style="color:#64748b;">No evaluable (0 de {len(personas)} personas visibles)</span>
                        </div>""", unsafe_allow_html=True)
                if alertas:
                    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
                    for alerta in alertas:
                        st.markdown(f'<div class="alert-box">{alerta}</div>', unsafe_allow_html=True)
                obs = r.get('observaciones', '')
                if obs:
                    st.markdown(f"<div style='margin-top:8px; color:#94a3b8; font-size:0.82rem;'>{obs}</div>", unsafe_allow_html=True)

        # Metricas de ejecucion
        st.markdown("---")
        st.markdown(f"""
        <div class="metric-card" style="padding:12px;">
            <div style="color:#94a3b8; font-size:0.8rem;">Ejecucion</div>
            <div style="font-size:0.85rem; margin-top:6px;">
                Latencia total: {st.session_state.get('epp_latency', 0):.1f}s |
                Costo total: ${st.session_state.get('epp_cost', 0):.4f} |
                Modelo: Claude Sonnet 4.6 (structured output)
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Descargar JSON completo
        st.download_button(
            "Descargar Timeline Completo (JSON)",
            data=json.dumps([{'timestamp': e['timestamp'], 'result': e['result']} for e in valid_evals], indent=2, ensure_ascii=False),
            file_name="epp_timeline.json",
            mime="application/json",
            use_container_width=True,
        )

elif not uploaded:
    st.markdown("""
    <div style="text-align:center; padding:60px 20px; color:#64748b;">
        <p style="font-size:1.2rem;">Sube un video de una camara de seguridad para iniciar el analisis de compliance</p>
        <p style="font-size:0.9rem;">Formatos soportados: MP4, AVI, MOV, MKV</p>
    </div>
    """, unsafe_allow_html=True)
