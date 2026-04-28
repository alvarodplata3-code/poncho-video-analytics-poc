"""Motor de análisis de video para compliance en estaciones de servicio.

Pipeline de 3 capas:
1. OpenCV: filtro de cambio visual entre frames (costo $0)
2. Nova 2 Lite: triage de actividad relevante (costo bajo)
3. Claude Sonnet 4.6: análisis detallado de compliance (costo medio)
"""

import base64
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import boto3
from botocore.config import Config
import cv2
import numpy as np
from PIL import Image

from .models import (
    CheckResult, CheckStatus, FrameAnalysis, Scenario, SessionReport,
    Severity, TriageResult,
)
from .prompts import TRIAGE_PROMPT, build_analysis_prompt

logger = logging.getLogger(__name__)

# --- Configuración de modelos ---
NOVA2_LITE_MODEL = "us.amazon.nova-2-lite-v1:0"
CLAUDE_SONNET_MODEL = "us.anthropic.claude-sonnet-4-6"
DEFAULT_REGION = "us-east-1"
MAX_WORKERS = 5  # llamadas concurrentes a Bedrock

# --- Estimación de costos (USD por 1M tokens, cross-region US) ---
# Fuente: https://aws.amazon.com/bedrock/pricing/ (verificado 2026-03-18)
COST_NOVA_INPUT = 0.30      # Nova 2 Lite: $0.0003/1K = $0.30/1M
COST_NOVA_OUTPUT = 2.50     # Nova 2 Lite: $0.0025/1K = $2.50/1M
COST_CLAUDE_INPUT = 3.00    # Claude Sonnet 4.6: $0.003/1K = $3.00/1M
COST_CLAUDE_OUTPUT = 15.00  # Claude Sonnet 4.6: $0.015/1K = $15.00/1M
TOKENS_PER_IMAGE = 1_200


def _frame_to_base64(frame: np.ndarray, quality: int = 80) -> str:
    """Convierte un frame OpenCV a base64 JPEG."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


# =============================================================================
# Capa 1: Filtro OpenCV - detección de cambio visual
# =============================================================================

def extract_frames(video_path: str, interval_sec: float = 2.0) -> list[tuple[int, float, np.ndarray]]:
    """Extrae frames del video a intervalo fijo.

    Returns: lista de (frame_id, timestamp_seg, frame_array)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * interval_sec)
    frames = []
    frame_count = 0
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            timestamp = frame_count / fps
            frames.append((frame_id, timestamp, frame))
            frame_id += 1
        frame_count += 1

    cap.release()
    logger.info(f"Extraídos {len(frames)} frames de {video_path} (intervalo: {interval_sec}s)")
    return frames


def filter_static_frames(
    frames: list[tuple[int, float, np.ndarray]],
    threshold: float = 0.02,
) -> list[tuple[int, float, np.ndarray]]:
    """Filtra frames sin cambio visual significativo respecto al anterior.

    Usa diferencia normalizada de histogramas en escala de grises.
    threshold: porcentaje mínimo de cambio para considerar el frame (0-1).
    """
    if not frames:
        return []

    filtered = [frames[0]]  # siempre incluir el primer frame
    prev_gray = cv2.cvtColor(frames[0][2], cv2.COLOR_BGR2GRAY)

    for fid, ts, frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(prev_gray, gray)
        change_ratio = np.count_nonzero(diff > 25) / diff.size

        if change_ratio >= threshold:
            filtered.append((fid, ts, frame))
            prev_gray = gray

    logger.info(f"Filtro OpenCV: {len(frames)} → {len(filtered)} frames ({len(frames) - len(filtered)} descartados)")
    return filtered


# =============================================================================
# Capa 2: Triage con Nova 2 Lite
# =============================================================================

def triage_frames(
    frames: list[tuple[int, float, np.ndarray]],
    region: str = DEFAULT_REGION,
    min_confidence: float = 0.5,
) -> list[tuple[int, float, np.ndarray]]:
    """Filtra frames sin actividad relevante usando Nova 2 Lite (concurrente)."""
    if not frames:
        return []

    def _triage_one(item):
        fid, ts, frame = item
        client = boto3.client("bedrock-runtime", region_name=region)
        b64 = _frame_to_base64(frame)
        try:
            t0 = time.time()
            response = client.converse(
                modelId=NOVA2_LITE_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"image": {"format": "jpeg", "source": {"bytes": base64.standard_b64decode(b64)}}},
                        {"text": TRIAGE_PROMPT},
                    ],
                }],
                inferenceConfig={"maxTokens": 256, "temperature": 0},
            )
            latency = time.time() - t0
            text = response["output"]["message"]["content"][0]["text"]
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(text[start:end])
                if result.get("tiene_actividad", False) and result.get("confianza", 0) >= min_confidence:
                    return item, latency, None
            return None, latency, None
        except Exception as e:
            logger.warning(f"Error en triage frame {fid}: {e}. Incluyendo por precaución.")
            return item, 0, f"triage|frame_{fid}|{type(e).__name__}|{e}"

    passed = []
    latencies = []
    errors = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_triage_one, f): f for f in frames}
        for future in as_completed(futures):
            result, latency, *err = future.result()
            latencies.append(latency)
            if err and err[0]:
                errors.append(err[0])
            if result is not None:
                passed.append(result)

    # Mantener orden original
    frame_ids = {f[0] for f in passed}
    passed = [f for f in frames if f[0] in frame_ids]

    logger.info(f"Triage Nova 2 Lite: {len(frames)} → {len(passed)} frames")
    return passed, latencies, errors


# =============================================================================
# Capa 3: Análisis detallado con Claude Sonnet 4.6
# =============================================================================

def _build_batch_content(batch: list[tuple[int, float, np.ndarray]], prompt: str) -> list[dict]:
    """Construye el contenido multimodal para un lote de frames."""
    content = []
    for fid, ts, frame in batch:
        b64 = _frame_to_base64(frame)
        m, s = divmod(int(ts), 60)
        content.append({"text": f"[Frame {fid} - t={m:02d}:{s:02d}]"})
        content.append({"image": {"format": "jpeg", "source": {"bytes": base64.standard_b64decode(b64)}}})
    content.append({"text": prompt})
    return content


def analyze_batch(
    batch: list[tuple[int, float, np.ndarray]],
    scenario: str,
    region: str = DEFAULT_REGION,
) -> FrameAnalysis:
    """Analiza un lote de frames con Claude Sonnet 4.6."""
    client = boto3.client("bedrock-runtime", region_name=region,
                          config=Config(read_timeout=300))
    prompt = build_analysis_prompt(scenario)
    content = _build_batch_content(batch, prompt)

    t0 = time.time()
    response = client.converse(
        modelId=CLAUDE_SONNET_MODEL,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": 4096, "temperature": 0},
    )
    latency = time.time() - t0

    text = response["output"]["message"]["content"][0]["text"]
    start = text.find("{")
    end = text.rfind("}") + 1
    data = json.loads(text[start:end])

    checks = []
    for c in data.get("checks", []):
        checks.append(CheckResult(
            check_id=c["check_id"],
            nombre=c["nombre"],
            status=CheckStatus(c["status"]),
            severidad=Severity(c["severidad"]),
            confianza=c.get("confianza", 0.5),
            evidencia=c.get("evidencia", ""),
            bbox=c.get("bbox", []),
        ))

    return FrameAnalysis(
        frame_ids=[fid for fid, _, _ in batch],
        timestamp_inicio=batch[0][1],
        timestamp_fin=batch[-1][1],
        fase=data.get("fase", "sin_actividad"),
        fase_justificacion=data.get("fase_justificacion", ""),
        checks=checks,
        resumen=data.get("resumen", ""),
        api_latency_seg=latency,
    )


# =============================================================================
# Pipeline completo
# =============================================================================

def run_pipeline(
    video_path: str,
    scenario: str = "descarga_camion",
    frame_interval: float = 2.0,
    batch_size: int = 4,
    opencv_threshold: float = 0.02,
    triage_confidence: float = 0.5,
    skip_triage: bool = False,
    region: str = DEFAULT_REGION,
    on_progress: callable = None,
) -> SessionReport:
    """Ejecuta el pipeline completo de análisis.

    Args:
        video_path: ruta al archivo de video
        scenario: "descarga_camion" o "carga_vehiculos"
        frame_interval: segundos entre frames extraídos
        batch_size: frames por lote para Claude
        opencv_threshold: umbral de cambio para filtro OpenCV
        triage_confidence: confianza mínima para pasar triage
        skip_triage: si True, salta la capa de Nova 2 Lite
        region: región AWS
        on_progress: callback(step, detail) para reportar progreso
    """
    t_start = time.time()
    report = SessionReport(
        session_id=Path(video_path).stem,
        escenario=Scenario(scenario),
    )

    def progress(step, detail=""):
        if on_progress:
            on_progress(step, detail)
        logger.info(f"[{step}] {detail}")

    # Capa 1: Extraer y filtrar frames
    t0 = time.time()
    progress("extraccion", f"Extrayendo frames cada {frame_interval}s...")
    all_frames = extract_frames(video_path, frame_interval)
    report.total_frames = len(all_frames)
    report.tiempo_extraccion_seg = time.time() - t0

    if not all_frames:
        progress("error", "No se extrajeron frames del video")
        return report

    cap = cv2.VideoCapture(video_path)
    report.duracion_video_seg = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    t0 = time.time()
    progress("opencv", f"Filtrando frames estáticos (umbral: {opencv_threshold})...")
    filtered = filter_static_frames(all_frames, opencv_threshold)
    report.frames_filtrados_opencv = report.total_frames - len(filtered)
    report.tiempo_opencv_seg = time.time() - t0

    # Capa 2: Triage
    if skip_triage:
        active_frames = filtered
        report.frames_filtrados_triage = 0
        report.tiempo_triage_seg = 0
        progress("triage", "Triage omitido (skip_triage=True)")
    else:
        t0 = time.time()
        progress("triage", f"Analizando {len(filtered)} frames con Nova 2 Lite ({MAX_WORKERS} concurrentes)...")
        active_frames, triage_latencies, triage_errors = triage_frames(filtered, region, triage_confidence)
        report.frames_filtrados_triage = len(filtered) - len(active_frames)
        report.tiempo_triage_seg = time.time() - t0
        report.triage_latencies_seg = triage_latencies
        report.api_errors.extend(triage_errors)
        # Costo triage
        n_triage = len(filtered)
        triage_in = n_triage * (TOKENS_PER_IMAGE + 200)
        triage_out = n_triage * 50
        report.costo_triage_usd = (triage_in / 1e6) * COST_NOVA_INPUT + (triage_out / 1e6) * COST_NOVA_OUTPUT

    report.frames_analizados = len(active_frames)

    if not active_frames:
        progress("completo", "No se encontraron frames con actividad relevante")
        report.tiempo_total_seg = time.time() - t_start
        return report

    # Capa 3: Análisis por lotes (concurrente)
    batches = [active_frames[i:i + batch_size] for i in range(0, len(active_frames), batch_size)]
    t0 = time.time()
    progress("analisis", f"Analizando {len(active_frames)} frames en {len(batches)} lotes ({MAX_WORKERS} concurrentes)...")

    def _analyze_one(batch_info):
        idx, batch = batch_info
        return idx, analyze_batch(batch, scenario, region)

    results = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_analyze_one, (i, b)): i for i, b in enumerate(batches)}
        done = 0
        for future in as_completed(futures):
            try:
                idx, analysis = future.result()
                results[idx] = analysis
                done += 1
                progress("analisis", f"Lote {done}/{len(batches)} completado")
            except Exception as e:
                idx = futures[future]
                logger.error(f"Error en lote {idx}: {e}")
                progress("error", f"Error en lote {idx}: {e}")
                report.api_errors.append(f"analysis|batch_{idx}|{type(e).__name__}|{e}")

    # Ordenar resultados por índice
    for i in sorted(results.keys()):
        report.analisis.append(results[i])
        report.analysis_latencies_seg.append(results[i].api_latency_seg)

    report.tiempo_analisis_seg = time.time() - t0

    # Costo análisis
    n_calls = len(batches)
    analysis_in = n_calls * (batch_size * TOKENS_PER_IMAGE + 2000)
    analysis_out = n_calls * 2500
    report.costo_analisis_usd = (analysis_in / 1e6) * COST_CLAUDE_INPUT + (analysis_out / 1e6) * COST_CLAUDE_OUTPUT
    report.costo_estimado_usd = report.costo_triage_usd + report.costo_analisis_usd

    # Consolidar resultados
    _consolidate_report(report)
    report.tiempo_total_seg = time.time() - t_start
    progress("completo", f"Score: {report.score_compliance:.1f}% | Tiempo: {report.tiempo_total_seg:.0f}s | Costo: ${report.costo_estimado_usd:.4f}")
    return report


def _consolidate_report(report: SessionReport):
    """Consolida los resultados de todos los análisis en el reporte."""
    # Para cada check, tomar el peor estado encontrado
    priority = {CheckStatus.NO_CUMPLE: 0, CheckStatus.CUMPLE: 1, CheckStatus.NO_VISIBLE: 2, CheckStatus.NO_APLICA: 3}

    for analysis in report.analisis:
        for check in analysis.checks:
            current = report.resumen_checks.get(check.check_id)
            if current is None or priority.get(check.status, 3) < priority.get(current, 3):
                report.resumen_checks[check.check_id] = check.status
                # Alertas críticas
                if check.status == CheckStatus.NO_CUMPLE and check.severidad == Severity.CRITICA:
                    alerta = f"[{check.check_id}] {check.nombre}: {check.evidencia}"
                    if alerta not in report.alertas_criticas:
                        report.alertas_criticas.append(alerta)

    # Calcular score
    evaluados = [s for s in report.resumen_checks.values() if s in (CheckStatus.CUMPLE, CheckStatus.NO_CUMPLE)]
    if evaluados:
        cumple = sum(1 for s in evaluados if s == CheckStatus.CUMPLE)
        report.score_compliance = (cumple / len(evaluados)) * 100
