"""Modelos de datos para el análisis de compliance en estaciones de servicio."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class CheckStatus(str, Enum):
    CUMPLE = "cumple"
    NO_CUMPLE = "no_cumple"
    NO_VISIBLE = "no_visible"
    NO_APLICA = "no_aplica"


class Severity(str, Enum):
    CRITICA = "critica"
    ALTA = "alta"
    MEDIA = "media"
    BAJA = "baja"


class Scenario(str, Enum):
    DESCARGA_CAMION = "descarga_camion"
    CARGA_VEHICULOS = "carga_vehiculos"


class CheckResult(BaseModel):
    """Resultado de un check individual de compliance."""
    check_id: str
    nombre: str
    status: CheckStatus
    severidad: Severity
    confianza: float = Field(ge=0, le=1, description="Nivel de confianza del modelo 0-1")
    evidencia: str = Field(default="", description="Descripción de lo observado en el frame")
    bbox: list[float] = Field(default_factory=list, description="Bounding box normalizado [x_min, y_min, x_max, y_max] 0-1")


class FrameAnalysis(BaseModel):
    """Resultado del análisis de un frame o lote de frames."""
    frame_ids: list[int] = Field(description="IDs de los frames analizados en este lote")
    timestamp_inicio: float = Field(description="Segundo del video del primer frame")
    timestamp_fin: float = Field(description="Segundo del video del último frame")
    fase: str = Field(default="sin_actividad", description="Fase del proceso de descarga")
    fase_justificacion: str = Field(default="", description="Justificación de la fase determinada")
    checks: list[CheckResult]
    resumen: str = Field(default="", description="Resumen breve de lo observado")
    api_latency_seg: float = Field(default=0, description="Tiempo de la llamada a Bedrock en segundos")


class TriageResult(BaseModel):
    """Resultado del triage con Nova 2 Lite."""
    frame_id: int
    tiene_actividad: bool
    descripcion: str = ""
    confianza: float = Field(ge=0, le=1)
    api_latency_seg: float = Field(default=0, description="Tiempo de la llamada a Bedrock en segundos")


class SessionReport(BaseModel):
    """Reporte consolidado de una sesión de descarga completa."""
    session_id: str
    estacion: str = ""
    escenario: Scenario
    fecha: datetime = Field(default_factory=datetime.now)
    duracion_video_seg: float = 0
    total_frames: int = 0
    frames_filtrados_opencv: int = 0
    frames_filtrados_triage: int = 0
    frames_analizados: int = 0
    analisis: list[FrameAnalysis] = []
    resumen_checks: dict[str, CheckStatus] = Field(
        default_factory=dict,
        description="Estado consolidado de cada check (peor estado encontrado)"
    )
    alertas_criticas: list[str] = Field(default_factory=list)
    score_compliance: float = Field(
        default=0, ge=0, le=100,
        description="Porcentaje de checks en cumplimiento"
    )
    # Métricas de rendimiento y costo
    tiempo_total_seg: float = 0
    tiempo_extraccion_seg: float = 0
    tiempo_opencv_seg: float = 0
    tiempo_triage_seg: float = 0
    tiempo_analisis_seg: float = 0
    costo_estimado_usd: float = 0
    costo_triage_usd: float = 0
    costo_analisis_usd: float = 0
    # Latencias individuales de API
    triage_latencies_seg: list[float] = Field(default_factory=list)
    analysis_latencies_seg: list[float] = Field(default_factory=list)
    # Errores de API
    api_errors: list[str] = Field(default_factory=list)
