"""Sistema de notificaciones para alertas de compliance."""

import json
import logging

import boto3

from .models import CheckStatus, SessionReport, Severity

logger = logging.getLogger(__name__)


def send_alerts(report: SessionReport, sns_topic_arn: str = "", region: str = "us-east-1"):
    """Envía alertas SNS para violaciones críticas detectadas."""
    if not report.alertas_criticas:
        logger.info("Sin alertas críticas para enviar")
        return

    subject = f"ALERTA Compliance - {report.estacion or report.session_id} - {len(report.alertas_criticas)} violaciones"
    body = _build_alert_body(report)

    if not sns_topic_arn:
        logger.warning("SNS topic ARN no configurado. Alerta solo en log:")
        logger.warning(f"\n{body}")
        return

    client = boto3.client("sns", region_name=region)
    client.publish(TopicArn=sns_topic_arn, Subject=subject[:100], Message=body)
    logger.info(f"Alerta enviada a {sns_topic_arn}")


def _build_alert_body(report: SessionReport) -> str:
    """Construye el cuerpo del mensaje de alerta."""
    lines = [
        f"REPORTE DE COMPLIANCE - ESTACION: {report.estacion or report.session_id}",
        f"Fecha: {report.fecha.strftime('%Y-%m-%d %H:%M')}",
        f"Escenario: {report.escenario.value}",
        f"Score: {report.score_compliance:.1f}%",
        "",
        "VIOLACIONES CRITICAS DETECTADAS:",
        "-" * 40,
    ]
    for alerta in report.alertas_criticas:
        lines.append(f"  * {alerta}")

    lines.extend(["", "RESUMEN DE CHECKS:", "-" * 40])
    for check_id, status in sorted(report.resumen_checks.items()):
        icon = {"cumple": "[OK]", "no_cumple": "[FALLA]", "no_visible": "[N/V]", "no_aplica": "[N/A]"}
        lines.append(f"  {icon.get(status.value, '[?]')} {check_id}: {status.value}")

    return "\n".join(lines)


def get_semaphore_data(report: SessionReport) -> list[dict]:
    """Genera datos de semáforo para el dashboard.

    Returns: lista de dicts con check_id, nombre, color (rojo/amarillo/verde/gris), status, severidad
    """
    from .prompts import DESCARGA_CAMION_CHECKS, CARGA_VEHICULOS_CHECKS

    checks_def = DESCARGA_CAMION_CHECKS if report.escenario.value == "descarga_camion" else CARGA_VEHICULOS_CHECKS
    checks_map = {c["id"]: c for c in checks_def}

    semaphores = []
    for check_id, check_def in checks_map.items():
        status = report.resumen_checks.get(check_id, CheckStatus.NO_VISIBLE)
        color = {
            CheckStatus.CUMPLE: "verde",
            CheckStatus.NO_CUMPLE: "rojo",
            CheckStatus.NO_VISIBLE: "gris",
            CheckStatus.NO_APLICA: "gris",
        }[status]
        # Amarillo si no cumple pero severidad baja/media
        if status == CheckStatus.NO_CUMPLE and check_def["severidad"] in ("baja", "media"):
            color = "amarillo"

        semaphores.append({
            "check_id": check_id,
            "nombre": check_def["nombre"],
            "color": color,
            "status": status.value,
            "severidad": check_def["severidad"],
        })

    return semaphores
