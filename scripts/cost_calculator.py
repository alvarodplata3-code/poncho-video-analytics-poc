"""Calculadora de costos - Video Analytics Grupo Most.

Dos escenarios:
1. BATCH: Video grabado -> S3 -> Lambda procesa -> resultados
2. NEAR REAL-TIME: Camara -> KVS -> Lambda -> Bedrock -> alerta inmediata

Parametros del cliente:
- 4 descargas/mes por estacion, 40 min cada una
- Camaras DAHUA 1080p 4Mbps
- Etapas: 90 -> 130 -> 1,500 estaciones

Actualizado: 2026-03-19
"""

# ============================================================
# Precios us-east-1 (verificados 2026-03-19)
# ============================================================

PRICES = {
    # Bedrock - Claude Sonnet 4.6 (Cross-region US)
    "claude_input_1M": 3.00,
    "claude_output_1M": 15.00,
    # Bedrock - Nova 2 Lite (Cross-region US)
    "nova_input_1M": 0.30,
    "nova_output_1M": 2.50,
    # S3
    "s3_gb_month": 0.023,
    "s3_put_per_1k": 0.005,
    "s3_get_per_1k": 0.0004,
    # Lambda
    "lambda_gb_sec": 0.0000166667,
    "lambda_req_per_1M": 0.20,
    # Kinesis Video Streams
    "kvs_ingest_per_gb": 0.0085,
    "kvs_consume_per_gb": 0.0085,
    "kvs_storage_gb_month": 0.023,
    # DynamoDB (on-demand)
    "ddb_write_per_1M": 1.25,
    "ddb_read_per_1M": 0.25,
    "ddb_storage_gb_month": 0.25,
    # SNS
    "sns_sms_per_msg": 0.0075,
    # CloudWatch
    "cw_logs_ingest_per_gb": 0.50,
}

# ============================================================
# Parametros del caso de uso
# ============================================================

PARAMS = {
    "descargas_mes_por_estacion": 4,
    "duracion_descarga_min": 40,
    "frame_interval_sec": 2,
    "bitrate_mbps": 4,
    # Tokens
    "tokens_por_imagen": 1_200,
    "analysis_prompt_tokens": 2_000,
    "analysis_output_tokens": 2_500,
    "batch_size": 20,
    # Filtros
    "opencv_filter_pct": 0.74,
    # Tamaños
    "frame_size_kb": 100,
    "json_result_kb": 5,
    # Lambda config
    "lambda_extract_mb": 256,
    "lambda_extract_sec": 1,
    "lambda_bedrock_mb": 512,
    "lambda_bedrock_sec": 60,
    # KVS retention (dias) para near real-time
    "kvs_retention_days": 1,
    # DynamoDB
    "ddb_result_kb": 2,
    # CloudWatch logs estimado por descarga
    "cw_logs_kb_per_descarga": 50,
}

STAGES = [
    {"nombre": "Etapa 1 - CABA + Prov. Buenos Aires", "estaciones": 90},
    {"nombre": "Etapa 2 - Nacional (propias)", "estaciones": 130},
    {"nombre": "Etapa 3 - Nacional (abanderadas)", "estaciones": 1_500},
]


def bedrock_cost(llamadas, batch_size, tok_img, tok_prompt, tok_output, price_in, price_out):
    inp = llamadas * (batch_size * tok_img + tok_prompt)
    out = llamadas * tok_output
    return (inp / 1e6) * price_in + (out / 1e6) * price_out


def print_header(title):
    sep = '#' * 70
    print(f"\n{sep}")
    print(f"# {title}")
    print(f"{sep}")


def calculate_common(p):
    """Valores comunes a ambos escenarios."""
    frames_por_descarga = (p["duracion_descarga_min"] * 60) // p["frame_interval_sec"]
    frames_analizar = int(frames_por_descarga * (1 - p["opencv_filter_pct"]))
    llamadas_por_descarga = frames_analizar // p["batch_size"]
    video_size_gb = (p["duracion_descarga_min"] * 60 * p["bitrate_mbps"]) / (8 * 1024)
    return frames_por_descarga, frames_analizar, llamadas_por_descarga, video_size_gb


def scenario_batch():
    """Escenario 1: Video grabado -> S3 -> procesamiento batch."""
    p = PRICES
    c = PARAMS
    frames_por_descarga, frames_analizar, llamadas_por_descarga, video_gb = calculate_common(c)

    print_header("ESCENARIO 1: BATCH (post-descarga)")
    print(f"\nFlujo: Camara graba -> video a S3 -> Lambda procesa -> resultados a DynamoDB")
    print(f"Latencia: minutos despues de subir el video")
    print(f"\n  {frames_por_descarga} frames/descarga -> OpenCV filtra 74% -> {frames_analizar} analizados -> {llamadas_por_descarga} llamadas Bedrock")

    for stage in STAGES:
        n = stage["estaciones"]
        descargas = n * c["descargas_mes_por_estacion"]
        llamadas = descargas * llamadas_por_descarga

        # Bedrock
        c_claude = bedrock_cost(llamadas, c["batch_size"], c["tokens_por_imagen"],
                                c["analysis_prompt_tokens"], c["analysis_output_tokens"],
                                p["claude_input_1M"], p["claude_output_1M"])
        c_nova = bedrock_cost(llamadas, c["batch_size"], c["tokens_por_imagen"],
                              c["analysis_prompt_tokens"], c["analysis_output_tokens"],
                              p["nova_input_1M"], p["nova_output_1M"])

        # S3: videos + resultados JSON
        s3_storage = (descargas * video_gb + descargas * c["json_result_kb"] / (1024 * 1024)) * p["s3_gb_month"]
        s3_requests = (descargas * p["s3_put_per_1k"] / 1000) + (llamadas * p["s3_get_per_1k"] / 1000)
        c_s3 = s3_storage + s3_requests

        # Lambda: 1 invocacion por descarga (procesa todo el video)
        # Frame extraction + Bedrock calls
        lambda_extract = descargas * (c["lambda_extract_mb"] / 1024) * (frames_por_descarga * c["lambda_extract_sec"])
        lambda_bedrock = descargas * (c["lambda_bedrock_mb"] / 1024) * (llamadas_por_descarga * c["lambda_bedrock_sec"])
        c_lambda = (lambda_extract + lambda_bedrock) * p["lambda_gb_sec"] + (descargas * (1 + llamadas_por_descarga)) * p["lambda_req_per_1M"] / 1e6

        # DynamoDB
        writes = descargas * llamadas_por_descarga
        c_ddb = (writes / 1e6) * p["ddb_write_per_1M"] + 0.25  # minimo storage

        # SNS
        c_sns = descargas * p["sns_sms_per_msg"]

        # CloudWatch
        c_cw = (descargas * c["cw_logs_kb_per_descarga"] / (1024 * 1024)) * p["cw_logs_ingest_per_gb"]

        total_claude = c_claude + c_s3 + c_lambda + c_ddb + c_sns + c_cw
        total_nova = c_nova + c_s3 + c_lambda + c_ddb + c_sns + c_cw
        infra = c_s3 + c_lambda + c_ddb + c_sns + c_cw

        print(f"\n{'=' * 70}")
        print(f"{stage['nombre']} ({n} estaciones) - {descargas:,} descargas/mes")
        print(f"{'=' * 70}")
        print(f"\n  {'Componente':<30} {'Claude Sonnet':>14} {'Nova 2 Lite':>14}")
        print(f"  {'─' * 58}")
        print(f"  {'Bedrock (analisis)':<30} ${c_claude:>12,.2f}  ${c_nova:>12,.2f}")
        print(f"  {'S3 (video + resultados)':<30} ${c_s3:>12,.2f}  ${c_s3:>12,.2f}")
        print(f"  {'Lambda (procesamiento)':<30} ${c_lambda:>12,.2f}  ${c_lambda:>12,.2f}")
        print(f"  {'DynamoDB (resultados)':<30} ${c_ddb:>12,.2f}  ${c_ddb:>12,.2f}")
        print(f"  {'SNS (alertas SMS)':<30} ${c_sns:>12,.2f}  ${c_sns:>12,.2f}")
        print(f"  {'CloudWatch (logs)':<30} ${c_cw:>12,.2f}  ${c_cw:>12,.2f}")
        print(f"  {'─' * 58}")
        print(f"  {'TOTAL MENSUAL':<30} ${total_claude:>12,.2f}  ${total_nova:>12,.2f}")
        print(f"  {'Por estacion/mes':<30} ${total_claude/n:>12,.2f}  ${total_nova/n:>12,.2f}")
        print(f"  {'Por descarga':<30} ${total_claude/descargas:>12,.2f}  ${total_nova/descargas:>12,.2f}")
        print(f"\n  Infra (sin Bedrock): ${infra:,.2f}/mes (${infra/n:.2f}/estacion)")


def scenario_realtime():
    """Escenario 2: Near real-time con Kinesis Video Streams."""
    p = PRICES
    c = PARAMS
    frames_por_descarga, frames_analizar, llamadas_por_descarga, video_gb = calculate_common(c)

    print_header("ESCENARIO 2: NEAR REAL-TIME (alertas inmediatas)")
    print(f"\nFlujo: Camara RTSP -> KVS -> Lambda extrae frames -> Bedrock -> SNS alerta")
    print(f"Latencia: ~15s (Nova) / ~60s (Claude) desde la violacion hasta la alerta")
    print(f"\n  {frames_por_descarga} frames/descarga -> OpenCV filtra 74% -> {frames_analizar} analizados -> {llamadas_por_descarga} llamadas Bedrock")

    for stage in STAGES:
        n = stage["estaciones"]
        descargas = n * c["descargas_mes_por_estacion"]
        llamadas = descargas * llamadas_por_descarga

        # Bedrock (igual que batch)
        c_claude = bedrock_cost(llamadas, c["batch_size"], c["tokens_por_imagen"],
                                c["analysis_prompt_tokens"], c["analysis_output_tokens"],
                                p["claude_input_1M"], p["claude_output_1M"])
        c_nova = bedrock_cost(llamadas, c["batch_size"], c["tokens_por_imagen"],
                              c["analysis_prompt_tokens"], c["analysis_output_tokens"],
                              p["nova_input_1M"], p["nova_output_1M"])

        # KVS: ingestion + consumption + storage
        total_video_gb = descargas * video_gb
        kvs_ingest = total_video_gb * p["kvs_ingest_per_gb"]
        kvs_consume = total_video_gb * p["kvs_consume_per_gb"]  # Lambda consume todo
        # Storage: solo retención corta (1 día), pero las descargas se distribuyen en el mes
        # En promedio, almacenamos 1 día de video a la vez
        daily_descargas = descargas / 30
        kvs_storage = daily_descargas * video_gb * c["kvs_retention_days"] * p["kvs_storage_gb_month"]
        c_kvs = kvs_ingest + kvs_consume + kvs_storage

        # S3: solo resultados JSON + video archivado (opcional)
        s3_archive = total_video_gb * p["s3_gb_month"]
        s3_json = (descargas * c["json_result_kb"] / (1024 * 1024)) * p["s3_gb_month"]
        c_s3 = s3_archive + s3_json

        # Lambda: frame extraction continua durante cada descarga
        # 1 invocacion cada 2s durante 40 min = 1,200 invocaciones por descarga
        extract_invocations = descargas * frames_por_descarga
        lambda_extract = extract_invocations * (c["lambda_extract_mb"] / 1024) * c["lambda_extract_sec"]
        # Bedrock calls: 1 cada ~40s (batch 20 x 2s)
        bedrock_invocations = descargas * llamadas_por_descarga
        lambda_bedrock = bedrock_invocations * (c["lambda_bedrock_mb"] / 1024) * c["lambda_bedrock_sec"]
        total_invocations = extract_invocations + bedrock_invocations
        c_lambda = (lambda_extract + lambda_bedrock) * p["lambda_gb_sec"] + total_invocations * p["lambda_req_per_1M"] / 1e6

        # DynamoDB
        writes = descargas * llamadas_por_descarga
        c_ddb = (writes / 1e6) * p["ddb_write_per_1M"] + 0.25

        # SNS
        c_sns = descargas * p["sns_sms_per_msg"]

        # CloudWatch
        c_cw = (descargas * c["cw_logs_kb_per_descarga"] / (1024 * 1024)) * p["cw_logs_ingest_per_gb"]

        total_claude = c_claude + c_kvs + c_s3 + c_lambda + c_ddb + c_sns + c_cw
        total_nova = c_nova + c_kvs + c_s3 + c_lambda + c_ddb + c_sns + c_cw
        infra = c_kvs + c_s3 + c_lambda + c_ddb + c_sns + c_cw

        print(f"\n{'=' * 70}")
        print(f"{stage['nombre']} ({n} estaciones) - {descargas:,} descargas/mes")
        print(f"{'=' * 70}")
        print(f"\n  {'Componente':<30} {'Claude Sonnet':>14} {'Nova 2 Lite':>14}")
        print(f"  {'─' * 58}")
        print(f"  {'Bedrock (analisis)':<30} ${c_claude:>12,.2f}  ${c_nova:>12,.2f}")
        print(f"  {'KVS (ingesta+consumo+store)':<30} ${c_kvs:>12,.2f}  ${c_kvs:>12,.2f}")
        print(f"  {'S3 (archivo video+JSON)':<30} ${c_s3:>12,.2f}  ${c_s3:>12,.2f}")
        print(f"  {'Lambda (extract+Bedrock)':<30} ${c_lambda:>12,.2f}  ${c_lambda:>12,.2f}")
        print(f"  {'DynamoDB (resultados)':<30} ${c_ddb:>12,.2f}  ${c_ddb:>12,.2f}")
        print(f"  {'SNS (alertas SMS)':<30} ${c_sns:>12,.2f}  ${c_sns:>12,.2f}")
        print(f"  {'CloudWatch (logs)':<30} ${c_cw:>12,.2f}  ${c_cw:>12,.2f}")
        print(f"  {'─' * 58}")
        print(f"  {'TOTAL MENSUAL':<30} ${total_claude:>12,.2f}  ${total_nova:>12,.2f}")
        print(f"  {'Por estacion/mes':<30} ${total_claude/n:>12,.2f}  ${total_nova/n:>12,.2f}")
        print(f"  {'Por descarga':<30} ${total_claude/descargas:>12,.2f}  ${total_nova/descargas:>12,.2f}")
        print(f"\n  Infra (sin Bedrock): ${infra:,.2f}/mes (${infra/n:.2f}/estacion)")


def summary():
    """Tabla resumen comparativa."""
    p = PRICES
    c = PARAMS
    _, frames_analizar, llamadas_por_descarga, video_gb = calculate_common(c)

    print_header("RESUMEN COMPARATIVO")
    print(f"\n  {'Escenario':<40} {'90 est.':>12} {'130 est.':>12} {'1,500 est.':>12}")
    print(f"  {'─' * 76}")

    for label, model_in, model_out in [
        ("Batch + Claude", p["claude_input_1M"], p["claude_output_1M"]),
        ("Batch + Nova", p["nova_input_1M"], p["nova_output_1M"]),
        ("Near RT + Claude", p["claude_input_1M"], p["claude_output_1M"]),
        ("Near RT + Nova", p["nova_input_1M"], p["nova_output_1M"]),
    ]:
        costs = []
        for stage in STAGES:
            n = stage["estaciones"]
            descargas = n * c["descargas_mes_por_estacion"]
            llamadas = descargas * llamadas_por_descarga
            bedrock = bedrock_cost(llamadas, c["batch_size"], c["tokens_por_imagen"],
                                   c["analysis_prompt_tokens"], c["analysis_output_tokens"],
                                   model_in, model_out)
            # Rough infra estimate
            if "RT" in label:
                infra = descargas * video_gb * (p["kvs_ingest_per_gb"] + p["kvs_consume_per_gb"]) + \
                        descargas * video_gb * p["s3_gb_month"] + \
                        descargas * 0.02 + 3  # lambda + ddb + sns + cw approx
            else:
                infra = descargas * video_gb * p["s3_gb_month"] + descargas * 0.01 + 2
            costs.append(bedrock + infra)
        print(f"  {label:<40} ${costs[0]:>10,.0f}  ${costs[1]:>10,.0f}  ${costs[2]:>10,.0f}")

    print(f"\n  Nota: Bedrock representa >90% del costo total en todos los escenarios.")
    print(f"  La diferencia entre Batch y Near RT es principalmente KVS (~$0.017/GB).")


if __name__ == "__main__":
    scenario_batch()
    print("\n")
    scenario_realtime()
    print("\n")
    summary()
