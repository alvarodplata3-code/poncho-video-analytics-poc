"""Prompts estructurados para análisis de compliance con Bedrock Vision."""

TRIAGE_PROMPT = """Analiza esta imagen de una cámara de seguridad en una estación de servicio de combustible.

Responde SOLO con JSON válido:
{
  "tiene_actividad": true/false,
  "descripcion": "breve descripción de lo que se observa",
  "confianza": 0.0-1.0
}

Criterios para tiene_actividad=true:
- Hay personas visibles realizando alguna acción
- Hay un camión cisterna y se observa actividad de descarga
- Se observa manipulación de mangueras, conos, equipos
- Hay vehículos siendo cargados de combustible

Criterios para tiene_actividad=false:
- Escena vacía o solo infraestructura sin personas
- Camión estacionado sin actividad visible
- Sin cambios respecto a una escena estática"""

# --- Checklist de descarga de camión cisterna ---

DESCARGA_CAMION_CHECKS = [
    {"id": "DC01", "nombre": "Luces encendidas en zona de despacho", "severidad": "alta",
     "instruccion": "Verifica si las luces del área de descarga están encendidas y la zona está bien iluminada."},
    {"id": "DC02", "nombre": "Uso de celular en playa", "severidad": "critica",
     "instruccion": "Detecta si alguna persona está usando un teléfono celular en la zona de descarga. Esto es una violación crítica de seguridad."},
    {"id": "DC03", "nombre": "Operario habilita el sector de descarga", "severidad": "alta",
     "instruccion": "Verifica si el operario de la estación está presente y ha habilitado/delimitado el sector de descarga."},
    {"id": "DC04", "nombre": "Desplazamiento sobre/debajo mangueras", "severidad": "critica",
     "instruccion": "Detecta si alguna persona camina sobre o debajo de las mangueras de descarga. Esto es una violación crítica."},
    {"id": "DC05", "nombre": "Colocación de guantes", "severidad": "alta",
     "instruccion": "Verifica si el operario que manipula la descarga tiene guantes puestos."},
    {"id": "DC06", "nombre": "Tiempo de espera del playero", "severidad": "media",
     "instruccion": "Observa si hay demora excesiva en la llegada del playero/operario al área de descarga."},
    {"id": "DC07", "nombre": "Camión y cisterna calzados con tacos", "severidad": "critica",
     "instruccion": "Verifica si el camión cisterna tiene tacos/calzas colocados bajo las ruedas en ambas direcciones para evitar desplazamiento."},
    {"id": "DC08", "nombre": "Uso de EPP completo", "severidad": "critica",
     "instruccion": "Verifica si TODO el personal presente en la zona de descarga usa Equipo de Protección Personal completo: casco, guantes, calzado de seguridad, ropa de trabajo. Si hay múltiples operarios, TODOS deben cumplir. Si al menos uno no cumple, el check es no_cumple."},
    {"id": "DC09", "nombre": "Tambor y baldes de material absorbente", "severidad": "alta",
     "instruccion": "Verifica si hay tambores o baldes con material absorbente disponibles cerca de la zona de descarga para contener derrames. El material absorbente típicamente es una bolsa roja con arena/vermiculita, un tambor con aserrín, o baldes metálicos con absorbente granulado. NO confundir con señalización (caballetes, carteles), tapas de bocas de tanque, ni otros elementos de la estación."},
    {"id": "DC10", "nombre": "Extinguidor junto a bolsa amarilla", "severidad": "critica",
     "instruccion": "Verifica si hay un extinguidor de incendios colocado junto a la bolsa amarilla de emergencia en la zona de descarga."},
    {"id": "DC11", "nombre": "Conos en perímetro", "severidad": "alta",
     "instruccion": "Verifica si se han colocado conos de seguridad móviles (típicamente naranjas o amarillos, de forma cónica triangular, ~50cm de alto) delimitando el perímetro de la zona de descarga. NO confundir con: tapas de bocas de tanque subterráneo (círculos planos en el suelo de colores verde, azul, amarillo), vallas fijas amarillas, ni caballetes de señalización."},
    {"id": "DC12", "nombre": "Colocación manguera depósito suelo", "severidad": "media",
     "instruccion": "Verifica si la manguera de descarga está apoyada directamente sobre el suelo SIN protección (bandeja, soporte o lona). Es normal que la manguera toque el suelo entre el camión y la boca de descarga; lo que se evalúa es si hay algún elemento de protección debajo para evitar daño o contaminación."},
    {"id": "DC13", "nombre": "Manguera conectada al camión", "severidad": "alta",
     "instruccion": "Verifica si la manguera de descarga está correctamente conectada al camión cisterna."},
    {"id": "DC14", "nombre": "Operario con casco y guantes (EPP)", "severidad": "critica",
     "instruccion": "Verifica específicamente si TODOS los operarios en la zona de descarga tienen casco de seguridad y guantes puestos. Esto incluye tanto al chofer del camión como al playero/operario de la estación. Si al menos uno no tiene casco, el check es no_cumple. Una gorra o visera NO es casco de seguridad."},
    {"id": "DC15", "nombre": "Pruebas de combustible realizadas", "severidad": "alta",
     "instruccion": "Observa si el operario realiza las pruebas de calidad del combustible (toma de muestras)."},
    {"id": "DC16", "nombre": "Pruebas tiradas en rejilla del suelo", "severidad": "media",
     "instruccion": "Detecta si las muestras de prueba de combustible son descartadas en las rejillas del suelo (práctica incorrecta)."},
    {"id": "DC17", "nombre": "Cliente fumando", "severidad": "critica",
     "instruccion": "Detecta si alguna persona está fumando en la zona de descarga o cercanías. Violación crítica de seguridad."},
    {"id": "DC18", "nombre": "Tiempo total del proceso de descarga", "severidad": "baja",
     "instruccion": "Registra observaciones sobre el tiempo y progreso del proceso de descarga."},
    {"id": "DC19", "nombre": "Cartelería cercana al vallado", "severidad": "media",
     "instruccion": "Verifica si existe cartelería de seguridad visible cerca del vallado/perímetro de la zona de descarga."},
    {"id": "DC20", "nombre": "Camión en sentido de escape", "severidad": "critica",
     "instruccion": "Verifica si el camión cisterna puede salir avanzando hacia adelante sin necesidad de retroceder ni maniobrar. 'Sentido de escape' significa que el camión tiene vía libre hacia adelante para evacuar rápidamente. No importa hacia dónde apunta la cabina respecto a la calle, sino si puede avanzar y salir sin obstáculos. Columnas, techos o estructuras laterales de la estación NO son obstáculos si el camión puede pasar entre ellas."},
    {"id": "DC21", "nombre": "Manguera recuperación de vapor con conexión a tierra", "severidad": "critica",
     "instruccion": "Verifica si la manguera de recuperación de vapor está conectada y si existe conexión a tierra para evitar chispas estáticas."},
]

# --- Checklist de carga de vehículos ---

CARGA_VEHICULOS_CHECKS = [
    {"id": "CV01", "nombre": "Despacho con luces encendidas", "severidad": "alta",
     "instruccion": "Verifica si la zona de despacho tiene iluminación adecuada."},
    {"id": "CV02", "nombre": "Uso de celular en playa", "severidad": "critica",
     "instruccion": "Detecta si alguna persona usa celular en la zona de despacho."},
    {"id": "CV03", "nombre": "Cuenta vehículos", "severidad": "baja",
     "instruccion": "Cuenta el número de vehículos visibles en la playa de despacho."},
    {"id": "CV04", "nombre": "Desplazamiento sobre/debajo mangueras", "severidad": "critica",
     "instruccion": "Detecta si personas caminan sobre o debajo de las mangueras de despacho."},
    {"id": "CV05", "nombre": "Tipo de vehículos", "severidad": "baja",
     "instruccion": "Identifica los tipos de vehículos presentes (auto, camioneta, moto, camión)."},
    {"id": "CV06", "nombre": "Tiempo de espera del playero", "severidad": "media",
     "instruccion": "Observa si hay demora en la atención del playero al vehículo."},
    {"id": "CV07", "nombre": "Limpia parabrisas", "severidad": "baja",
     "instruccion": "Detecta si el playero realiza limpieza de parabrisas durante el despacho."},
    {"id": "CV08", "nombre": "Falta de uso de EPP", "severidad": "alta",
     "instruccion": "Verifica si el playero usa EPP adecuado durante el despacho."},
    {"id": "CV09", "nombre": "Despacho en bidón sin ambos conos", "severidad": "critica",
     "instruccion": "Si se despacha combustible en bidón, verifica que haya dos conos de seguridad delimitando."},
    {"id": "CV10", "nombre": "Vehículo sale en dirección equivocada", "severidad": "alta",
     "instruccion": "Detecta si un vehículo sale de la estación en dirección contraria al flujo establecido."},
    {"id": "CV11", "nombre": "Mangueras tocando el suelo", "severidad": "media",
     "instruccion": "Verifica si las mangueras de despacho tocan el suelo cuando no están en uso."},
    {"id": "CV12", "nombre": "Despacho en vehículo en sentido contrario", "severidad": "alta",
     "instruccion": "Detecta si se despacha combustible a un vehículo estacionado en sentido contrario."},
    {"id": "CV13", "nombre": "Identificación Mujer/Hombre", "severidad": "baja",
     "instruccion": "Identifica el género de las personas visibles en la escena."},
    {"id": "CV14", "nombre": "Moto carga con casco", "severidad": "media",
     "instruccion": "Si hay una moto cargando combustible, verifica si el conductor tiene casco puesto."},
    {"id": "CV15", "nombre": "Moto número de ocupantes", "severidad": "baja",
     "instruccion": "Si hay una moto, cuenta el número de ocupantes."},
    {"id": "CV16", "nombre": "Distancia entre auto y surtidor", "severidad": "media",
     "instruccion": "Evalúa si la distancia entre el vehículo y el surtidor es adecuada."},
    {"id": "CV17", "nombre": "Reposición en playa sin delimitación", "severidad": "alta",
     "instruccion": "Detecta si se realiza reposición de productos en la playa sin delimitación de seguridad."},
    {"id": "CV18", "nombre": "Cliente despachando", "severidad": "alta",
     "instruccion": "Detecta si un cliente está operando el surtidor en lugar del playero (autoservicio no autorizado)."},
    {"id": "CV19", "nombre": "Tiempo en fila para llegar al surtidor", "severidad": "baja",
     "instruccion": "Observa si hay fila de vehículos esperando y estima el tiempo de espera."},
    {"id": "CV20", "nombre": "Cliente mal ubicado durante trabajo bajo capot", "severidad": "alta",
     "instruccion": "Si se realiza trabajo bajo el capot, verifica que el cliente esté en posición segura."},
    {"id": "CV21", "nombre": "Despacho con manguera tirante", "severidad": "media",
     "instruccion": "Detecta si la manguera de despacho está excesivamente tirante/tensionada."},
    {"id": "CV22", "nombre": "Falta de EPP en tareas de descarga de camión", "severidad": "critica",
     "instruccion": "Si hay descarga de camión simultánea, verifica EPP del personal involucrado."},
    {"id": "CV23", "nombre": "Despacho en bidón sin supervisión", "severidad": "critica",
     "instruccion": "Detecta si se despacha combustible en bidón sin supervisión del playero."},
]


def build_analysis_prompt(scenario: str) -> str:
    """Construye el prompt de análisis detallado para Claude Sonnet."""
    checks = DESCARGA_CAMION_CHECKS if scenario == "descarga_camion" else CARGA_VEHICULOS_CHECKS
    scenario_name = "descarga de camión cisterna" if scenario == "descarga_camion" else "carga de vehículos"

    checks_text = ""
    for c in checks:
        checks_text += f'\n- {c["id"]}: {c["nombre"]} [Severidad: {c["severidad"]}]\n  Instrucción: {c["instruccion"]}'

    return f"""Eres un auditor experto en seguridad industrial para estaciones de servicio de combustible.
Analiza las imágenes proporcionadas de una cámara de seguridad durante el proceso de {scenario_name}.

PASO 1 - DETERMINA LA FASE ACTUAL:
Observa las imágenes e identifica en qué fase del proceso de descarga nos encontramos:

- "llegada": El camión cisterna está llegando o recién estacionado. No hay equipamiento de seguridad desplegado aún.
- "preparacion": Se están colocando elementos de seguridad (conos, extintores, material absorbente) pero la manguera aún no está conectada.
- "conexion": El operario está conectando mangueras, preparando la descarga. Equipamiento de seguridad ya desplegado.
- "descarga_activa": La descarga está en curso. Mangueras conectadas, combustible fluyendo.
- "sin_actividad": No hay proceso de descarga visible.

PASO 2 - EVALÚA SOLO LOS CHECKS RELEVANTES A LA FASE:

Checks por fase (evalúa los de la fase actual Y todas las fases anteriores):
- llegada: DC01, DC07, DC20
- preparacion: DC09, DC10, DC11, DC19
- conexion: DC03, DC05, DC06, DC08, DC13, DC14, DC21
- descarga_activa: DC02, DC04, DC08, DC12, DC14, DC15, DC16, DC17, DC18

Checks disponibles:
{checks_text}

Responde SOLO con JSON válido con esta estructura exacta:
{{
  "fase": "llegada|preparacion|conexion|descarga_activa|sin_actividad",
  "fase_justificacion": "breve explicación de por qué determinaste esta fase",
  "checks": [
    {{
      "check_id": "ID del check",
      "nombre": "nombre del check",
      "status": "cumple|no_cumple|no_visible|no_aplica",
      "severidad": "critica|alta|media|baja",
      "confianza": 0.0-1.0,
      "evidencia": "descripción breve de lo observado que justifica el status"
    }}
  ]
}}

Reglas:
- Solo incluye checks relevantes a la fase determinada (fase actual + fases anteriores)
- Usa "no_visible" si el elemento no se puede verificar desde el ángulo de la cámara
- Usa "no_aplica" si la situación del check no está ocurriendo en la escena
- IMPORTANTE: Solo marca "no_cumple" si tienes confianza >= 0.6 de que hay una violación real y clara. Si sospechas una violación pero no puedes confirmarla visualmente (confianza < 0.6), marca como "no_visible" y explica la duda en la evidencia
- La evidencia debe ser específica y descriptiva"""


# --- EPP (Equipo de Protección Personal) para obradores ---

EPP_CHECKS = [
    {"id": "EPP01", "nombre": "Casco de seguridad", "prioridad": "alta",
     "instruccion": "Detecta si la persona tiene casco de seguridad puesto correctamente. Una gorra, visera o capucha NO es casco."},
    {"id": "EPP02", "nombre": "Chaleco reflectante / alta visibilidad", "prioridad": "alta",
     "instruccion": "Detecta si la persona usa chaleco reflectante (naranja, amarillo o verde fluo con franjas reflectivas)."},
    {"id": "EPP03", "nombre": "Uniforme / ropa de trabajo", "prioridad": "media",
     "instruccion": "Detecta si la persona usa ropa de trabajo (no ropa civil). Típicamente pantalón de trabajo, camisa manga larga o mameluco."},
    {"id": "EPP04", "nombre": "Calzado de seguridad", "prioridad": "media",
     "instruccion": "Detecta si la persona usa calzado de seguridad (bota o zapato cerrado reforzado). Solo evaluar si los pies son visibles."},
    {"id": "EPP05", "nombre": "Guantes de seguridad", "prioridad": "media",
     "instruccion": "Detecta si la persona usa guantes. Solo evaluar si las manos son visibles y la persona está manipulando algo."},
    {"id": "EPP06", "nombre": "Protección ocular (gafas/careta)", "prioridad": "media",
     "instruccion": "Detecta si la persona usa gafas de seguridad o careta facial. Solo evaluar si el rostro es visible en plano cercano."},
    {"id": "EPP07", "nombre": "Arnés de seguridad", "prioridad": "alta",
     "instruccion": "Detecta si la persona usa arnés (correas sobre hombros y pecho). Solo aplica si hay trabajo en altura visible."},
    {"id": "EPP08", "nombre": "Protección auditiva", "prioridad": "baja",
     "instruccion": "Detecta orejeras o tapones visibles. Solo evaluar en plano cercano donde la zona auricular sea visible."},
]


def build_epp_prompt() -> str:
    """Construye el prompt de análisis de EPP para obradores/obras."""
    checks_text = ""
    for c in EPP_CHECKS:
        checks_text += f'\n- {c["id"]}: {c["nombre"]} [Prioridad: {c["prioridad"]}]\n  {c["instruccion"]}'

    return f"""Eres un auditor experto en seguridad industrial. Analiza las imágenes de una cámara CCTV en un obrador/obra en construcción.

Tu tarea: detectar las personas que son OPERARIOS DE LA OBRA y evaluar su Equipo de Protección Personal (EPP).

PASO 1 — IDENTIFICAR OPERARIOS (no transeúntes):
Solo evalúa personas que son claramente operarios o personal de obra. Indicadores:
- Están dentro o cerca de la zona de obra (delimitada por conos, malla, vallas)
- Usan ropa de trabajo, chaleco, casco u otro EPP
- Están realizando tareas o en posición de trabajo
NO evalúes: peatones en la calle, conductores pasando, personas claramente ajenas a la obra.

PASO 2 — EVALUAR EPP por operario:
{checks_text}

REGLAS DE CLASIFICACIÓN (seguir estrictamente):
- "si" = puedes VER CLARAMENTE el elemento. Debe ser inequívoco.
- "no" = puedes ver claramente que la persona NO tiene el elemento (ej: cabeza descubierta visible, torso sin chaleco visible).
- "no_visible" = NO puedes determinar con certeza. Usar en CUALQUIERA de estos casos:
  * La persona está a más de ~15 metros de la cámara
  * La parte del cuerpo relevante está oculta (detrás de vehículo, otra persona, contraluz)
  * Hay duda razonable (podría ser casco o pelo oscuro, podría ser chaleco o reflejo)
  * El ángulo no permite confirmar

REGLA CRÍTICA: Ante la duda, SIEMPRE marca "no_visible". Es preferible sub-reportar que reportar incorrectamente. Solo marca "si" o "no" cuando tengas certeza visual clara.
REGLA DE CERTEZA: Solo usa "no" si puedes describir exactamente QUÉ ves que demuestra la ausencia (ej: "cabeza descubierta con pelo visible", "torso con camiseta sin chaleco"). Si solo ves una silueta oscura donde no distingues detalles, eso es "no_visible", NO "no".
REGLA DE CONTRALUZ: Si una persona está a contraluz (silueta oscura contra fondo brillante) y no puedes distinguir colores ni formas de EPP, marca TODO como "no_visible". El contraluz impide la evaluación.

Responde SOLO con JSON válido con esta estructura exacta:
{{
  "total_personas": <int — solo operarios, no transeúntes>,
  "personas": [
    {{
      "id": <int empezando en 1>,
      "ubicacion": "<descripción breve de dónde está en la imagen>",
      "EPP01_casco": "si|no|no_visible",
      "EPP02_chaleco": "si|no|no_visible",
      "EPP03_uniforme": "si|no|no_visible",
      "EPP04_calzado": "si|no|no_visible",
      "EPP05_guantes": "si|no|no_visible",
      "EPP06_gafas": "si|no|no_visible",
      "EPP07_arnes": "si|no|no_aplica|no_visible",
      "EPP08_auditiva": "si|no|no_visible"
    }}
  ],
  "resumen": {{
    "con_epp_completo": <int personas con casco=si Y chaleco=si>,
    "sin_epp_o_incompleto": <int personas con casco=no O chaleco=no>,
    "no_evaluables": <int personas donde casco=no_visible Y chaleco=no_visible>,
    "score_casco": <float 0-100, calculado como: personas con casco=si / (personas con casco=si + personas con casco=no) * 100>,
    "score_chaleco": <float 0-100, mismo cálculo para chaleco>
  }},
  "alertas": ["<solo personas con casco=no o chaleco=no, con ubicación>"],
  "observaciones": "<resumen general>"
}}"""
