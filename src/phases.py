"""Phase detection and conditional compliance rules."""

PHASES = [
    {
        "id": "arrival",
        "nombre": "Llegada",
        "color": "#3b82f6",
        "trigger": lambda dets: any(d["name"] == "fuel tanker" for d in dets),
        "checks": ["DC01", "DC20", "DC07"],
    },
    {
        "id": "preparation",
        "nombre": "Preparacion Zona",
        "color": "#8b5cf6",
        "trigger": lambda dets: (
            any(d["name"] == "fuel tanker" for d in dets)
            and any(d["name"] == "traffic cone" for d in dets)
        ),
        "checks": ["DC11", "DC09", "DC10", "DC19"],
    },
    {
        "id": "connection",
        "nombre": "Conexion",
        "color": "#f59e0b",
        "trigger": lambda dets: (
            any(d["name"] == "fuel tanker" for d in dets)
            and any(d["name"] == "person" for d in dets)
            and any(d["name"] == "traffic cone" for d in dets)
        ),
        "checks": ["DC03", "DC05", "DC06", "DC08", "DC13", "DC14", "DC21"],
    },
    {
        "id": "unloading",
        "nombre": "Descarga Activa",
        "color": "#ef4444",
        "trigger": lambda dets: True,
        "checks": ["DC02", "DC04", "DC08", "DC12", "DC14", "DC15", "DC16", "DC17", "DC18"],
    },
]

ALL_PHASE_CHECKS = {cid for p in PHASES for cid in p["checks"]}


def detect_phase(dets: list[dict], current_phase_idx: int) -> int:
    """Determine current phase index. Phases only advance forward."""
    for i in range(len(PHASES) - 1, current_phase_idx, -1):
        if PHASES[i]["trigger"](dets):
            return i
    return current_phase_idx


def get_active_checks(phase_idx: int) -> set[str]:
    """Get all check IDs active up to and including current phase."""
    active = set()
    for i in range(phase_idx + 1):
        active.update(PHASES[i]["checks"])
    return active
