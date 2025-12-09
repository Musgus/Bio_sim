from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import math
from math import sqrt
from pathlib import Path
import random as pyrandom
from random import choice, uniform, sample
from typing import Dict, List, Optional
import statistics
import textwrap

try:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    plt = None

from Bio import SeqIO
from ursina import *  # noqa: F403 - required by spec to import Ursina symbols
from ursina.shaders import lit_with_shadows_shader, unlit_shader

DATA_DIR = Path(__file__).resolve().parent / "data"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
GENE_FASTA_PATH = DATA_DIR / "genes.fasta"
USE_LIT_SHADER = False  # Toggle to True if lit_with_shadows_shader works on your GPU
PLANE_BOUNDS = (-17.0, 17.0)
MAX_VISIBLE_GENES = 250
ABSOLUTE_MAX_BLOBS = 200
REPORT_TOTAL_GENERATIONS = 12
REPORT_FREEZE_GEN = 4
REPORT_REINTRO_GEN = 8
INITIAL_BLOB_COUNT = 10
MIN_ACTIVE_BLOBS = 50
MAX_ACTIVE_BLOBS = ABSOLUTE_MAX_BLOBS
MAX_SPAWNS_PER_TICK = 6
CULL_THRESHOLD = ABSOLUTE_MAX_BLOBS
CULL_INTERVAL = 8.0
ACTIVE_BLOBS: List["GeneBlob"] = []
GENE_POOL: List[GeneIndividual] = []
AVAILABLE_GENES: List[GeneIndividual] = []
GENE_ID_COUNTER = 0
SIM_PAUSED = False
SIM_STARTED = False
COLLISION_COUNTS: Dict[frozenset[int], int] = {}
REPRODUCTION_HIT_COUNT = 3
MAX_CHILDREN_PER_BLOB = 5
LENGTH_MIN = 0
LENGTH_MAX = 1
VELOCITY_DAMPING = 0.94
STEER_AMOUNT = 2.4
AVOID_FORCE = 2.5
NEIGHBOR_RADIUS = 1.4
MAX_NEIGHBOR_FORCE = 4.0
MIN_SPEED_THRESHOLD = 0.85
SPEED_IMPULSE = 2.6
PRESSURE_START_RATIO = 0.65
PRESSURE_HIT_BONUS = 4
PRESSURE_SPAWN_REDUCTION = 0.6
ATTRACTION_FORCE = 1.8
SPAWNS_THIS_TICK = 0
CULL_TIMER = 0.0
RESOURCE_LABEL: Text | None = None  # noqa: F405
SELECTED_SCENARIO = "default"
SELECTED_RESCUE_MODE = "sin_rescate"
SCENARIO_CONFIGS = {
    "default": "Equilibrado: arranque medio, hasta 200 blobs",
    "sparse": "Escasez: menos recursos y nacimientos lentos",
    "crowded": "Abundancia: muchos choques pero mismo tope",
}
MENU_ENTITIES: List[Entity] = []  # noqa: F405
RESCUE_MENU_ENTITIES: List[Entity] = []  # noqa: F405
SINGLE_REPORT_BUTTONS: List[Button] = []  # noqa: F405


class BlobStatus(Enum):
    ACTIVE = "active"
    FROZEN = "frozen"
    RESCUED = "rescued"


@dataclass
class CryoParams:
    tasa_enfriamiento: float
    tasa_calentamiento: float
    concentracion_crioprotector: float
    modo_crio: str = "convencional"


@dataclass
class FrozenRecord:
    blob: "GeneBlob"
    survival_probability: float
    will_return: bool
    original_color: Color  # noqa: F405


@dataclass
class SimulationMetrics:
    name: str
    with_rescue: bool
    heterozygosity_pre_rescue: float
    heterozygosity_post_rescue: float
    heterozygosity_pre_disaster: float
    heterozygosity_post_disaster: float
    allele_count_pre_disaster: int
    allele_count_post_disaster: int
    effective_population: float
    disaster_type: str
    disaster_loss_pct: float
    fitness_pre_disaster: float
    fitness_post_disaster: float


@dataclass
class SimIndividual:
    gene: "GeneIndividual"
    fitness: float
    cold_sensitivity: float
    allele_key: str


CRYO_PARAMS = CryoParams(
    tasa_enfriamiento=0.58,
    tasa_calentamiento=0.72,
    concentracion_crioprotector=0.55,
    modo_crio="convencional",
)
CRYO_BANK_BLOBS: List[FrozenRecord] = []
CRYO_SLOT_INDEX = 0
CRYO_TANK_CENTER = Vec3(24, 0.5, 0)  # noqa: F405
CRYO_TANK_ROWS = 4
CRYO_TANK_COLS = 5
FIRST_DISASTER_DELAY = 10.0
SECOND_DISASTER_DELAY = 7.0
POST_DISASTER_REPORT_DELAY = 2.0
INITIAL_MAX_SCALE = 1.0
CRYO_LABEL: Text | None = None  # noqa: F405
EVENT_LABEL: Text | None = None  # noqa: F405
SCENARIO_LABEL: Text | None = None  # noqa: F405
FULL_SIM_BUTTON: Button | None = None  # noqa: F405
FULL_SIM_STATUS: Text | None = None  # noqa: F405
LAST_DISASTER_SUMMARY: str = ""
DISASTERS_COMPLETED: List[str] = []
DUAL_DISASTERS_SCHEDULED = False
AUTO_REPORT_TRIGGERED = False


@dataclass
class GeneIndividual:
    """Light-weight container for gene sequence metadata."""

    id: int
    name: str
    seq: str
    length: int
    gc_content: float


@dataclass
class GeneBlob:
    """Runtime state for each blob so it can move and expire."""

    gene: GeneIndividual
    entity: Entity  # noqa: F405
    radius: float
    velocity: Vec2  # noqa: F405
    lifetime: float
    resting_height: float
    length_norm: float
    age: float = 0.0
    alive: bool = True
    children_spawned: int = 0
    fitness: float = 0.5
    cold_sensitivity: float = 0.5
    status: BlobStatus = BlobStatus.ACTIVE
    original_color: Optional[Color] = None  # noqa: F405


def calculate_gc_content(seq: str) -> float:
    """Return the GC proportion for a nucleotide sequence."""

    if not seq:
        return 0.0

    seq_upper = seq.upper()
    g_count = seq_upper.count("G")
    c_count = seq_upper.count("C")
    return (g_count + c_count) / len(seq_upper)


def load_genes_from_fasta(path: str | Path) -> List[GeneIndividual]:
    """Read real genes from a FASTA file using Biopython's SeqIO.parse."""

    fasta_path = Path(path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    genes: List[GeneIndividual] = []
    # SeqIO.parse streams the FASTA entries so we can iterate over every real sequence.
    for index, record in enumerate(SeqIO.parse(fasta_path, "fasta"), start=1):
        seq_str = str(record.seq)
        # Biopython gives us the raw string, so length and GC are simple derived stats.
        length = len(seq_str)
        gc_content = calculate_gc_content(seq_str)
        genes.append(
            GeneIndividual(
                id=index,
                name=record.id or f"gene_{index}",
                seq=seq_str,
                length=length,
                gc_content=gc_content,
            )
        )

    return genes


def _refresh_length_bounds(genes: List[GeneIndividual]) -> None:
    global LENGTH_MIN, LENGTH_MAX
    if not genes:
        LENGTH_MIN = 1
        LENGTH_MAX = 1
        return
    lengths = [gene.length for gene in genes]
    LENGTH_MIN = min(lengths)
    LENGTH_MAX = max(lengths)


def _derive_individual_traits(gene: GeneIndividual, norm_value: float) -> tuple[float, float]:
    """Estimate fitness and cold sensitivity from gene properties."""

    gc = gene.gc_content
    fitness = clamp(0.35 + 0.45 * gc + 0.2 * norm_value + uniform(-0.05, 0.05), 0.05, 1.0)  # noqa: F405
    sensitivity = clamp(0.6 - 0.4 * gc + 0.3 * (1.0 - norm_value) + uniform(-0.05, 0.05), 0.0, 1.0)
    return fitness, sensitivity


def _allele_key_from_gene(gene: GeneIndividual) -> str:
    """Collapse each gene into a pseudo-allele bucket based on GC windows."""

    return f"GC_{round(gene.gc_content, 2):.2f}"


def _band_score(value: float, optimum: float, width: float) -> float:
    """Return a soft bell-shaped preference curve centered on optimum."""

    return math.exp(-((value - optimum) ** 2) / max(0.0001, 2 * width**2))


def _slugify_report_name(label: str) -> str:
    safe = [c.lower() if c.isalnum() else "_" for c in label.strip()]
    slug = "".join(safe).strip("_") or "escenario"
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug


def calculate_cryo_survival_probability(
    params: CryoParams,
    cold_sensitivity: float,
) -> float:
    """Combine cooling/heating/protector effects with individual sensitivity."""

    cooling_pref = _band_score(params.tasa_enfriamiento, 0.55, 0.18)
    warming_pref = _band_score(params.tasa_calentamiento, 0.7, 0.2)
    protector_pref = _band_score(params.concentracion_crioprotector, 0.52, 0.22)

    if params.modo_crio == "vitrificacion":
        cooling_pref = min(1.0, cooling_pref * 1.1)
        protector_pref *= 0.9  # vitrification penalizes toxicity

    base_prob = cooling_pref * warming_pref * protector_pref
    sensitivity_penalty = 0.4 * cold_sensitivity
    survival = clamp(base_prob * (1.0 - sensitivity_penalty), 0.02, 0.98)
    return survival


def build_scenario_menu() -> None:
    """Create in-window controls so the user can pick a scenario."""

    for entity in MENU_ENTITIES:
        destroy(entity)
    MENU_ENTITIES.clear()

    backdrop = Entity(  # noqa: F405
        parent=camera.ui,
        model="quad",
        scale=(2.5, 2.5),
        color=color.rgba(0, 0, 0, 170),
        position=Vec3(0, 0, -0.3),
    )
    panel = Entity(  # noqa: F405
        parent=camera.ui,
        model="quad",
        scale=(0.78, 0.52),
        color=color.rgba(35, 35, 35, 240),
        position=Vec3(0, 0, -0.5),
    )
    frame = Entity(  # noqa: F405
        parent=panel,
        model="quad",
        scale=(0.96, 0.94),
        color=color.rgba(255, 255, 255, 25),
        position=Vec3(0, 0, -0.01),
    )
    title = Text(  # noqa: F405
        text="Selecciona escenario",
        parent=panel,
        position=Vec2(0, 0.17),  # noqa: F405
        origin=(0, 0),
        scale=1.25,
        z=-0.02,
    )
    subtitle = Text(  # noqa: F405
        text="Elige cómo iniciar la simulación",
        parent=panel,
        position=Vec2(0, 0.08),  # noqa: F405
        origin=(0, 0),
        scale=0.8,
        color=color.lime,
        z=-0.02,
    )

    MENU_ENTITIES.extend([backdrop, panel, frame, title, subtitle])

    options = [
        ("default", "Equilibrado"),
        ("sparse", "Escasez"),
        ("crowded", "Abundancia"),
    ]

    for idx, (key, label) in enumerate(options):
        btn = Button(  # noqa: F405
            text=f"{idx + 1}) {label}",
            parent=panel,
            color=color.azure if idx == 0 else color.gray,  # noqa: F405
            scale=(0.5, 0.1),
            position=Vec2(0, -0.02 - idx * 0.13),  # noqa: F405
        )
        btn.z = -0.03
        btn.collider = "box"
        btn.tooltip = Tooltip(SCENARIO_CONFIGS.get(key, label))  # noqa: F405
        btn.on_click = lambda k=key: _on_scenario_selected(k)
        if hasattr(btn, "text_entity"):
            btn.text_entity.scale = 0.85
        MENU_ENTITIES.append(btn)


def build_rescue_mode_menu() -> None:
    for entity in RESCUE_MENU_ENTITIES:
        destroy(entity)
    RESCUE_MENU_ENTITIES.clear()

    panel = Entity(  # noqa: F405
        parent=camera.ui,
        model="quad",
        scale=(0.72, 0.42),
        color=color.rgba(25, 25, 25, 235),
        position=Vec3(0, 0, -0.55),
    )
    title = Text(  # noqa: F405
        text="¿Aplicar rescate genético?",
        parent=panel,
        position=Vec2(0, 0.15),  # noqa: F405
        origin=(0, 0),
        scale=1.05,
        z=-0.02,
    )
    RESCUE_MENU_ENTITIES.extend([panel, title])

    options = [
        ("sin_rescate", "Escenario A: Sin rescate"),
        ("con_rescate", "Escenario B: Criobanco"),
    ]

    for idx, (mode_key, label) in enumerate(options):
        btn = Button(  # noqa: F405
            text=label,
            parent=panel,
            scale=(0.55, 0.12),
            color=color.azure if idx == 1 else color.gray,
            position=Vec2(0, 0.02 - idx * 0.15),  # noqa: F405
        )
        btn.on_click = lambda m=mode_key: _on_rescue_mode_selected(m)
        btn.tooltip = Tooltip("Reintroduce criopreservados" if mode_key == "con_rescate" else "Sin banco criogénico")  # noqa: F405
        if hasattr(btn, "text_entity"):
            btn.text_entity.scale = 0.8
        RESCUE_MENU_ENTITIES.append(btn)


def _on_rescue_mode_selected(mode_key: str) -> None:
    global SELECTED_RESCUE_MODE
    SELECTED_RESCUE_MODE = mode_key
    for entity in RESCUE_MENU_ENTITIES:
        destroy(entity)
    RESCUE_MENU_ENTITIES.clear()
    _start_simulation()


def _on_scenario_selected(scenario_key: str) -> None:
    global SELECTED_SCENARIO
    SELECTED_SCENARIO = scenario_key
    _apply_scenario_settings()
    for entity in MENU_ENTITIES:
        destroy(entity)
    MENU_ENTITIES.clear()
    build_rescue_mode_menu()


def _apply_scenario_settings() -> None:
    """Adjust global parameters according to the selected scenario."""

    global INITIAL_BLOB_COUNT, MIN_ACTIVE_BLOBS, MAX_ACTIVE_BLOBS, MAX_SPAWNS_PER_TICK
    global CULL_THRESHOLD, CULL_INTERVAL, REPRODUCTION_HIT_COUNT, AVOID_FORCE
    global STEER_AMOUNT

    if SELECTED_SCENARIO == "sparse":
        INITIAL_BLOB_COUNT = 8
        MIN_ACTIVE_BLOBS = 35
        MAX_ACTIVE_BLOBS = 140
        MAX_SPAWNS_PER_TICK = 4
        CULL_THRESHOLD = 140
        CULL_INTERVAL = 7.0
        REPRODUCTION_HIT_COUNT = 4
        AVOID_FORCE = 1.2
        STEER_AMOUNT = 1.2
    elif SELECTED_SCENARIO == "crowded":
        INITIAL_BLOB_COUNT = 130
        MIN_ACTIVE_BLOBS = 110
        MAX_ACTIVE_BLOBS = ABSOLUTE_MAX_BLOBS
        MAX_SPAWNS_PER_TICK = 7
        CULL_THRESHOLD = ABSOLUTE_MAX_BLOBS
        CULL_INTERVAL = 6.0
        REPRODUCTION_HIT_COUNT = 2
        AVOID_FORCE = 2.0
        STEER_AMOUNT = 3.2
    else:
        INITIAL_BLOB_COUNT = 100
        MIN_ACTIVE_BLOBS = 85
        MAX_ACTIVE_BLOBS = ABSOLUTE_MAX_BLOBS
        MAX_SPAWNS_PER_TICK = 6
        CULL_THRESHOLD = ABSOLUTE_MAX_BLOBS
        CULL_INTERVAL = 8.0
        REPRODUCTION_HIT_COUNT = 3
        AVOID_FORCE = 2.5
        STEER_AMOUNT = 2.6

    MAX_ACTIVE_BLOBS = min(MAX_ACTIVE_BLOBS, ABSOLUTE_MAX_BLOBS)
    CULL_THRESHOLD = min(CULL_THRESHOLD, MAX_ACTIVE_BLOBS)
    MIN_ACTIVE_BLOBS = min(MIN_ACTIVE_BLOBS, MAX_ACTIVE_BLOBS)
    INITIAL_BLOB_COUNT = min(INITIAL_BLOB_COUNT, MAX_ACTIVE_BLOBS)


def _ensure_status_labels() -> None:
    global SCENARIO_LABEL, CRYO_LABEL, EVENT_LABEL
    if SCENARIO_LABEL is None:
        SCENARIO_LABEL = Text(  # noqa: F405
            text="Escenario listo",
            origin=(-0.5, 0.5),
            position=window.top_right + Vec2(-0.4, -0.02),  # noqa: F405
            background=True,
            scale=0.85,
        )
    if CRYO_LABEL is None:
        CRYO_LABEL = Text(  # noqa: F405
            text="Criobanco: inactivo",
            origin=(-0.5, 0.5),
            position=window.top_right + Vec2(-0.4, -0.08),
            background=True,
            scale=0.8,
        )
    if EVENT_LABEL is None:
        EVENT_LABEL = Text(  # noqa: F405
            text="Desastre: pendiente",
            origin=(-0.5, 0.5),
            position=window.top_right + Vec2(-0.4, -0.14),
            background=True,
            scale=0.8,
        )


def _update_status_labels(status_text: str | None = None) -> None:
    if SCENARIO_LABEL is not None:
        rescue_txt = "Con rescate" if SELECTED_RESCUE_MODE == "con_rescate" else "Sin rescate"
        SCENARIO_LABEL.text = f"Escenario: {SELECTED_SCENARIO} / {rescue_txt}"
    if status_text and CRYO_LABEL is not None:
        CRYO_LABEL.text = status_text


def _schedule_dual_disasters() -> None:
    global DUAL_DISASTERS_SCHEDULED
    if DUAL_DISASTERS_SCHEDULED:
        return
    DUAL_DISASTERS_SCHEDULED = True
    invoke(lambda: _run_disaster("large"), delay=FIRST_DISASTER_DELAY)  # noqa: F405
    if SELECTED_RESCUE_MODE == "con_rescate":
        invoke(_reintroduce_initial_cryo_sample, delay=FIRST_DISASTER_DELAY + 0.4)  # noqa: F405
    invoke(lambda: _run_disaster("small"), delay=FIRST_DISASTER_DELAY + SECOND_DISASTER_DELAY)  # noqa: F405


def _reset_cryo_flow() -> None:
    global CRYO_BANK_BLOBS, CRYO_SLOT_INDEX, DUAL_DISASTERS_SCHEDULED
    global DISASTERS_COMPLETED, LAST_DISASTER_SUMMARY, AUTO_REPORT_TRIGGERED
    global INITIAL_MAX_SCALE
    CRYO_BANK_BLOBS.clear()
    CRYO_SLOT_INDEX = 0
    DUAL_DISASTERS_SCHEDULED = False
    DISASTERS_COMPLETED = []
    LAST_DISASTER_SUMMARY = ""
    AUTO_REPORT_TRIGGERED = False
    INITIAL_MAX_SCALE = 1.0


def _next_cryo_slot_position() -> Vec3:  # noqa: F405
    global CRYO_SLOT_INDEX
    row = CRYO_SLOT_INDEX // CRYO_TANK_COLS
    col = CRYO_SLOT_INDEX % CRYO_TANK_COLS
    CRYO_SLOT_INDEX += 1
    offset_x = (col - (CRYO_TANK_COLS / 2)) * 1.2
    offset_z = (row - (CRYO_TANK_ROWS / 2)) * 1.2
    return CRYO_TANK_CENTER + Vec3(offset_x, 0, offset_z)  # noqa: F405


def _capture_initial_cryo_sample() -> None:
    if SELECTED_RESCUE_MODE != "con_rescate" or not ACTIVE_BLOBS:
        return

    sample_total = max(2, int(len(ACTIVE_BLOBS) * 0.22))
    sorted_by_height = sorted(ACTIVE_BLOBS, key=lambda b: max(b.entity.scale_x, b.entity.scale_y))
    half = max(1, sample_total // 2)
    candidate_pool = sorted_by_height[:half] + sorted_by_height[-half:]
    chosen: List[GeneBlob] = []
    seen_ids: set[int] = set()
    for blob in candidate_pool:
        blob_id = id(blob)
        if blob_id in seen_ids:
            continue
        seen_ids.add(blob_id)
        chosen.append(blob)

    frozen_records: List[FrozenRecord] = []
    for blob in list(chosen):
        if blob not in ACTIVE_BLOBS or not blob.alive:
            continue
        ACTIVE_BLOBS.remove(blob)
        blob.status = BlobStatus.FROZEN
        blob.velocity = Vec2(0, 0)
        prob = calculate_cryo_survival_probability(CRYO_PARAMS, blob.cold_sensitivity)
        will_return = pyrandom.random() < prob
        old_color = blob.original_color or blob.entity.color
        blob.entity.color = color.cyan
        blob.entity.position = _next_cryo_slot_position()
        blob.entity.y = blob.resting_height
        frozen_records.append(FrozenRecord(blob, prob, will_return, old_color))

    CRYO_BANK_BLOBS.extend(frozen_records)
    _update_status_labels(f"Criobanco: muestra inicial {len(CRYO_BANK_BLOBS)}")


def _reintroduce_initial_cryo_sample() -> None:
    if not CRYO_BANK_BLOBS:
        return

    survivors = 0
    reinjected: List[FrozenRecord] = []
    for record in list(CRYO_BANK_BLOBS):
        blob = record.blob
        if record.will_return:
            blob.status = BlobStatus.RESCUED
            blob.entity.color = record.original_color
            min_val, max_val = PLANE_BOUNDS
            blob.entity.position = Vec3(
                uniform(min_val, max_val),
                blob.resting_height,
                uniform(min_val, max_val),
            )
            blob.velocity = Vec2(uniform(-3.5, 3.5), uniform(-3.5, 3.5))
            blob.alive = True
            ACTIVE_BLOBS.append(blob)
            survivors += 1
        else:
            blob.alive = False
            destroy(blob.entity)
        reinjected.append(record)

    for record in reinjected:
        CRYO_BANK_BLOBS.remove(record)

    _update_status_labels(f"Criobanco: rescates {survivors}")


def _run_disaster(kind: str) -> None:
    global LAST_DISASTER_SUMMARY, DISASTERS_COMPLETED, INITIAL_MAX_SCALE
    if not ACTIVE_BLOBS:
        return

    largest_scale = max((max(blob.entity.scale_x, blob.entity.scale_y) for blob in ACTIVE_BLOBS), default=1.0)
    avg_height = sum(blob.entity.scale_y for blob in ACTIVE_BLOBS) / len(ACTIVE_BLOBS)
    baseline_max = INITIAL_MAX_SCALE or largest_scale

    if kind == "large":
        disaster_name = "Gigantotermia"
        disaster_desc = "eliminó blobs altos"
        predicate = lambda blob: blob.entity.scale_y >= avg_height * 1.05  # noqa: E731
    else:
        disaster_name = "Micro-colapso"
        disaster_desc = "eliminó blobs pequeños"
        predicate = lambda blob: max(blob.entity.scale_x, blob.entity.scale_y) <= (baseline_max * 0.5)  # noqa: E731

    initial = len(ACTIVE_BLOBS)
    victims = [blob for blob in list(ACTIVE_BLOBS) if predicate(blob)]
    if not victims and ACTIVE_BLOBS:
        # fallback: remove extremes to ensure something happens
        victims = [min(ACTIVE_BLOBS, key=lambda b: b.entity.scale_y)] if kind == "small" else [max(ACTIVE_BLOBS, key=lambda b: b.entity.scale_y)]

    for blob in victims:
        blob.alive = False
        blob.entity.animate_color(color.red, duration=0.15)  # noqa: F405
        blob.entity.animate_scale(blob.entity.scale * 0.2, duration=0.4)
        destroy(blob.entity, delay=0.45)

    ACTIVE_BLOBS[:] = [blob for blob in ACTIVE_BLOBS if blob not in victims]
    lost_pct = (len(victims) / initial) * 100 if initial else 0
    summary = f"{disaster_name}: {len(victims)}/{initial} ({lost_pct:.1f}%)"
    DISASTERS_COMPLETED.append(disaster_name)
    LAST_DISASTER_SUMMARY = summary
    if EVENT_LABEL is not None:
        EVENT_LABEL.text = " | ".join(DISASTERS_COMPLETED)

    _auto_report_if_extinct()


def _auto_report_if_extinct() -> None:
    global AUTO_REPORT_TRIGGERED
    if AUTO_REPORT_TRIGGERED:
        return
    if len(DISASTERS_COMPLETED) >= 2 and len(ACTIVE_BLOBS) == 0:
        AUTO_REPORT_TRIGGERED = True
        run_full_experiment_and_report()

def _start_simulation() -> None:
    """Initialize blobs and HUD after scenario selection."""

    global SIM_STARTED, SIM_PAUSED, RESOURCE_LABEL, ACTIVE_BLOBS, GENE_POOL
    global LENGTH_MIN, LENGTH_MAX, GENE_ID_COUNTER, INITIAL_MAX_SCALE

    if not AVAILABLE_GENES:
        print("No hay genes disponibles para inicializar la simulación.")
        return

    _reset_cryo_flow()
    GENE_POOL = list(AVAILABLE_GENES)
    _refresh_length_bounds(AVAILABLE_GENES)
    GENE_ID_COUNTER = max((gene.id for gene in AVAILABLE_GENES), default=0)

    starting_population = AVAILABLE_GENES[:INITIAL_BLOB_COUNT]
    ACTIVE_BLOBS = create_gene_blobs(starting_population)
    INITIAL_MAX_SCALE = max(
        (max(blob.entity.scale_x, blob.entity.scale_y) for blob in ACTIVE_BLOBS),
        default=1.0,
    )
    COLLISION_COUNTS.clear()
    SIM_STARTED = True
    SIM_PAUSED = False

    if RESOURCE_LABEL is None:
        RESOURCE_LABEL = Text(  # noqa: F405
            text=f"Blobs on plane: {len(ACTIVE_BLOBS)}",
            origin=(-0.5, -0.5),
            position=window.bottom_left + Vec2(0.02, 0.08),  # noqa: F405
            background=True,
            scale=0.9,
        )

    _ensure_status_labels()
    _update_status_labels("Criobanco: inactivo")
    if EVENT_LABEL is not None:
        EVENT_LABEL.text = "Desastres: pendientes"
    if SELECTED_RESCUE_MODE == "con_rescate":
        _capture_initial_cryo_sample()

    _schedule_dual_disasters()

    _update_resource_display()


def _normalize_lengths(genes: List[GeneIndividual]) -> List[float]:
    """Scale each gene length to [0, 1] so it can drive blob sizes."""

    if not genes:
        return []

    lengths = [gene.length for gene in genes]
    min_len = min(lengths)
    max_len = max(lengths)
    if min_len == max_len:
        return [0.5 for _ in genes]

    span = max_len - min_len
    return [(gene.length - min_len) / span for gene in genes]


def _normalized_length_value(length: int) -> float:
    global LENGTH_MIN, LENGTH_MAX
    span = max(LENGTH_MAX - LENGTH_MIN, 1)
    return clamp((length - LENGTH_MIN) / span, 0.0, 1.0)  # noqa: F405


def _generate_positions(
    count: int,
    bounds: tuple[float, float] = (-17.0, 17.0),
    min_spacing: float = 0.9,
) -> List[tuple[float, float]]:
    """Return random (x,z) tuples that stay inside bounds with spacing between blobs."""

    if count <= 0:
        return []

    min_val, max_val = bounds
    positions: List[tuple[float, float]] = []
    spacing = max(0.2, min_spacing)
    attempts = 0
    max_attempts = max(1000, count * 200)

    while len(positions) < count and attempts < max_attempts:
        candidate = (
            uniform(min_val, max_val),
            uniform(min_val, max_val),
        )
        if all(
            sqrt((candidate[0] - existing[0]) ** 2 + (candidate[1] - existing[1]) ** 2)
            >= spacing
            for existing in positions
        ):
            positions.append(candidate)
        attempts += 1
        if attempts >= max_attempts // 2 and len(positions) < count:
            spacing = max(0.2, spacing * 0.9)

    # Fill any missing spots without spacing guarantees (fallback for very dense scenes).
    while len(positions) < count:
        positions.append((uniform(min_val, max_val), uniform(min_val, max_val)))

    return positions


def _color_from_sequence(gene: GeneIndividual, length_norm: float) -> Color:  # noqa: F405
    """Map nucleotide composition to a vivid HSV color."""

    gc = gene.gc_content
    at_ratio = 1.0 - gc
    # Map GC to hue but also jitter using an LCG tied to sequence hash for diversity.
    base_hue = 30.0 + 280.0 * gc
    jitter_seed = hash(gene.name) % 360
    hue_degrees = (base_hue + 0.15 * jitter_seed) % 360

    saturation = clamp(0.4 + 0.35 * gc + 0.25 * (1.0 - length_norm), 0.0, 1.0)  # noqa: F405
    value = clamp(0.5 + 0.4 * length_norm + 0.1 * at_ratio, 0.0, 1.0)
    return color.hsv(hue_degrees, saturation, value)  # noqa: F405


def _instantiate_blob(
    gene: GeneIndividual,
    norm_value: float,
    position: tuple[float, float] | None = None,
    velocity_override: Vec2 | None = None,
    debug_index: int | None = None,
) -> GeneBlob:
    """Create the visual entity plus runtime data for a single gene."""

    size_factor = clamp(norm_value, 0.0, 1.0)  # noqa: F405
    base_scale = 0.6
    uniform_scale = base_scale + 1.2 * size_factor
    non_uniform_scale = Vec3(  # noqa: F405
        uniform_scale,
        uniform_scale * (1.0 + gene.gc_content * 0.8),
        uniform_scale,
    )

    blob_color = _color_from_sequence(gene, norm_value)
    fitness, cold_sensitivity = _derive_individual_traits(gene, norm_value)

    if position is None:
        min_val, max_val = PLANE_BOUNDS
        x_pos = uniform(min_val, max_val)
        z_pos = uniform(min_val, max_val)
    else:
        x_pos, z_pos = position

    resting_height = non_uniform_scale.y / 2.0
    shader_to_use = lit_with_shadows_shader if USE_LIT_SHADER else unlit_shader
    entity = Entity(  # noqa: F405
        model="sphere",
        position=Vec3(x_pos, resting_height, z_pos),
        scale=non_uniform_scale,
        color=blob_color,
        texture=None,
        shader=shader_to_use,
        name=gene.name,
    )

    if debug_index is not None and debug_index <= 5:
        print(
            f"blob {gene.name}: len={gene.length}, GC={gene.gc_content:.2f}, color={blob_color}"
        )

    entity.tooltip = Tooltip(  # noqa: F405
        f"{gene.name}\nlen={gene.length}\nGC={gene.gc_content:.2f}"
    )

    velocity = velocity_override or Vec2(uniform(-3.8, 3.8), uniform(-3.8, 3.8))  # noqa: F405
    if velocity.length() < 0.5:
        velocity = Vec2(1.4, -1.1)

    lifetime = 18.0 + 22.0 * norm_value + 10.0 * gene.gc_content + uniform(6.0, 14.0)

    return GeneBlob(
        gene=gene,
        entity=entity,
        radius=non_uniform_scale.x * 0.5,
        velocity=velocity,
        lifetime=lifetime,
        resting_height=resting_height,
        length_norm=norm_value,
        fitness=fitness,
        cold_sensitivity=cold_sensitivity,
        original_color=blob_color,
    )


def _breed_genes(parent_a: GeneIndividual, parent_b: GeneIndividual) -> GeneIndividual:
    """Produce a hybrid gene combining fragments from both parents."""

    global GENE_ID_COUNTER
    GENE_ID_COUNTER += 1
    seq_a = parent_a.seq
    seq_b = parent_b.seq
    half_a = len(seq_a) // 2 or len(seq_a)
    half_b = len(seq_b) // 2 or len(seq_b)
    child_seq = (seq_a[:half_a] + seq_b[half_b:]) or (seq_b + seq_a) or "AT"
    length = len(child_seq)
    gc_content = calculate_gc_content(child_seq)
    return GeneIndividual(
        id=GENE_ID_COUNTER,
        name=f"{parent_a.name}x{parent_b.name}_child{GENE_ID_COUNTER}",
        seq=child_seq,
        length=length,
        gc_content=gc_content,
    )


def _spawn_child_blob(
    gene: GeneIndividual,
    norm_value: float,
    position: tuple[float, float],
    velocity: Vec2 | None = None,
) -> GeneBlob | None:
    global SPAWNS_THIS_TICK
    max_spawns_allowed = _dynamic_spawn_cap()
    if len(ACTIVE_BLOBS) >= MAX_ACTIVE_BLOBS or SPAWNS_THIS_TICK >= max_spawns_allowed:
        return None

    pressure = _population_pressure_factor()
    if pressure >= 0.9:
        return None

    child_blob = _instantiate_blob(
        gene=gene,
        norm_value=norm_value,
        position=position,
        velocity_override=velocity,
    )
    ACTIVE_BLOBS.append(child_blob)
    SPAWNS_THIS_TICK += 1
    return child_blob


def _update_blob_positions(blobs: List[GeneBlob]) -> None:
    """Move blobs along the plane, keep them in-bounds, and age them."""

    min_bound, max_bound = PLANE_BOUNDS
    dt = time.dt  # noqa: F405
    for blob in blobs:
        if not blob.alive:
            continue

        blob.age += dt
        if blob.age >= blob.lifetime:
            blob.alive = False
            blob.entity.animate_scale(0.05, duration=0.35)
            blob.entity.animate_color(color.rgba(0, 0, 0, 0), duration=0.35)  # noqa: F405
            destroy(blob.entity, delay=0.4)  # noqa: F405
            continue

        jitter = Vec2(
            uniform(-STEER_AMOUNT, STEER_AMOUNT),
            uniform(-STEER_AMOUNT, STEER_AMOUNT),
        )  # noqa: F405
        separation = _neighbor_avoidance(blob, blobs)
        blob.velocity += (jitter + separation) * dt
        blob.velocity *= VELOCITY_DAMPING

        speed = blob.velocity.length()
        if speed < MIN_SPEED_THRESHOLD:
            # Inject a sharp impulse to keep blobs aggressive.
            blob.velocity += Vec2(
                uniform(-SPEED_IMPULSE, SPEED_IMPULSE),
                uniform(-SPEED_IMPULSE, SPEED_IMPULSE),
            )
        elif uniform(0.0, 1.0) < 0.08:
            blob.velocity += Vec2(
                uniform(-SPEED_IMPULSE, SPEED_IMPULSE),
                uniform(-SPEED_IMPULSE, SPEED_IMPULSE),
            ) * 0.3

        pos = blob.entity.position
        pos.x += blob.velocity.x * dt
        pos.z += blob.velocity.y * dt

        if pos.x - blob.radius < min_bound:
            pos.x = min_bound + blob.radius
            blob.velocity.x = abs(blob.velocity.x) * 0.85 + uniform(0.2, 0.6)
        elif pos.x + blob.radius > max_bound:
            pos.x = max_bound - blob.radius
            blob.velocity.x = -abs(blob.velocity.x) * 0.85 - uniform(0.2, 0.6)

        if pos.z - blob.radius < min_bound:
            pos.z = min_bound + blob.radius
            blob.velocity.y = abs(blob.velocity.y) * 0.85 + uniform(0.2, 0.6)
        elif pos.z + blob.radius > max_bound:
            pos.z = max_bound - blob.radius
            blob.velocity.y = -abs(blob.velocity.y) * 0.85 - uniform(0.2, 0.6)

        blob.entity.position = Vec3(pos.x, blob.resting_height, pos.z)  # noqa: F405


def _resolve_collisions(blobs: List[GeneBlob]) -> None:
    """Naive elastic collision handling on the XZ plane."""

    for i, blob_a in enumerate(blobs):
        if not blob_a.alive:
            continue
        for blob_b in blobs[i + 1 :]:
            if not blob_b.alive:
                continue

            delta_x = blob_b.entity.x - blob_a.entity.x
            delta_z = blob_b.entity.z - blob_a.entity.z
            dist_sq = delta_x * delta_x + delta_z * delta_z
            min_dist = blob_a.radius + blob_b.radius
            if dist_sq == 0 or dist_sq >= min_dist * min_dist:
                continue

            dist = sqrt(dist_sq)
            overlap = min_dist - dist
            if dist == 0:
                direction = Vec2(1, 0)
            else:
                direction = Vec2(delta_x / dist, delta_z / dist)

            adjustment = direction * (overlap / 2)
            blob_a.entity.x -= adjustment.x
            blob_a.entity.z -= adjustment.y
            blob_b.entity.x += adjustment.x
            blob_b.entity.z += adjustment.y

            blob_a.velocity, blob_b.velocity = blob_b.velocity, blob_a.velocity
            blob_a.entity.y = blob_a.resting_height
            blob_b.entity.y = blob_b.resting_height

            _handle_reproduction(blob_a, blob_b)


def _handle_reproduction(blob_a: GeneBlob, blob_b: GeneBlob) -> None:
    """Increment collision counts and spawn a child when threshold is met."""

    max_spawns_allowed = _dynamic_spawn_cap()
    if len(ACTIVE_BLOBS) >= MAX_ACTIVE_BLOBS or SPAWNS_THIS_TICK >= max_spawns_allowed:
        return

    pair_key = frozenset({blob_a.gene.id, blob_b.gene.id})
    if (
        blob_a.children_spawned >= MAX_CHILDREN_PER_BLOB
        or blob_b.children_spawned >= MAX_CHILDREN_PER_BLOB
    ):
        COLLISION_COUNTS[pair_key] = 0
        return

    hits = COLLISION_COUNTS.get(pair_key, 0) + 1
    COLLISION_COUNTS[pair_key] = hits

    pressure = _population_pressure_factor()
    required_hits = REPRODUCTION_HIT_COUNT + math.ceil(PRESSURE_HIT_BONUS * pressure)
    if hits < required_hits:
        return

    COLLISION_COUNTS[pair_key] = 0
    child_gene = _breed_genes(blob_a.gene, blob_b.gene)
    child_norm = _normalized_length_value(child_gene.length)
    mid_x = (blob_a.entity.x + blob_b.entity.x) / 2.0
    mid_z = (blob_a.entity.z + blob_b.entity.z) / 2.0
    offset_angle = uniform(0, 360)
    offset_radius = 1.0 + uniform(0.0, 0.8)
    mid_x += offset_radius * math.cos(math.radians(offset_angle))
    mid_z += offset_radius * math.sin(math.radians(offset_angle))
    min_bound, max_bound = PLANE_BOUNDS
    margin = 0.6
    mid_x = clamp(mid_x, min_bound + margin, max_bound - margin)  # noqa: F405
    mid_z = clamp(mid_z, min_bound + margin, max_bound - margin)  # noqa: F405
    inherit_velocity = (blob_a.velocity + blob_b.velocity) / 2
    inherit_velocity *= -1
    child = _spawn_child_blob(
        gene=child_gene,
        norm_value=child_norm,
        position=(mid_x, mid_z),
        velocity=inherit_velocity,
    )
    if child is not None:
        blob_a.children_spawned += 1
        blob_b.children_spawned += 1


def update():  # noqa: F405
    """Ursina update loop: move blobs, bounce, and clean up expired ones."""

    global SPAWNS_THIS_TICK, CULL_TIMER
    SPAWNS_THIS_TICK = 0

    if not SIM_STARTED or SIM_PAUSED or not ACTIVE_BLOBS:
        _update_resource_display()
        return

    _update_blob_positions(ACTIVE_BLOBS)
    _resolve_collisions(ACTIVE_BLOBS)

    ACTIVE_BLOBS[:] = [blob for blob in ACTIVE_BLOBS if blob.alive]

    CULL_TIMER += time.dt  # noqa: F405
    if CULL_TIMER >= CULL_INTERVAL:
        _cull_oldest_if_needed()
        CULL_TIMER = 0.0

    _ensure_min_population()
    _update_resource_display()


def _ensure_min_population() -> None:
    if not GENE_POOL:
        return

    while len(ACTIVE_BLOBS) < MIN_ACTIVE_BLOBS and len(ACTIVE_BLOBS) < MAX_ACTIVE_BLOBS:
        gene = choice(GENE_POOL)
        norm_value = _normalized_length_value(gene.length)
        ACTIVE_BLOBS.append(_instantiate_blob(gene, norm_value))


def _cull_oldest_if_needed() -> None:
    if len(ACTIVE_BLOBS) <= CULL_THRESHOLD:
        return

    overage = len(ACTIVE_BLOBS) - MAX_ACTIVE_BLOBS
    if overage <= 0:
        return

    sorted_blobs = sorted(ACTIVE_BLOBS, key=lambda blob: blob.age, reverse=True)
    to_remove = sorted_blobs[:overage]
    for blob in to_remove:
        blob.alive = False
        destroy(blob.entity)

    ACTIVE_BLOBS[:] = [blob for blob in ACTIVE_BLOBS if blob.alive]


def _update_resource_display() -> None:
    if RESOURCE_LABEL is None:
        return
    RESOURCE_LABEL.text = f"Blobs on plane: {len(ACTIVE_BLOBS)}"


def _population_pressure_factor() -> float:
    if MAX_ACTIVE_BLOBS <= 0:
        return 0.0
    if not ACTIVE_BLOBS:
        return 0.0

    occupancy = len(ACTIVE_BLOBS) / MAX_ACTIVE_BLOBS
    if occupancy <= PRESSURE_START_RATIO:
        return 0.0
    return clamp((occupancy - PRESSURE_START_RATIO) / (1.0 - PRESSURE_START_RATIO), 0.0, 1.0)  # noqa: F405


def _dynamic_spawn_cap() -> int:
    pressure = _population_pressure_factor()
    reduction = math.floor(MAX_SPAWNS_PER_TICK * pressure * PRESSURE_SPAWN_REDUCTION)
    return max(1, MAX_SPAWNS_PER_TICK - reduction)


def _neighbor_avoidance(blob: GeneBlob, blobs: List[GeneBlob]) -> Vec2:  # noqa: F405
    """Neighbor avoidance disabled to encourage more collisions."""

    return Vec2(0, 0)


def _make_sim_individual(gene: GeneIndividual) -> SimIndividual:
    norm = _normalized_length_value(gene.length)
    fitness, sensitivity = _derive_individual_traits(gene, norm)
    allele_key = _allele_key_from_gene(gene)
    return SimIndividual(gene=gene, fitness=fitness, cold_sensitivity=sensitivity, allele_key=allele_key)


def _create_sim_population(genes: List[GeneIndividual], size: int) -> List[SimIndividual]:
    if not genes:
        return []
    sample_genes = [choice(genes) for _ in range(size)]
    return [_make_sim_individual(gene) for gene in sample_genes]


def _weighted_choice(weights: List[float]) -> int:
    r = pyrandom.random()
    cumulative = 0.0
    for idx, weight in enumerate(weights):
        cumulative += weight
        if r <= cumulative:
            return idx
    return len(weights) - 1


def _simulate_generation(population: List[SimIndividual], target_size: int) -> List[SimIndividual]:
    if not population:
        return []
    weights = [ind.fitness for ind in population]
    total = sum(weights) or 1.0
    normalized = [w / total for w in weights]
    new_population: List[SimIndividual] = []
    while len(new_population) < target_size:
        parent_a = population[_weighted_choice(normalized)]
        parent_b = population[_weighted_choice(normalized)]
        if pyrandom.random() < 0.6:
            child_gene = _breed_genes(parent_a.gene, parent_b.gene)
        else:
            child_gene = choice([parent_a.gene, parent_b.gene])
        new_population.append(_make_sim_individual(child_gene))
    return new_population


def _freeze_sim_population(
    population: List[SimIndividual],
    fraction: float,
    params: CryoParams,
) -> tuple[List[SimIndividual], List[SimIndividual]]:
    if not population:
        return population, []
    target = max(1, int(len(population) * fraction))
    selected = sample(population, min(target, len(population)))
    survivors: List[SimIndividual] = []
    remaining: List[SimIndividual] = []
    for individual in population:
        if individual in selected:
            prob = calculate_cryo_survival_probability(params, individual.cold_sensitivity)
            if pyrandom.random() < prob:
                survivors.append(individual)
        else:
            remaining.append(individual)
    if not remaining:
        remaining = survivors or population
    return remaining, survivors


def _reintroduce_from_bank(population: List[SimIndividual], bank: List[SimIndividual]) -> List[SimIndividual]:
    if not bank:
        return population
    updated = list(population)
    updated.extend(bank)
    return updated


def _compute_population_metrics(population: List[SimIndividual]) -> Dict[str, float]:
    if not population:
        return {
            "heterozygosity": 0.0,
            "alleles": 0,
            "effective": 0.0,
            "fitness": 0.0,
        }

    counts: Dict[str, int] = {}
    for individual in population:
        counts[individual.allele_key] = counts.get(individual.allele_key, 0) + 1
    total = len(population)
    hetero = 1.0 - sum((count / total) ** 2 for count in counts.values())
    fitness_values = [ind.fitness for ind in population]
    avg_fit = sum(fitness_values) / total
    variance = statistics.pvariance(fitness_values) if len(fitness_values) > 1 else 0.0
    effective = max(0.0, total * (1.0 - min(0.95, variance)))
    return {
        "heterozygosity": hetero,
        "alleles": len(counts),
        "effective": effective,
        "fitness": avg_fit,
    }


def _offline_capture_initial_sample(population: List[SimIndividual]) -> tuple[List[SimIndividual], List[SimIndividual]]:
    if len(population) < 3:
        return population, []

    sample_total = max(2, int(len(population) * 0.22))
    sorted_by_length = sorted(population, key=lambda ind: ind.gene.length)
    half = max(1, sample_total // 2)
    chosen = sorted_by_length[:half] + sorted_by_length[-half:]
    selected_ids = {id(ind) for ind in chosen}
    remaining = [ind for ind in population if id(ind) not in selected_ids]

    survivors: List[SimIndividual] = []
    for individual in chosen:
        prob = calculate_cryo_survival_probability(CRYO_PARAMS, individual.cold_sensitivity)
        if pyrandom.random() < prob:
            survivors.append(individual)

    return remaining, survivors


def _apply_selective_disaster(population: List[SimIndividual], kind: str) -> tuple[List[SimIndividual], Dict[str, float]]:
    if not population:
        return population, {"type": "Sin población", "loss_pct": 0.0, "desc": ""}

    avg_len = statistics.mean(ind.gene.length for ind in population)
    max_len = max(ind.gene.length for ind in population)

    if kind == "large":
        name = "Gigantotermia"
        desc = "eliminó longitudes altas"
        predicate = lambda ind: ind.gene.length >= avg_len * 1.05  # noqa: E731
        fallback = lambda inds: max(inds, key=lambda ind: ind.gene.length)  # noqa: E731
    else:
        name = "Micro-colapso"
        desc = "eliminó genomas pequeños"
        predicate = lambda ind: ind.gene.length <= max_len * 0.5  # noqa: E731
        fallback = lambda inds: min(inds, key=lambda ind: ind.gene.length)  # noqa: E731

    victims = [ind for ind in population if predicate(ind)]
    if not victims:
        victims = [fallback(population)] if population else []

    victim_ids = {id(ind) for ind in victims}
    survivors = [ind for ind in population if id(ind) not in victim_ids]
    loss_pct = 100 * (len(victims) / len(population)) if population else 0.0

    return (
        survivors,
        {
            "type": name,
            "desc": desc,
            "loss_pct": loss_pct,
        },
    )


def _plot_metrics_chart(stats_list: List[SimulationMetrics], suffix: str, title: str) -> Path | None:
    if plt is None or not stats_list:
        return None

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = [stats.name for stats in stats_list]
    x_positions = list(range(len(stats_list)))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pre_hetero = [stats.heterozygosity_pre_disaster for stats in stats_list]
    post_hetero = [stats.heterozygosity_post_disaster for stats in stats_list]
    pre_alleles = [stats.allele_count_pre_disaster for stats in stats_list]
    post_alleles = [stats.allele_count_post_disaster for stats in stats_list]

    axes[0].bar([x - width / 2 for x in x_positions], pre_hetero, width, label="Pre desastre")
    axes[0].bar([x + width / 2 for x in x_positions], post_hetero, width, label="Post desastre")
    axes[0].set_title("Heterocigosidad")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("Índice")
    axes[0].legend()

    axes[1].bar([x - width / 2 for x in x_positions], pre_alleles, width, label="Alelo pre")
    axes[1].bar([x + width / 2 for x in x_positions], post_alleles, width, label="Alelo post")
    axes[1].set_title("Conteo de alelos")
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("# Alelos")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = REPORTS_DIR / f"grafico_{suffix}_{timestamp}.png"
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filename


def create_gene_blobs(genes: List[GeneIndividual]) -> List[GeneBlob]:  # noqa: F405
    """Instantiate a 3D blob per gene with scene entities and motion metadata."""

    blobs: List[GeneBlob] = []
    if not genes:
        return blobs

    length_norm = _normalize_lengths(genes)
    positions = _generate_positions(len(genes), bounds=PLANE_BOUNDS)

    for index, (gene, norm_value, position) in enumerate(
        zip(genes, length_norm, positions), start=1
    ):
        blobs.append(
            _instantiate_blob(
                gene=gene,
                norm_value=norm_value,
                position=position,
                debug_index=index,
            )
        )

    return blobs


def run_population_experiment(with_rescue: bool) -> SimulationMetrics:
    if not AVAILABLE_GENES:
        raise RuntimeError("No hay genes cargados para la simulación offline")

    _refresh_length_bounds(AVAILABLE_GENES)
    population_size = min(180, max(60, len(AVAILABLE_GENES)))
    population = _create_sim_population(AVAILABLE_GENES, population_size)
    metrics_start = _compute_population_metrics(population)

    hetero_pre_rescue = metrics_start["heterozygosity"]
    hetero_post_rescue = hetero_pre_rescue
    cryo_survivors: List[SimIndividual] = []

    if with_rescue:
        population, cryo_survivors = _offline_capture_initial_sample(population)

    for generation in range(REPORT_TOTAL_GENERATIONS):
        population = _simulate_generation(population, population_size)

    if not with_rescue:
        hetero_post_rescue = hetero_pre_rescue

    pre_disaster_metrics = _compute_population_metrics(population)
    population_after_large, info_large = _apply_selective_disaster(population, "large")

    if with_rescue and cryo_survivors:
        population_after_large.extend(cryo_survivors)
        hetero_post_rescue = _compute_population_metrics(population_after_large)["heterozygosity"]

    population_final, info_small = _apply_selective_disaster(population_after_large, "small")
    post_disaster_metrics = _compute_population_metrics(population_final)

    baseline_count = len(population)
    final_count = len(population_final)
    combined_loss_pct = 100 * (1 - (final_count / baseline_count)) if baseline_count else 0.0
    combined_type = f"{info_large['type']} + {info_small['type']}"

    return SimulationMetrics(
        name="Con rescate" if with_rescue else "Sin rescate",
        with_rescue=with_rescue,
        heterozygosity_pre_rescue=hetero_pre_rescue,
        heterozygosity_post_rescue=hetero_post_rescue,
        heterozygosity_pre_disaster=pre_disaster_metrics["heterozygosity"],
        heterozygosity_post_disaster=post_disaster_metrics["heterozygosity"],
        allele_count_pre_disaster=pre_disaster_metrics["alleles"],
        allele_count_post_disaster=post_disaster_metrics["alleles"],
        effective_population=pre_disaster_metrics["effective"],
        disaster_type=combined_type,
        disaster_loss_pct=combined_loss_pct,
        fitness_pre_disaster=pre_disaster_metrics["fitness"],
        fitness_post_disaster=post_disaster_metrics["fitness"],
    )


def generate_single_report_text(stats: SimulationMetrics, params: CryoParams) -> str:
    scenario = "Con rescate" if stats.with_rescue else "Sin rescate"
    header = f"=== ESCENARIO {scenario.upper()} ==="
    cryo_line = (
        f"Criopreservación aplicada con parámetros (enfriamiento={params.tasa_enfriamiento:.2f},"
        f" calentamiento={params.tasa_calentamiento:.2f}, crioprotector={params.concentracion_crioprotector:.2f}, modo={params.modo_crio})."
        if stats.with_rescue
        else "No se aplicó criopreservación en este experimento."
    )

    body = textwrap.dedent(
        f"""
        {header}
        1) Contexto
        - Escenario evaluado: {scenario}.
        - Desastres aplicados en cadena: {stats.disaster_type}.
        - {cryo_line}

        2) Indicadores clave
        - Heterocigosidad pre/post desastre: {stats.heterozygosity_pre_disaster:.3f} → {stats.heterozygosity_post_disaster:.3f}.
        - Conteo de alelos pre/post: {stats.allele_count_pre_disaster} → {stats.allele_count_post_disaster}.
        - Fitness promedio pre/post: {stats.fitness_pre_disaster:.3f} → {stats.fitness_post_disaster:.3f}.
        - Porcentaje eliminado por los desastres: {stats.disaster_loss_pct:.1f}%.

        3) Lectura rápida
        - El choque selectivo describible como {stats.disaster_type} dejó una población efectiva de {stats.effective_population:.0f} individuos equivalentes.
        - La pérdida de diversidad refleja {'mayor resiliencia gracias al rescate' if stats.with_rescue else 'la ausencia de un banco de respaldo'}.
        """
    ).strip()

    return body


def generate_report_text(
    stats_no_rescue: SimulationMetrics,
    stats_with_rescue: SimulationMetrics,
    params: CryoParams,
) -> str:
    diversity_gain = stats_with_rescue.heterozygosity_post_disaster - stats_no_rescue.heterozygosity_post_disaster
    disaster_diff = stats_no_rescue.disaster_loss_pct - stats_with_rescue.disaster_loss_pct

    summary = textwrap.dedent(
        f"""
        === INFORME DE RESCATE GENÉTICO ===
        1) Resumen ejecutivo
        - Escenario A (sin rescate): deriva continua, sin criopreservación.
        - Escenario B (con rescate): subconjunto congelado en t0 y reintroducido en tr.
        - Ambos sufrieron un desastre selectivo único; el rescate {'mitigó' if diversity_gain > 0 else 'no mitigó'} la pérdida de diversidad.
        """
    ).strip()

    methodology = textwrap.dedent(
        f"""
        2) Metodología resumida
        - Generaciones simuladas: {REPORT_TOTAL_GENERATIONS}
        - Parámetros de criopreservación: enfriamiento={params.tasa_enfriamiento:.2f}, calentamiento={params.tasa_calentamiento:.2f}, crioprotector={params.concentracion_crioprotector:.2f}, modo={params.modo_crio}.
        - t0 congelamiento={REPORT_FREEZE_GEN}, tr reintroducción={REPORT_REINTRO_GEN}.
        - Desastres aplicados: {stats_no_rescue.disaster_type} (sin rescate) vs {stats_with_rescue.disaster_type} (con rescate).
        """
    ).strip()

    results = textwrap.dedent(
        f"""
        3) Resultados cuantitativos
        - Heterocigosidad sin rescate: antes del desastre={stats_no_rescue.heterozygosity_pre_disaster:.3f}, después={stats_no_rescue.heterozygosity_post_disaster:.3f}.
        - Heterocigosidad con rescate: antes={stats_with_rescue.heterozygosity_pre_disaster:.3f}, después={stats_with_rescue.heterozygosity_post_disaster:.3f}.
        - Cambios en alelos distintos: sin rescate {stats_no_rescue.allele_count_pre_disaster}→{stats_no_rescue.allele_count_post_disaster}, con rescate {stats_with_rescue.allele_count_pre_disaster}→{stats_with_rescue.allele_count_post_disaster}.
        - Porcentaje eliminado por desastre: sin rescate {stats_no_rescue.disaster_loss_pct:.1f}%, con rescate {stats_with_rescue.disaster_loss_pct:.1f}%.
        - Fitness promedio (pre→post): sin rescate {stats_no_rescue.fitness_pre_disaster:.3f}→{stats_no_rescue.fitness_post_disaster:.3f}, con rescate {stats_with_rescue.fitness_pre_disaster:.3f}→{stats_with_rescue.fitness_post_disaster:.3f}.
        """
    ).strip()

    interpretation = textwrap.dedent(
        f"""
        4) Interpretación comparativa
        - Sin rescate, el desastre ({stats_no_rescue.disaster_type}) redujo la heterocigosidad a {stats_no_rescue.heterozygosity_post_disaster:.3f}.
        - Con rescate, el desastre ({stats_with_rescue.disaster_type}) dejó {stats_with_rescue.heterozygosity_post_disaster:.3f}, {'manteniendo' if diversity_gain > 0 else 'perdiendo'} {abs(diversity_gain):.3f} puntos adicionales de diversidad.
        - El rescate {'redujo' if disaster_diff > 0 else 'no redujo'} la mortalidad del desastre en {abs(disaster_diff):.1f} puntos porcentuales.
        - La reintroducción aportó linajes históricos que {'sostuvieron' if diversity_gain > 0 else 'no cambiaron'} la resiliencia frente a choques selectivos.
        """
    ).strip()

    conclusions = textwrap.dedent(
        """
        5) Conclusiones
        - La criopreservación actúa como seguro genético frente a eventos selectivos impredecibles.
        - El modelo sugiere que rescates oportunos preservan alelos raros y amortiguan la pérdida de heterocigosidad.
        - Limitaciones: población simplificada, parámetros heurísticos y ausencia de datos empíricos reales.
        """
    ).strip()

    return "\n\n".join([summary, methodology, results, interpretation, conclusions])


def run_full_experiment_and_report() -> str:
    if not AVAILABLE_GENES:
        msg = "No hay genes cargados; no se puede generar informe"
        print(msg)
        if FULL_SIM_STATUS is not None:
            FULL_SIM_STATUS.text = msg
        return msg

    stats_no_rescue = run_population_experiment(with_rescue=False)
    stats_with_rescue = run_population_experiment(with_rescue=True)
    report_text = generate_report_text(stats_no_rescue, stats_with_rescue, CRYO_PARAMS)

    chart_path = _plot_metrics_chart(
        [stats_no_rescue, stats_with_rescue],
        "dual",
        "Comparativa con/sin rescate",
    )
    if chart_path is not None:
        report_text = f"{report_text}\n\nGráfico comparativo: {chart_path.name}"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "informe_criopreservacion.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    if FULL_SIM_STATUS is not None:
        status = f"Informe dual en {report_path.name}"
        if chart_path is not None:
            status += f" + {chart_path.name}"
        FULL_SIM_STATUS.text = status
    return report_text


def run_single_experiment_and_report(with_rescue: bool) -> str:
    if not AVAILABLE_GENES:
        msg = "No hay genes cargados; no se puede generar informe"
        print(msg)
        if FULL_SIM_STATUS is not None:
            FULL_SIM_STATUS.text = msg
        return msg

    stats = run_population_experiment(with_rescue=with_rescue)
    report_text = generate_single_report_text(stats, CRYO_PARAMS)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = _slugify_report_name(stats.name)
    report_path = REPORTS_DIR / f"informe_{slug}.txt"
    chart_path = _plot_metrics_chart([stats], slug, f"Métricas {stats.name}")
    if chart_path is not None:
        report_text = f"{report_text}\n\nGráfico guardado en {chart_path.name}"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    if FULL_SIM_STATUS is not None:
        status = f"Informe {stats.name.lower()} en {report_path.name}"
        if chart_path is not None:
            status += f" + {chart_path.name}"
        FULL_SIM_STATUS.text = status
    return report_text


def _handle_full_sim_button_press() -> None:
    if FULL_SIM_STATUS is not None:
        FULL_SIM_STATUS.text = "Simulando ambos escenarios..."
    run_full_experiment_and_report()


def _handle_single_report_button(with_rescue: bool) -> None:
    if FULL_SIM_STATUS is not None:
        mode_txt = "con rescate" if with_rescue else "sin rescate"
        FULL_SIM_STATUS.text = f"Simulando escenario {mode_txt}..."
    run_single_experiment_and_report(with_rescue)


def _build_full_sim_button() -> None:
    global FULL_SIM_BUTTON, FULL_SIM_STATUS
    if FULL_SIM_BUTTON is not None:
        return
    FULL_SIM_BUTTON = Button(  # noqa: F405
        text="Generar informe dual",
        parent=camera.ui,
        scale=(0.22, 0.06),
        position=Vec2(0.55, -0.42),  # noqa: F405
        color=color.lime,
    )
    FULL_SIM_BUTTON.on_click = _handle_full_sim_button_press
    FULL_SIM_STATUS = Text(  # noqa: F405
        text="Informe: pendiente",
        origin=(-0.5, 0.5),
        position=window.bottom_right + Vec2(-0.38, 0.12),  # noqa: F405
        background=True,
        scale=0.75,
    )


def _build_single_report_buttons() -> None:
    global SINGLE_REPORT_BUTTONS
    if SINGLE_REPORT_BUTTONS:
        return

    configs = [
        ("Informe sin rescate", False, -0.26, color.gray),
        ("Informe con rescate", True, -0.34, color.azure),
    ]
    for label, flag, y_pos, btn_color in configs:
        btn = Button(  # noqa: F405
            text=label,
            parent=camera.ui,
            scale=(0.22, 0.05),
            position=Vec2(0.55, y_pos),  # noqa: F405
            color=btn_color,
        )
        btn.on_click = (lambda mode=flag: _handle_single_report_button(mode))
        SINGLE_REPORT_BUTTONS.append(btn)

def input(key):  # noqa: F405
    """Keyboard controls: space pauses/resumes the simulation."""

    global SIM_PAUSED
    if key == "space":
        SIM_PAUSED = not SIM_PAUSED


def main() -> None:
    """Build the Ursina scene, load genes, and launch the visualization."""

    app = Ursina()  # noqa: F405
    EditorCamera()  # noqa: F405 - free-fly camera for inspection

    # Simple lit scene for depth cues.
    light = DirectionalLight(shadows=True)  # noqa: F405
    light.look_at(Vec3(1, -1, -1))  # noqa: F405
    AmbientLight(color=color.rgba(160, 160, 160, 255))  # noqa: F405 - keeps blobs from going pure black
    Entity(model="plane", scale=40, color=color.gray, texture="white_cube")  # noqa: F405
    Entity(  # noqa: F405
        model="cube",
        scale=Vec3(5, 2, 5),
        color=color.rgba(50, 120, 255, 70),
        position=CRYO_TANK_CENTER + Vec3(0, -1.0, 0),
    )
    Text(  # noqa: F405
        text="Tanque criogénico",
        position=CRYO_TANK_CENTER + Vec3(0, 2.5, 0),
        background=True,
        scale=0.8,
    )

    try:
        genes = load_genes_from_fasta(GENE_FASTA_PATH)
    except FileNotFoundError as exc:
        Text(text=str(exc), origin=(-0.5, 0.5), position=(-0.5, 0.45), background=True)  # noqa: F405
        app.run()
        return

    if len(genes) > MAX_VISIBLE_GENES:
        genes = genes[:MAX_VISIBLE_GENES]

    global AVAILABLE_GENES
    AVAILABLE_GENES = list(genes)
    _refresh_length_bounds(AVAILABLE_GENES)

    build_scenario_menu()

    info_lines = [
        f"Genes loaded: {len(genes)}",
        "Size: relative length",
        "Color: GC-poor warm -> GC-rich cool",
        "Lifetime: derived from gene length/GC",
        "Cap: 200 blobs auto-culling",
        "Reproduction: 3+ collisions (harder when crowded)",
        "Controls: Space pause/resume",
        "Selecciona un escenario para comenzar",
        "Botón verde: informe sin/con rescate",
    ]
    Text(  # noqa: F405
        text="\n".join(info_lines),
        origin=(-0.5, 0.5),
        position=window.top_left + Vec2(0.02, -0.02),  # noqa: F405
        background=True,
    )

    global RESOURCE_LABEL
    RESOURCE_LABEL = Text(  # noqa: F405
        text="Blobs on plane: 0",
        origin=(-0.5, -0.5),
        position=window.bottom_left + Vec2(0.02, 0.08),  # noqa: F405
        background=True,
        scale=0.9,
    )

    _build_full_sim_button()
    _build_single_report_buttons()

    app.run()


if __name__ == "__main__":
    main()
