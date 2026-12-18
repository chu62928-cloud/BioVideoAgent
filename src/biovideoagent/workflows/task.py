"""Production task contract shared by new lessons, resumes and teacher revisions."""

DURATION = range(15, 41)
TEXT_BUDGET = range(1, 151)
STRATEGIES = ("auto", "grounded_schematic", "natural_motion")
BACKENDS = ("auto", "manim")
DEFAULTS = {
    "duration": 30, "audience": "grades 10-12", "language": "en", "budget": 40,
    "backend": "auto", "render_strategy": "auto", "require_mixed": False,
}


def validate_route(task):
    backend = task.get("backend", "auto")
    strategy = task.get("render_strategy", "auto")
    if backend not in BACKENDS or strategy not in STRATEGIES:
        raise ValueError("Unknown backend or render strategy")
    if backend == "manim" and strategy == "natural_motion":
        raise ValueError("--backend manim cannot generate natural motion")
    if task.get("require_mixed") and (backend != "auto" or strategy != "auto"):
        raise ValueError("--require-mixed needs automatic backend and render strategy")


def validate_board_routes(task, board):
    """Check saved and repaired shots against the same restrictions as new plans."""
    from ..planning.guidance import DIAGRAM, GENERATIVE
    validate_route(task)
    routes = {shot.get("modality_route") for shot in board["scenes"]}
    if task.get("require_mixed") and routes != {DIAGRAM, GENERATIVE}:
        raise ValueError("Mixed rendering requires both a diagram and a natural shot")
    if task.get("render_strategy") == "natural_motion" and routes != {GENERATIVE}:
        raise ValueError("Natural motion requires generated shots")
    if task.get("backend") == "manim" or task.get("render_strategy") == "grounded_schematic":
        if routes != {DIAGRAM}:
            raise ValueError("Diagram-only rendering requires compiled shots")


def validate_task(task):
    if not isinstance(task.get("request"), str) or not task["request"].strip():
        raise ValueError("--request is required for a new task")
    if (type(task.get("duration")) is not int or task["duration"] not in DURATION
            or type(task.get("budget")) is not int or task["budget"] not in TEXT_BUDGET):
        raise ValueError("Expected duration 15–40 seconds and text requests 1–150")
    if type(task.get("require_mixed")) is not bool:
        raise ValueError("Expected a boolean for require_mixed")
    validate_route(task)
    if "scene_max_duration" in task:
        from ..planning.guidance import SCENE_COUNTS
        cutoff = task["scene_max_duration"]
        if type(cutoff) is not int or cutoff not in range(5, 11) or task["duration"] > max(SCENE_COUNTS) * cutoff:
            raise ValueError("--duration cannot be split under --scene-max-duration")


def read_task(saved):
    """Accept only complete lesson checkpoints. Routing metadata never selects an executor."""
    if not isinstance(saved, dict) or not {"request", "duration", "budget", "backend", "require_mixed"} <= saved.keys():
        raise ValueError("Expected a complete lesson task.json")
    task = dict(saved)
    if task.pop("workflow", "agent") != "agent":
        raise ValueError("Incompatible checkpoint. Start a lesson in a fresh output directory.")
    task.pop("engine", None)
    task = DEFAULTS | task
    validate_task(task)
    return task
