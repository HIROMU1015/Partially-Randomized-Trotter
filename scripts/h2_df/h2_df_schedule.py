"""Load the shared schedule from this provider's fixed SOURCE checkout."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from sys import modules

__all__ = (
    "AXES", "FORMULAS", "LABELS", "NATIVE", "bind_rounds", "calibration_design", "case_rows",
    "design_key", "digest", "enc", "exact", "group_key", "grouped_rows", "path_count",
    "physical_id", "price_cells", "read", "requested_width", "rounds", "select_cases",
)

# The controller can run from a newer transport. Rebuild this provider's
# schedules from its own source file, even if the controller imported its copy.
_path = Path(__file__).resolve().parents[2] / "src/trottertracks/rpe_hchain_schedule.py"
_name = "_fixed_hchain_schedule_" + sha256(str(_path).encode()).hexdigest()
_spec = spec_from_file_location(_name, _path)
_schedule = module_from_spec(_spec)
_spec.loader.exec_module(_schedule)
modules[_name] = _schedule
globals().update({name: getattr(_schedule, name) for name in __all__})
