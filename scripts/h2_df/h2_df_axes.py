"""Use the common preparation worker's reserved second CPU for X/Y compilation."""

AXIS_OPEN, AXIS_RESERVED, AXIS_SERIAL, AXIS_PARALLEL = range(4)
_axis_slot = None


def use_spare_axis():
    if _axis_slot is None:
        return False
    with _axis_slot.get_lock():
        parallel = _axis_slot.value == AXIS_RESERVED
        _axis_slot.value = AXIS_PARALLEL if parallel else AXIS_SERIAL
        return parallel
