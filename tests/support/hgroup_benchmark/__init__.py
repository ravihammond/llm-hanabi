"""Measure public H-Group operations without importing benchmark machinery."""


# These public moves finish seeds zero, one and two after their saved prefixes.
# The real authority must still confirm terminality on every measured replay.
TERMINAL_EXTENSIONS = ((4,), (4, 4, 4), (0,))
