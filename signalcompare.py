import math

def SignalComapreAmplitude(SignalInput=None, SignalOutput=None, tolerance=1e-3):
    """Compare two amplitude sequences using an absolute tolerance."""
    if SignalInput is None or SignalOutput is None:
        return False

    if len(SignalInput) != len(SignalOutput):
        return False

    try:
        return all(
            math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tolerance)
            for expected, actual in zip(SignalInput, SignalOutput)
        )
    except (TypeError, ValueError):
        return False


def RoundPhaseShift(P):
    """Normalize a phase angle to the interval [0, 2*pi)."""
    return float(P % (2 * math.pi))


def _phase_difference(a, b):
    """Return the smallest circular distance between two phase angles."""
    return abs((float(a) - float(b) + math.pi) % (2 * math.pi) - math.pi)


def SignalComaprePhaseShift(SignalInput=None, SignalOutput=None, tolerance=1e-4):
    """Compare phase sequences, accounting for equivalent angles modulo 2*pi."""
    if SignalInput is None or SignalOutput is None:
        return False

    if len(SignalInput) != len(SignalOutput):
        return False

    try:
        return all(
            _phase_difference(expected, actual) <= tolerance
            for expected, actual in zip(SignalInput, SignalOutput)
        )
    except (TypeError, ValueError):
        return False
