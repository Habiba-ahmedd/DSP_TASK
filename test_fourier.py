"""Automatic Fourier tests. This is a separate module imported by the GUI.

It uses the corrected Signal Compare functions and the instructor's supplied
Task 5 reference values embedded below, so no external reference-file lookup
or 'Missing reference file' message is needed.
"""
import cmath

from signalcompare import SignalComapreAmplitude, SignalComaprePhaseShift

TOLERANCE = 1e-3

# Instructor's DFT input_Signal_DFT.txt: 1, 3, 5, 7, 9, 11, 13, 15
REFERENCE_INPUT = [1, 3, 5, 7, 9, 11, 13, 15]

# Expected amplitude and phase from Output_Signal_DFT_A,Phase.docx
REFERENCE_AMPLITUDES = [
    64.0,
    20.9050074380220,
    11.3137084989848,
    8.65913760233915,
    8.0,
    8.65913760233915,
    11.3137084989848,
    20.9050074380220,
]
REFERENCE_PHASES = [
    0.0,
    1.96349540849362,
    2.35619449019235,
    2.74889357189107,
    -3.14159265358979,
    -2.74889357189107,
    -2.35619449019235,
    -1.96349540849362,
]


def _complex_values(values):
    return [complex(value) for value in values]


def test_dft_operation(input_samples, dft_coefficients, fourier_transform,
                       actual_amplitudes=None, actual_phases=None,
                       tolerance=TOLERANCE):
    """Test DFT by round-trip reconstruction; compare instructor reference
    too when the current input is the supplied reference signal.
    """

    try:
        reconstructed = fourier_transform(dft_coefficients, inverse=True)
        reconstructed_real = [complex(v).real for v in reconstructed]
        max_imaginary = max((abs(complex(v).imag) for v in reconstructed), default=0.0)

        samples_ok = SignalComapreAmplitude(input_samples, reconstructed_real, tolerance)
        imaginary_ok = max_imaginary <= tolerance
        print(f"DFT reconstruction comparison: {'PASS' if samples_ok else 'FAIL'}", flush=True)
        print(f"DFT imaginary residue: {'PASS' if imaginary_ok else 'FAIL'}", flush=True)

        reference_ok = True
        # Fixed expected DFT values apply only to the instructor's reference input.
        is_reference_input = SignalComapreAmplitude(REFERENCE_INPUT, list(input_samples), 1e-9)
        if is_reference_input:
            if actual_amplitudes is None or actual_phases is None:
                reference_ok = False
            else:
                amp_ok = SignalComapreAmplitude(REFERENCE_AMPLITUDES, actual_amplitudes, tolerance)
                phase_ok = SignalComaprePhaseShift(REFERENCE_PHASES, actual_phases, tolerance)
                print(f"DFT amplitude comparison: {'PASS' if amp_ok else 'FAIL'}", flush=True)
                print(f"DFT phase comparison: {'PASS' if phase_ok else 'FAIL'}", flush=True)
                reference_ok = amp_ok and phase_ok

        passed = samples_ok and imaginary_ok and reference_ok
        print(f"DFT TEST RESULT: {'PASS' if passed else 'FAIL'}", flush=True)
        return passed
    except Exception as exc:
        print(f"DFT TEST RESULT: FAIL ({exc})", flush=True)
        return False


def test_idft_operation(reconstructed_samples, input_coefficients, fourier_transform,
                        expected_samples=None, tolerance=TOLERANCE):
    """Test IDFT by checking that DFT(IDFT(X)) reproduces the input spectrum.
    If the instructor's fixed spectrum is supplied, also compare time samples
    against the instructor's known input signal.
    """


    try:
        reconstructed = _complex_values(reconstructed_samples)
        original_spectrum = _complex_values(input_coefficients)
        recalculated = _complex_values(fourier_transform(reconstructed, inverse=False))

        expected_amplitudes = [abs(v) for v in original_spectrum]
        actual_amplitudes = [abs(v) for v in recalculated]
        expected_phases = [cmath.phase(v) for v in original_spectrum]
        actual_phases = [cmath.phase(v) for v in recalculated]

        amp_ok = SignalComapreAmplitude(expected_amplitudes, actual_amplitudes, tolerance)
        phase_ok = SignalComaprePhaseShift(expected_phases, actual_phases, tolerance)
        max_imaginary = max((abs(v.imag) for v in reconstructed), default=0.0)
        imaginary_ok = max_imaginary <= tolerance

        print(f"IDFT amplitude comparison: {'PASS' if amp_ok else 'FAIL'}", flush=True)
        print(f"IDFT phase comparison: {'PASS' if phase_ok else 'FAIL'}", flush=True)
        print(f"IDFT imaginary residue: {'PASS' if imaginary_ok else 'FAIL'}", flush=True)

        time_ok = True
        if expected_samples is not None:
            actual_real = [v.real for v in reconstructed]
            time_ok = SignalComapreAmplitude(expected_samples, actual_real, tolerance)
            print(f"IDFT time-signal comparison: {'PASS' if time_ok else 'FAIL'}", flush=True)

        passed = amp_ok and phase_ok and imaginary_ok and time_ok
        print(f"IDFT TEST RESULT: {'PASS' if passed else 'FAIL'}", flush=True)
        return passed
    except Exception as exc:
        print(f"IDFT TEST RESULT: FAIL ({exc})", flush=True)
        return False
