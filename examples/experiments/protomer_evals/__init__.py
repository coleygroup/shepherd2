"""Charge and protomer evaluation of generated molecules.

``run_protomer_evals`` holds the CLI and the evaluation itself; ``dimorphite_correction``
is the plausibility-corrected Dimorphite-DL state used by the ``dimorphite_corrected``
method. Both also run as standalone scripts, e.g.::

    python examples/experiments/protomer_evals/run_protomer_evals.py --output-dir out/
"""

from .run_protomer_evals import METHODS, main

__all__ = ["METHODS", "main"]
