"""Tools to check, profile and tune the fast-inference kernels on a new GPU.

Run `python -m shepherd.fast_inference.tune --help`, or see docs/kernel_tuning.md.

    config.py    the tunable knobs (environment variables) and the sweep's search spaces
    harness.py   input capture, kernel-call replay, custom-kernel slots, timing
    __main__.py  the command-line tool
"""
