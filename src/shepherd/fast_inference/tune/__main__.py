"""Command-line tool to check, profile and tune the fast-inference kernels on your own GPU.

    python -m shepherd.fast_inference.tune autotune            # everything below, in one go
    python -m shepherd.fast_inference.tune info                # GPU and the tiles in effect
    python -m shepherd.fast_inference.tune capture --bs 96     # record real encoder inputs
    python -m shepherd.fast_inference.tune check   -i X.pt     # accuracy vs the reference model
    python -m shepherd.fast_inference.tune profile -i X.pt     # time per kernel and per layer
    python -m shepherd.fast_inference.tune sweep   -i X.pt -o tuned.json   # tune the tiles
    python -m shepherd.fast_inference.tune bench --config tuned.json --ref  # end-to-end speed
    python -m shepherd.fast_inference.tune env tuned.json      # print the exports

`check`, `profile`, `sweep` and `bench` take `--config FILE` and `--set VAR=VALUE` to try a
configuration, and `--impl attn=my_kernel.py:my_attention` to try your own kernel in place of a
shipped one. See docs/kernel_tuning.md.
"""
from __future__ import annotations

import argparse
import inspect
import itertools
import json
import os
import shlex
import sys
import time

_REEXEC = "SHEPHERD_TUNE_REEXEC"


# ---------------------------------------------------------------------------------------------
# Environment: config files and --set
# ---------------------------------------------------------------------------------------------

def _wanted_env(a) -> dict:
    from .config_file import load_env
    env = {}
    for path in getattr(a, "config", None) or []:
        env.update(load_env(path))
    for s in getattr(a, "set", None) or []:
        k, eq, v = s.partition("=")
        if not eq or not k.startswith("SHEPHERD_"):
            sys.exit(f"--set expects SHEPHERD_VAR=VALUE, got {s!r}")
        env[k] = v
    return env


def _apply_env_or_reexec(a):
    """Set the config's variables. The kernel modules read them at import, so restart if needed."""
    env = _wanted_env(a)
    if all(os.environ.get(k) == v for k, v in env.items()):
        os.environ.pop(_REEXEC, None)
        return env
    if os.environ.get(_REEXEC):
        sys.exit(f"internal error: environment not applied after restart: {env}")
    os.environ.update(env)
    os.environ[_REEXEC] = "1"
    os.execv(sys.executable, [sys.executable, "-m", "shepherd.fast_inference.tune", *sys.argv[1:]])


def _config_model(paths) -> str | None:
    """Return the last non-empty `"model"` field across the given config JSON files, or None."""
    model = None
    for path in paths or []:
        with open(os.path.expanduser(path)) as f:
            data = json.load(f)
        if isinstance(data, dict):
            m = data.get("model")
            if isinstance(m, str) and m:
                model = m
    return model


# ---------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------

def _hdr(t):
    print(f"\n== {t} " + "=" * max(0, 86 - len(t)), flush=True)


def _setup(a):
    """Load the captured inputs and the model they came from, and patch it for eager replay."""
    import torch
    from . import harness as H
    torch.set_float32_matmul_precision(a.matmul_precision)
    if not os.path.exists(a.inputs):
        sys.exit(f"{a.inputs} not found. Record inputs first:\n"
                 f"  python -m shepherd.fast_inference.tune capture --out {a.inputs}")
    calls, meta = H.load_capture(a.inputs)
    model_type = a.model or meta["model"]
    ckpt = a.ckpt or meta.get("ckpt")
    print(f"inputs: {a.inputs}  ({len(calls)} encoder calls, bs={meta['bs']}, N_x1={meta['n_x1']}, "
          f"captured on {meta['gpu']})", flush=True)
    model = H.load(model_type, ckpt)
    lmax = H.model_lmax(model)
    H.enable_eager(model)
    impls = H.parse_impls(a.impl)
    return model, lmax, calls, meta, impls


def _cands(lmax, impls):
    from . import harness as H
    return {s: (impls[s][0] if s in impls else H.shipped(lmax, s)) for s in ("attn", "edge")}


def _print_config(lmax, device, title="tile configuration in effect"):
    from . import config as C
    cur, dflt = C.current(lmax, device), C.shipped_defaults(lmax, device)
    print(f"{title} (lmax={lmax}, search space {C.space_name(lmax)}):")
    for k in C.tile_env_names(lmax):
        mark = "" if cur[k] == dflt[k] else f"   (shipped default {dflt[k]})"
        print(f"  {k:32s} {cur[k]}{mark}")
    for k, v in C.import_time_env().items():
        print(f"  {k:32s} {v}   (import-time)")


# ---------------------------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------------------------

def kernel_accuracy(kcalls, lmax, impls, tol):
    """Each slot call vs the shipped kernel with shipped tiles, on the same inputs."""
    from . import harness as H
    import torch
    fns = _cands(lmax, impls)
    rows = []
    for k in kcalls:
        with torch.no_grad():
            out = fns[k.slot](*k.args, **k.kwargs)
        same = tuple(out.shape) == tuple(k.out.shape)
        rows.append(H.Check(f"{k.slot:4s} {k.layer}", H.rel_err(out, k.out) if same else float("inf"),
                            bool(torch.isfinite(out).all()), tol,
                            dict(E=k.n_edges) if same else dict(E=k.n_edges, shape=tuple(out.shape))))
    return rows


def encoder_accuracy(model, calls, lmax, impls, tol_ratio, tol_abs, seed=0):
    """Fast encoder vs the reference encoder in fp32, next to the reference's own TF32 error."""
    import torch
    from . import harness as H
    encs = H.encoders(model)
    rows = []
    prev = torch.get_float32_matmul_precision()
    for c in calls:
        enc = encs[c["encoder"]]
        args, kwargs = H.to_cuda(c["args"]), H.to_cuda(c["kwargs"])
        outs = {}
        name = c["encoder"].replace("decoder_joint_heterogeneous_graph_encoder", "joint_encoder")
        try:
            with torch.no_grad():
                for tag, prec, fwd in (("ref32", "highest", enc._orig_forward_direct),
                                       ("ref_tf32", "high", enc._orig_forward_direct),
                                       ("fast", prev, enc._forward_direct)):
                    torch.set_float32_matmul_precision(prec)
                    torch.manual_seed(seed)  # the edge frames draw rand_like
                    with H.install(lmax, impls if tag == "fast" else {}):
                        outs[tag] = fwd(*args, **kwargs)
        except torch.OutOfMemoryError:
            del outs
            torch.cuda.empty_cache()
            rows.append(H.Check(f"{name}@{c['step']}", float("nan"), True, float("nan"),
                                skipped="the reference encoder ran out of GPU memory"))
            continue
        finally:
            torch.set_float32_matmul_precision(prev)
        ref = outs["ref32"]
        err = lambda o: max(H.rel_err(o[i], ref[i]) for i in range(2))  # noqa: E731  (x and x_final)
        floor = err(outs["ref_tf32"])
        fin = all(bool(torch.isfinite(t).all()) for t in outs["fast"])
        bound = inspect.signature(enc._orig_forward_direct).bind(*args, **kwargs).arguments
        rows.append(H.Check(f"{name}@{c['step']}", err(outs["fast"]), fin, max(tol_ratio * floor, tol_abs),
                            dict(floor=floor, N=int(bound["x_input"].shape[0]),
                                 E=int(bound["edge_index"].shape[1]))))
        del outs, args, kwargs
    return rows


def e2e_finite(model, lmax, impls, meta, bs, reps, seed=0):
    """Full fast generations, counting samples with any non-finite value."""
    import numpy as np
    import torch
    from . import harness as H
    H.ensure_compiled(model)  # compiled, as in normal use
    bad = tot = 0
    kw = dict(charge=meta["charge"]) if meta.get("charge") is not None else {}
    with H.install(lmax, impls):
        for r in range(reps):
            torch.manual_seed(seed + r)
            t = time.time()
            samples = model.generate(batch_size=bs, N_x1=meta["n_x1"], N_x4=meta["n_x4"], verbose=False, **kw)
            for s in samples:
                vals = [v for part in s.values() if isinstance(part, dict) for v in part.values()]
                ok = all(np.isfinite(np.asarray(v, dtype=float)).all() for v in vals
                         if isinstance(v, np.ndarray) and v.dtype.kind in "fc")
                bad += not ok
                tot += 1
            print(f"  run {r + 1}/{reps}: {len(samples)} samples, {time.time() - t:.0f} s, non-finite so far {bad}",
                  flush=True)
    return bad, tot


def _report(rows, title, limit_desc, verbose):
    skipped = [r for r in rows if r.skipped]
    rows_ = [r for r in rows if not r.skipped]
    _hdr(title)
    print(limit_desc)
    for r in skipped:
        print(f"  SKIP {r.name:46s} {r.skipped}")
    if skipped:
        print("  (capture at a smaller batch size for the encoder-level check, e.g. capture --bs 48; "
              "kernel-level checks and tuning can still use the larger capture)")
    if not rows_:
        print("  -> INCOMPLETE: nothing could be compared")
        return "INCOMPLETE"
    worst = max(rows_, key=lambda r: (not r.finite, r.rel / max(r.limit, 1e-30)))
    fails = [r for r in rows_ if not r.ok]
    show = rows_ if verbose else sorted(rows_, key=lambda r: -r.rel / max(r.limit, 1e-30))[:8]
    for r in show:
        ex = "  ".join(f"{k}={v:.1e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.extra.items())
        print(f"  {'ok  ' if r.ok else 'FAIL'} {r.name:46s} rel={r.rel:.2e} (limit {r.limit:.1e})  "
              f"{'' if r.finite else 'NON-FINITE  '}{ex}")
    if not verbose and len(rows_) > len(show):
        print(f"  ... {len(rows_) - len(show)} more (sorted by error / limit; --verbose for all)")
    verdict = "FAIL" if fails else ("INCOMPLETE" if skipped else "PASS")
    print(f"  -> {verdict}: {len(rows_) - len(fails)}/{len(rows)} within limits"
          f"{f', {len(skipped)} skipped' if skipped else ''}; closest to its limit: {worst.name} "
          f"rel={worst.rel:.2e} (limit {worst.limit:.1e})")
    return verdict


def cmd_check(a, model=None, lmax=None, calls=None, meta=None, impls=None, kcalls=None):
    import torch
    from . import harness as H
    if model is None:
        model, lmax, calls, meta, impls = _setup(a)
    dev = torch.device("cuda", torch.cuda.current_device())
    _print_config(lmax, dev)
    if impls:
        print("custom kernels: " + ", ".join(f"{s} -> {f.__module__}.{f.__name__}" for s, (f, _) in impls.items()))
    verdicts = []
    if kcalls is None:
        kcalls = H.record_kernel_calls(model, calls, lmax)
    verdicts.append(_report(kernel_accuracy(kcalls, lmax, impls, a.tol_kernel),
                  "kernel level: each kernel call vs the shipped kernel (shipped tiles), same inputs",
                  f"limit: rel. L2 error <= {a.tol_kernel:g} (--tol-kernel), all finite", a.verbose))
    with H.parked(kcalls):
        verdicts.append(_report(encoder_accuracy(model, calls, lmax, impls, a.tol_ratio, a.tol_abs),
                      "encoder level: fast encoder vs reference encoder in fp32",
                      f"floor = error of the reference itself with TF32 matmuls; limit = max({a.tol_ratio:g} x floor, "
                      f"{a.tol_abs:g})  (--tol-ratio, --tol-abs)", a.verbose))
        if a.e2e:
            _hdr(f"end to end: {a.e2e} full fast generation(s) at bs={a.e2e_bs or meta['bs']}")
            bad, tot = e2e_finite(model, lmax, impls, meta, a.e2e_bs or meta["bs"], a.e2e)
            print(f"  -> {'PASS' if bad == 0 else 'FAIL'}: {bad}/{tot} samples with non-finite values")
            verdicts.append("PASS" if bad == 0 else "FAIL")
    result = next((v for v in ("FAIL", "INCOMPLETE") if v in verdicts), "PASS")
    _hdr("RESULT: " + result)
    return result


# ---------------------------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------------------------

def cmd_profile(a, model=None, lmax=None, calls=None, meta=None, impls=None, kcalls=None):
    import torch
    from . import harness as H
    if model is None:
        model, lmax, calls, meta, impls = _setup(a)
    dev = torch.device("cuda", torch.cuda.current_device())
    _print_config(lmax, dev)
    if kcalls is None:
        kcalls = H.record_kernel_calls(model, calls, lmax)
    fns = _cands(lmax, impls)
    mods = H.kernel_modules(impls)
    n_steps = len({c["step"] for c in calls})
    for slot in ("attn", "edge"):
        ks = [k for k in kcalls if k.slot == slot]
        if not ks:
            continue
        run = lambda: H.replay(ks, fns[slot])  # noqa: E731
        wall = H.time_ms(run, a.reps)
        run()
        with H.time_triton_kernels(mods) as sink:
            for _ in range(a.reps):
                run()
            torch.cuda.synchronize()
        per = {}
        for name, s, e in sink:
            t, n = per.get(name, (0.0, 0))
            per[name] = (t + s.elapsed_time(e), n + 1)
        _hdr(f"slot {slot}: {len(ks)} calls over {n_steps} captured step(s), {wall:.2f} ms wall per pass")
        denom = max(wall, 1e-9)
        tot = 0.0
        for name, (t, n) in sorted(per.items(), key=lambda kv: -kv[1][0]):
            t /= a.reps
            tot += t
            print(f"  {name:28s} {t:9.3f} ms  {100 * t / denom:5.1f}%   {n // a.reps:4d} launches")
        print(f"  {'(torch ops, launch gaps)':28s} {wall - tot:9.3f} ms  {100 * (wall - tot) / denom:5.1f}%")
        if a.verbose:
            for k in ks:
                print(f"    {k.layer:46s} E={k.n_edges:8d}  {H.time_ms(lambda: fns[slot](*k.args, **k.kwargs), a.reps):8.3f} ms")
    _hdr("whole encoders: reference vs fast forward (eager), ms per call")
    encs = H.encoders(model)
    tr = tf = 0.0
    ref_oom = False
    with H.parked(kcalls):
        for c in calls:
            enc = encs[c["encoder"]]
            args, kwargs = H.to_cuda(c["args"]), H.to_cuda(c["kwargs"])
            name = c["encoder"].replace("decoder_joint_heterogeneous_graph_encoder", "joint_encoder")
            try:
                with torch.no_grad():
                    r = H.time_ms(lambda: enc._orig_forward_direct(*args, **kwargs), max(3, a.reps // 3))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                r = None
                ref_oom = True
            with torch.no_grad(), H.install(lmax, impls):
                f = H.time_ms(lambda: enc._forward_direct(*args, **kwargs), a.reps)
            tf += f
            if r is not None:
                tr += r
                print(f"  {name + '@' + str(c['step']):48s} ref {r:8.2f}   fast {f:8.2f}   x{r / f:5.1f}")
            else:
                print(f"  {name + '@' + str(c['step']):48s} ref      OOM   fast {f:8.2f}")
            del args, kwargs
    if ref_oom:
        print(f"  {'total':48s} ref      OOM   fast {tf:8.2f}   (reference OOM on >=1 call)")
    else:
        print(f"  {'total':48s} ref {tr:8.2f}   fast {tf:8.2f}   x{tr / tf:5.1f}")
    print("\nThe fast forward is eager here; under torch.compile (normal use) the node-level ops are fused, "
          "so the kernels' share of a step is larger.")


# ---------------------------------------------------------------------------------------------
# Tile sweep
# ---------------------------------------------------------------------------------------------

def _evaluate(ks, fn, env, reps):
    """(ms, max rel error vs shipped, finite) of the slot calls `ks` with tile config `env`, or an error string."""
    import torch
    from . import config as C
    from . import harness as H
    try:
        with C.override(env):
            outs = H.replay(ks, fn)
            torch.cuda.synchronize()
            err = max((H.rel_err(o, k.out) if tuple(o.shape) == tuple(k.out.shape) else float("inf"))
                      for o, k in zip(outs, ks)) if ks else 0.0
            fin = all(bool(torch.isfinite(o).all()) for o in outs)
            del outs
            ms = H.time_ms(lambda: H.replay(ks, fn), reps)
        return ms, err, fin
    except Exception as ex:  # out of shared memory / registers, invalid tile, ...
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        lines = [ln.strip() for ln in str(ex).splitlines() if ln.strip()]
        return f"{type(ex).__name__}: {lines[-1][:90] if lines else ''}"


def cmd_sweep(a, model=None, lmax=None, calls=None, meta=None, impls=None, kcalls=None):
    import torch
    from . import config as C
    from . import harness as H
    if model is None:
        model, lmax, calls, meta, impls = _setup(a)
    dev = torch.device("cuda", torch.cuda.current_device())
    _print_config(lmax, dev, "starting configuration")
    if kcalls is None:
        kcalls = H.record_kernel_calls(model, calls, lmax)
    fns = _cands(lmax, impls)
    space = C.space_for(lmax)
    groups = a.groups.split(",") if a.groups else list(space)
    unknown = [g for g in groups if g not in space]
    if unknown:
        sys.exit(f"unknown --groups {unknown}; this path has: {', '.join(space)}")
    by_slot = {s: [k for k in kcalls if k.slot == s] for s in ("attn", "edge")}
    best = C.current(lmax, dev)
    dflt = C.shipped_defaults(lmax, dev)
    def ms_of(slot, env, reps):
        r = _evaluate(by_slot[slot], fns[slot], env, reps)
        if isinstance(r, str):
            sys.exit(f"the {slot} slot fails with {env}: {r}")
        return r
    start_ms = {s: ms_of(s, best, a.reps)[0] for s in by_slot}
    default_ms = {s: ms_of(s, dflt, a.reps)[0] for s in by_slot}
    log = {}
    t_start = time.time()
    for p in range(a.passes):
        for g in groups:
            slot, knobs = space[g]
            if g == "attn.rotate" and best.get("SHEPHERD_L2_S1_IMPL") == "fused":
                print(f"\n-- {g}: skipped (only used with SHEPHERD_L2_S1_IMPL=msg)")
                continue
            ks = by_slot[slot]
            combos = list(itertools.product(*(kn.values for kn in knobs)))
            _hdr(f"pass {p + 1}, group {g} ({slot}): {len(combos)} configs, timing {len(ks)} calls")
            print("  " + "  ".join(f"{kn.label:>12s}" for kn in knobs) + "        ms    rel_err")
            res = []
            for vals in combos:
                env = C.with_knobs(best, knobs, vals)
                r = _evaluate(ks, fns[slot], env, a.reps)
                cur = all(C.knob_value(best, kn) == v for kn, v in zip(knobs, vals))
                cells = "  ".join(f"{str(v):>12s}" for v in vals)
                if isinstance(r, str):
                    print(f"  {cells}      FAIL  {r}", flush=True)
                    continue
                ms, err, fin = r
                ok = fin and err <= a.tol_kernel
                if ok:
                    res.append((ms, vals, env))
                print(f"  {cells}  {ms:8.3f}  {err:9.1e}{'' if ok else '  REJECTED (accuracy)'}"
                      f"{'  <- current' if cur else ''}", flush=True)
            if not res:
                print("  no valid config; keeping the current one")
                continue
            res.sort(key=lambda r: r[0])
            top = res[:3]
            cur_env = best
            if not any(r[2] == cur_env for r in top):
                top.append((None, None, cur_env))  # always re-time the incumbent
            retimed = []
            for i, (_, _, env) in enumerate(top):
                r = _evaluate(ks, fns[slot], env, 3 * a.reps)
                if not isinstance(r, str):
                    retimed.append((r[0], i, env))
            if not retimed:
                print("  re-timing failed for all candidates; keeping the current one")
                continue
            retimed.sort(key=lambda r: (r[0], r[1]))
            inc = next((ms for ms, _, env in retimed if env == cur_env), retimed[0][0])
            win_ms, _, win_env = retimed[0]
            # Only move away from the incumbent for a clear gain: timings jitter by a percent or two.
            if win_env != cur_env and win_ms > inc * (1 - a.min_gain):
                win_ms, win_env = inc, cur_env
            vals = {kn.label: C.knob_value(win_env, kn) for kn in knobs}
            print(f"  -> {g}: {vals}  {inc:.3f} -> {win_ms:.3f} ms (re-timed)")
            log[g] = dict(best=vals, ms=round(win_ms, 4), incumbent_ms=round(inc, 4))
            best = win_env
    tuned_ms = {s: ms_of(s, best, 3 * a.reps) for s in by_slot}
    _hdr(f"sweep finished in {(time.time() - t_start) / 60:.1f} min")
    print(f"  {'slot':6s} {'shipped':>10s} {'start':>10s} {'tuned':>10s}  speedup vs shipped   max rel err")
    for s in by_slot:
        ms, err, _ = tuned_ms[s]
        print(f"  {s:6s} {default_ms[s]:10.3f} {start_ms[s]:10.3f} {ms:10.3f}  x{default_ms[s] / ms:5.2f}"
              f"               {err:.1e}")
    active_tiles = set(C.tile_env_names(lmax))
    changed = {**C.import_time_env(), **{k: v for k, v in best.items() if k in active_tiles and v != dflt.get(k)}}
    out = dict(env=changed, gpu=H.gpu_info(), model=meta["model"], capture=dict(meta, path=a.inputs),
               ms=dict(shipped={s: round(default_ms[s], 4) for s in by_slot},
                       tuned={s: round(tuned_ms[s][0], 4) for s in by_slot}),
               groups=log, created=time.strftime("%Y-%m-%d %H:%M"))
    if changed:
        print("\nvariables that differ from the shipped defaults:")
        for k, v in changed.items():
            print(f"  export {k}={v}")
    else:
        print("\nthe shipped defaults are already the best configuration found")
    path = a.out or f"tuned_{H.gpu_slug()}_{meta['model']}.json"
    from .config_file import write_config
    write_config(path, **out)
    m_flag = f" --model {meta['model']}" if meta["model"] != "mosesaq" else ""
    print(f"\nwrote {path}. Next:\n"
          f"  python -m shepherd.fast_inference.tune check -i {a.inputs} --config {path} --e2e 1\n"
          f"  python -m shepherd.fast_inference.tune bench --config {path}{m_flag} --ref\n"
          f"  export SHEPHERD_FAST_CONFIG={os.path.abspath(path)}   # use it for generation")
    return best


# ---------------------------------------------------------------------------------------------
# End-to-end benchmark
# ---------------------------------------------------------------------------------------------

def _bench_one(model, bs, n_x1, n_x4, steps, charge, seed=0, repeat=2):
    """ms per step (fastest of `repeat` timings), estimated time of a default run, and peak memory."""
    import numpy as np
    import torch
    kw = dict(batch_size=bs, N_x1=n_x1, N_x4=n_x4, num_steps=400, verbose=False)
    if charge is not None:
        kw["charge"] = charge
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model.generate(early_stop_edm=6, **kw)  # warmup and compile
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        best = None
        for _ in range(max(1, repeat)):
            t0 = time.perf_counter()
            model.generate(early_stop_edm=1, **kw)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            model.generate(early_stop_edm=1 + steps, **kw)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            # (t2 - t1) also holds one step and the setup; subtracting the one-step run leaves `steps` steps.
            r = ((t2 - t1) - (t1 - t0)) / steps, t1 - t0
            best = r if best is None or r[0] < best[0] else best
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    per_step, overhead = best
    full = overhead + per_step * 359  # default run: 400-step schedule, early stop at 0.9
    return dict(bs=bs, N_x1=n_x1, N_x4=n_x4, ms_step=round(per_step * 1e3, 2), s_batch=round(full, 1),
                mol_s=round(bs / full, 3), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))


def cmd_bench(a, model=None, lmax=None, impls=None, label=None):
    import torch
    from .. import enable
    from . import harness as H
    torch.set_float32_matmul_precision(a.matmul_precision)
    model_type = a.model or _config_model(getattr(a, "config", None)) or "mosesaq"
    if model is None:
        model = H.load(model_type, a.ckpt)
        lmax = H.model_lmax(model)
        impls = H.parse_impls(a.impl)
    dev = torch.device("cuda", torch.cuda.current_device())
    bss = [int(b) for b in a.bs.split(",") if b.strip()]
    gi = H.gpu_info()
    print(f"{gi['name']} ({gi['sm']}), N_x1={a.n_x1}, N_x4={a.n_x4}, {a.steps} timed steps per point; "
          f"fastest of {a.repeat}; s/batch and mol/s are for the default 360-step run")
    rows = []
    H.ensure_compiled(model)
    _print_config(lmax, dev)
    with H.install(lmax, impls):
        for bs in bss:
            r = _bench_one(model, bs, a.n_x1, a.n_x4, a.steps, a.charge, repeat=a.repeat)
            rows.append(dict(path=label or ("fast+custom" if impls else "fast"), **(r or dict(bs=bs, result="OOM"))))
            print(json.dumps(rows[-1]), flush=True)
    if a.ref:
        # After the fast path, so the reference's large allocations do not inflate the fast path's
        # measured peak memory.
        from .. import disable
        disable(model)
        for bs in bss:
            r = _bench_one(model, bs, a.n_x1, a.n_x4, a.steps, a.charge, repeat=1)
            rows.append(dict(path="reference", **(r or dict(bs=bs, result="OOM"))))
            print(json.dumps(rows[-1]), flush=True)
        enable(model)
    _hdr("summary")
    print(f"  {'path':12s} {'bs':>5s} {'ms/step':>9s} {'s/batch':>8s} {'mol/s':>7s} {'peak GB':>8s}")
    for r in rows:
        if "ms_step" in r:
            print(f"  {r['path']:12s} {r['bs']:5d} {r['ms_step']:9.2f} {r['s_batch']:8.1f} {r['mol_s']:7.3f} "
                  f"{r['peak_gb']:8.2f}")
        else:
            print(f"  {r['path']:12s} {r['bs']:5d}       OOM")
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(dict(gpu=gi["name"], model=model_type, dtype="float32",
                                        matmul_precision=a.matmul_precision, **r)) + "\n")
        print(f"appended to {a.out}")
    return rows


# ---------------------------------------------------------------------------------------------
# Small commands
# ---------------------------------------------------------------------------------------------

def cmd_info(a):
    import torch
    from . import harness as H
    gi = H.gpu_info()
    cc = torch.cuda.get_device_capability()
    print("GPU:   " + ", ".join(f"{k}={v}" for k, v in gi.items()))
    if cc[0] < 8:
        print("       the fast path needs sm_80 or newer (Ampere+); this GPU is not supported")
    print(f"tiles: the shipped tables pick the {'H100 (sm_90)' if cc[0] >= 9 else 'L40S (sm_89)'} "
          "configuration for this GPU")
    if os.environ.get("SHEPHERD_FAST_CONFIG"):
        print(f"config file: SHEPHERD_FAST_CONFIG={os.environ['SHEPHERD_FAST_CONFIG']}")
    dev = torch.device("cuda", torch.cuda.current_device())
    for lmax, what in ((1, "ShEPhERD-2"), (2, "ShEPhERD-2 Max")):
        print()
        _print_config(lmax, dev, f"{what}")


def cmd_capture(a):
    import torch
    from . import harness as H
    torch.set_float32_matmul_precision(a.matmul_precision)
    model_type = a.model or "mosesaq"
    out = a.out or f"tune_inputs_{model_type}_bs{a.bs}.pt"
    model = H.load(model_type, a.ckpt)
    fr = tuple(float(f) for f in a.at.split(","))
    t = time.time()
    calls = H.capture(model, a.bs, a.n_x1, a.n_x4, fr, charge=a.charge, seed=a.seed)
    meta = dict(model=model_type, ckpt=a.ckpt, bs=a.bs, n_x1=a.n_x1, n_x4=a.n_x4, charge=a.charge,
                at=fr, gpu=torch.cuda.get_device_name(), lmax=H.model_lmax(model))
    H.save_capture(out, calls, meta)
    mb = os.path.getsize(out) / 1e6
    print(f"captured {len(calls)} encoder calls at steps {sorted({c['step'] for c in calls})} "
          f"in {time.time() - t:.0f} s -> {out} ({mb:.0f} MB)")
    return out


def cmd_env(a):
    from .config_file import load_env
    for k, v in load_env(a.file).items():
        print(f"export {k}={shlex.quote(v)}")


def cmd_autotune(a):
    """capture (if needed) -> check shipped -> sweep -> check tuned (+ e2e) -> bench."""
    import torch
    from . import config as C
    from . import harness as H
    model_type = a.model or "mosesaq"
    slug = H.gpu_slug()
    a.inputs = a.inputs or f"tune_inputs_{model_type}_bs{a.bs}.pt"
    if not os.path.exists(a.inputs):
        _hdr(f"1/5 capture -> {a.inputs}")
        cap = argparse.Namespace(**vars(a))
        cap.out = a.inputs
        cmd_capture(cap)
        torch.cuda.empty_cache()
    model, lmax, calls, meta, impls = _setup(a)
    a.out = a.out or f"tuned_{slug}_{meta['model']}.json"
    kcalls = H.record_kernel_calls(model, calls, lmax)
    dev = torch.device("cuda", torch.cuda.current_device())
    start_differs = (C.current(lmax, dev) != C.shipped_defaults(lmax, dev)) or bool(C.import_time_env())
    start_label = "starting" if start_differs else "shipped"
    _hdr(f"2/5 accuracy of the {start_label} configuration")
    shipped_ok = cmd_check(a, model, lmax, calls, meta, impls, kcalls)
    _hdr("3/5 tile sweep")
    best = cmd_sweep(a, model, lmax, calls, meta, impls, kcalls)
    _hdr("4/5 accuracy of the tuned configuration")
    a.e2e = a.e2e if a.e2e is not None else 1
    with C.override(best):
        tuned_ok = cmd_check(a, model, lmax, calls, meta, impls, kcalls)
    del kcalls
    torch.cuda.empty_cache()
    if a.bench_bs and a.bench_bs.strip():
        _hdr("5/5 end-to-end speed, shipped vs tuned")
        b = argparse.Namespace(**vars(a))
        b.bs, b.ref, b.out = a.bench_bs, False, None
        b.n_x1, b.n_x4, b.charge = meta["n_x1"], meta["n_x4"], meta.get("charge")
        with C.override(C.shipped_defaults(lmax, dev)):
            ship = cmd_bench(b, model, lmax, impls, "shipped")
        with C.override(best):
            tuned = cmd_bench(b, model, lmax, impls, "tuned")
        for s, t in zip(ship, tuned):
            if "ms_step" in s and "ms_step" in t:
                print(f"  bs={s['bs']}: {s['ms_step']:.2f} -> {t['ms_step']:.2f} ms/step  "
                      f"(x{s['ms_step'] / t['ms_step']:.2f})")
    _hdr("autotune summary")
    print(f"  {start_label + ' config accuracy:':25s} {shipped_ok}")
    print(f"  tuned config accuracy:   {tuned_ok}")
    print(f"  tuned config:            {a.out}")
    print(f"  use it with:             export SHEPHERD_FAST_CONFIG={os.path.abspath(a.out)}")
    return "FAIL" if "FAIL" in (shipped_ok, tuned_ok) else (
        "INCOMPLETE" if "INCOMPLETE" in (shipped_ok, tuned_ok) else "PASS")


# ---------------------------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------------------------

def _parser():
    p = argparse.ArgumentParser(prog="python -m shepherd.fast_inference.tune",
                                description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, inputs=True, cfg=True):
        sp.add_argument("--model", default=None, help="mosesaq (ShEPhERD-2, default) or max (ShEPhERD-2 Max); "
                        "default: the model the inputs were captured with")
        sp.add_argument("--ckpt", default=None, help="local checkpoint instead of the Hugging Face download")
        sp.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"],
                        help="torch.set_float32_matmul_precision for the run (default high = TF32)")
        if inputs:
            sp.add_argument("-i", "--inputs", default=None, help="file written by `capture`")
        if cfg:
            sp.add_argument("--config", action="append", help="tuned JSON (repeatable, later wins)")
            sp.add_argument("--set", action="append", metavar="VAR=VALUE", help="set one SHEPHERD_* variable")
            sp.add_argument("--impl", action="append", metavar="SLOT=FILE.py:FN",
                            help="use your own kernel for a slot (attn or edge); see docs/kernel_tuning.md")
        sp.add_argument("-v", "--verbose", action="store_true")

    def capture_args(sp):
        sp.add_argument("--bs", type=int, default=None,
                        help="batch size to capture at (default 96 for mosesaq, 48 for max, whose fp32 "
                             "reference needs ~20 GB at 96)")
        sp.add_argument("--n-x1", type=int, default=50)
        sp.add_argument("--n-x4", type=int, default=8)
        sp.add_argument("--charge", type=int, default=None, help="net charge (Max model only)")
        sp.add_argument("--at", default="0.3,0.7,0.98", help="fractions of the trajectory to capture")
        sp.add_argument("--seed", type=int, default=0)

    def tol_kernel_arg(sp):
        sp.add_argument("--tol-kernel", type=float, default=1e-3,
                        help="max rel. error of a kernel call vs the shipped kernel (default 1e-3)")

    def check_args(sp):
        tol_kernel_arg(sp)
        sp.add_argument("--tol-ratio", type=float, default=4.0,
                        help="max encoder error as a multiple of the reference's own TF32 error (default 4)")
        sp.add_argument("--tol-abs", type=float, default=2e-3,
                        help="encoder errors below this always pass (default 2e-3)")
        sp.add_argument("--e2e", type=int, nargs="?", const=1, default=None, metavar="N",
                        help="also run N full fast generations and count non-finite samples")
        sp.add_argument("--e2e-bs", type=int, default=None, help="batch size for --e2e (default: capture bs)")

    def sweep_args(sp):
        sp.add_argument("-o", "--out", default=None, help="tuned config to write (default tuned_<gpu>_<model>.json)")
        sp.add_argument("--groups", default=None, help="comma list of knob groups (default: all; see config.SPACES)")
        sp.add_argument("--passes", type=int, default=1, help="coordinate-descent passes over the groups")
        sp.add_argument("--reps", type=int, default=10, help="timed repetitions per config")
        sp.add_argument("--min-gain", type=float, default=0.02,
                        help="leave the current value unless a candidate is this much faster (default 2%%)")

    s = sub.add_parser("info", help="GPU, and the tile configuration in effect")
    s.add_argument("--config", action="append", help="tuned JSON (repeatable, later wins)")
    s.add_argument("--set", action="append", metavar="VAR=VALUE", help="set one SHEPHERD_* variable")
    s = sub.add_parser("capture", help="record encoder inputs from a real generation")
    common(s, inputs=False, cfg=False)
    capture_args(s)
    s.add_argument("-o", "--out", default=None, help="default tune_inputs_<model>_bs<bs>.pt")
    s = sub.add_parser("check", help="accuracy: kernels vs shipped kernels, encoders vs reference")
    common(s)
    check_args(s)
    s = sub.add_parser("profile", help="time per Triton kernel and per encoder on the captured inputs")
    common(s)
    s.add_argument("--reps", type=int, default=10)
    s = sub.add_parser("sweep", help="tune the kernel tiles on the captured inputs")
    common(s)
    tol_kernel_arg(s)
    sweep_args(s)
    s = sub.add_parser("bench", help="end-to-end generation speed and memory")
    common(s, inputs=False)
    s.add_argument("--bs", default="48,96,192", help="comma list of batch sizes")
    s.add_argument("--n-x1", type=int, default=50)
    s.add_argument("--n-x4", type=int, default=8)
    s.add_argument("--charge", type=int, default=None)
    s.add_argument("--steps", type=int, default=20, help="timed denoising steps per point")
    s.add_argument("--repeat", type=int, default=3, help="time each point this often and keep the fastest")
    s.add_argument("--ref", action="store_true", help="also time the reference (non-fast) path")
    s.add_argument("-o", "--out", default=None, help="append JSON lines to this file")
    s = sub.add_parser("env", help="print a tuned config as shell exports")
    s.add_argument("file")
    s = sub.add_parser("autotune", help="capture, check, sweep, re-check and benchmark in one go")
    common(s)
    capture_args(s)
    check_args(s)
    sweep_args(s)
    s.add_argument("--bench-bs", default="96,192", help="batch sizes for the final benchmark ('' to skip)")
    s.add_argument("--steps", type=int, default=20, help="timed denoising steps per benchmark point")
    s.add_argument("--repeat", type=int, default=3, help="time each benchmark point this often, keep the fastest")
    return p


def main(argv=None):
    a = _parser().parse_args(argv)
    if a.cmd == "env":
        return cmd_env(a)
    _apply_env_or_reexec(a)
    import torch
    if not torch.cuda.is_available():
        sys.exit("no CUDA device: the fast-inference kernels need an NVIDIA GPU (sm_80+)")
    if a.cmd in ("capture", "autotune") and a.bs is None:
        a.bs = 48 if a.model in ("max", "zinc") else 96
    if getattr(a, "inputs", "x") is None and a.cmd != "autotune":
        m = a.model or "mosesaq"
        a.inputs = f"tune_inputs_{m}_bs{48 if m in ('max', 'zinc') else 96}.pt"
    ok = dict(info=cmd_info, capture=cmd_capture, check=cmd_check, profile=cmd_profile, sweep=cmd_sweep,
              bench=cmd_bench, autotune=cmd_autotune)[a.cmd](a)
    if a.cmd in ("check", "autotune"):
        sys.exit({"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[ok])


if __name__ == "__main__":
    main()
