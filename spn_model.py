# SPN of the case-study line: two machines feeding an assembly machine, failures and
# repairs by technicians, repair dispatch policies and optional preventive maintenance (PM).
#
# PM takes the "Asm Up" token when it starts and returns it when it ends, so the
# assembly machine is never in "Asm Up" and "Asm PM" at the same time.

import os
import sys
import random
from pathlib import Path
from contextlib import contextmanager

import numpy as np


# Add the PySPN root (folder that contains "components/") to sys.path
def _find_pyspn_root(start: Path) -> Path:
    start = start.resolve()
    for p in [start] + list(start.parents):
        if (p / "components").is_dir():
            return p
    raise RuntimeError(
        "Could not locate pyspn root (folder containing 'components'). "
        "Please ensure spn_model.py is inside the pyspn repo structure."
    )


PYSPN_ROOT = _find_pyspn_root(Path(__file__).resolve())
if str(PYSPN_ROOT) not in sys.path:
    sys.path.insert(0, str(PYSPN_ROOT))


from components.spn import SPN, Place, Transition
from components.spn_simulate import simulate
from components.spn_visualization import draw_spn


@contextmanager
def pushd(path: str):
    old = os.getcwd()
    os.makedirs(path, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def expon_b(mean: float, mode: str) -> float:
    """
    Convert a mean time into the parameter `b` expected by pyspn's expon distribution.
    mode="mean": pass b=mean
    mode="rate": pass b=1/mean

    Use whichever matches your pyspn version.
    """
    mean = float(mean)
    if mean <= 0:
        raise ValueError("Exponential mean must be > 0.")
    if mode == "mean":
        return mean
    if mode == "rate":
        return 1.0 / mean
    raise ValueError("expon_param must be 'mean' or 'rate'")


def set_repair_policy(policy_name: str, d_m1: Transition, d_m2: Transition, d_asm: Transition):
    """
    Adjustable repair policy implemented as weights on immediate dispatch transitions.
    """
    name = policy_name.upper().strip()
    if name == "ASM_FIRST":
        d_asm.set_weight(10.0)
        d_m2.set_weight(2.0)
        d_m1.set_weight(1.0)
    elif name == "M2_FIRST":
        d_asm.set_weight(2.0)
        d_m2.set_weight(10.0)
        d_m1.set_weight(1.0)
    elif name == "FAIR":
        d_asm.set_weight(1.0)
        d_m2.set_weight(1.0)
        d_m1.set_weight(1.0)
    else:
        raise ValueError(f"Unknown repair_policy='{policy_name}'")


def disable_timed_transition_after_horizon(t: Transition, horizon_hours: float):
    """
    Hard-disable a timed transition by pushing its deterministic firing time beyond the horizon.
    """
    t.set_distribution("det", a=float(horizon_hours) + 1.0)


def ensure_pyspn_output_dirs(cwd: Path):
    """
    pyspn_simulate.py may write protocol/event logs to:
      - ../output/protocols/protocol.csv
      - ./output/protocols/protocol.csv
    depending on code path / exception handling.
    Ensure BOTH exist to avoid FileNotFoundError.
    """
    cwd = cwd.resolve()
    # ./output/...
    (cwd / "output" / "protocols").mkdir(parents=True, exist_ok=True)
    (cwd / "output" / "event_logs").mkdir(parents=True, exist_ok=True)
    # ../output/...
    parent = cwd.parent
    (parent / "output" / "protocols").mkdir(parents=True, exist_ok=True)
    (parent / "output" / "event_logs").mkdir(parents=True, exist_ok=True)


def build_spn(cfg: dict):
    """
    Build SPN for 2->1 line.

    Time unit: 1.0 = 1 hour.

    Required cfg keys:
      horizon_hours
      expon_param: "mean" or "rate" (default "mean")

      order_interarrival_mean
      m1_service_mean, m2_service_mean, asm_service_mean

      m1_mttf, m2_mttf, asm_mttf
      m1_mttr, m2_mttr, asm_mttr

      n_tech
      repair_policy: "ASM_FIRST"|"M2_FIRST"|"FAIR"

    Optional keys:
      FAIL_ONLY_WHEN_IDLE (bool) - if True, failures only when machine not busy

      pm_enabled (bool)
      pm_interval_hours
      pm_duration_hours

      callin_enabled (bool)
      callin_delay_hours
      callin_amount (int)
    """
    mode = cfg.get("expon_param", "mean")
    H = float(cfg["horizon_hours"])
    FAIL_ONLY_WHEN_IDLE = bool(cfg.get("FAIL_ONLY_WHEN_IDLE", True))

    spn = SPN()

    # Places: material flow
    p_order = Place("Order", 0)

    p_qA = Place("Queue A", 0)
    p_m1_busy = Place("Machine 1", 0)  # busy capacity marker
    p_A_done = Place("Part A done", 0)

    p_qB = Place("Queue B", 0)
    p_m2_busy = Place("Machine 2", 0)
    p_B_done = Place("Part B done", 0)

    p_asm_busy = Place("Assembly machine", 0)
    p_finished = Place("Finished", 0)

    # Places: reliability states (exclusive Up/Down)
    pM1U = Place("M1 Up", 1)
    pM1D = Place("M1 Down", 0)

    pM2U = Place("M2 Up", 1)
    pM2D = Place("M2 Down", 0)

    pAU = Place("Asm Up", 1)
    pAD = Place("Asm Down", 0)

    # Places: maintenance resource and repair execution
    pTECH = Place("TECH", int(cfg["n_tech"]))

    pM1R = Place("M1 Repairing", 0)
    pM2R = Place("M2 Repairing", 0)
    pAR = Place("Asm Repairing", 0)

    # Places: planned/predictive maintenance (assembly)
    pA_PM_REQ = Place("Asm PM Request", 0)
    pAPM = Place("Asm PM", 0)

    for p in [
        p_order, p_qA, p_m1_busy, p_A_done, p_qB, p_m2_busy, p_B_done, p_asm_busy, p_finished,
        pM1U, pM1D, pM2U, pM2D, pAU, pAD,
        pTECH, pM1R, pM2R, pAR,
        pA_PM_REQ, pAPM
    ]:
        spn.add_place(p)

    # Transitions: arrivals and routing
    t_arrive = Transition("Order arrival", "T")
    t_arrive.set_distribution("expon", a=0.0, b=expon_b(cfg["order_interarrival_mean"], mode))

    t_split = Transition("Split order", "I")
    t_split.set_weight(1.0)

    # Transitions: processing (capacity 1 via busy place + inhibitor on approach)
    t_app_m1 = Transition("Approach Machine 1", "I")
    t_app_m1.set_weight(1.0)

    t_app_m2 = Transition("Approach Machine 2", "I")
    t_app_m2.set_weight(1.0)

    t_srv_m1 = Transition("Service Machine 1", "T")
    t_srv_m1.set_distribution("expon", a=0.0, b=expon_b(cfg["m1_service_mean"], mode))

    t_srv_m2 = Transition("Service Machine 2", "T")
    t_srv_m2.set_distribution("expon", a=0.0, b=expon_b(cfg["m2_service_mean"], mode))

    t_app_asm = Transition("Approach Assembly (needs A and B)", "I")
    t_app_asm.set_weight(1.0)

    t_assemble = Transition("Assemble (A + B)", "T")
    t_assemble.set_distribution("expon", a=0.0, b=expon_b(cfg["asm_service_mean"], mode))

    # Transitions: failures
    f1 = Transition("Fail M1", "T")
    f1.set_distribution("expon", a=0.0, b=expon_b(cfg["m1_mttf"], mode))

    f2 = Transition("Fail M2", "T")
    f2.set_distribution("expon", a=0.0, b=expon_b(cfg["m2_mttf"], mode))

    fa = Transition("Fail Asm", "T")
    fa.set_distribution("expon", a=0.0, b=expon_b(cfg["asm_mttf"], mode))

    # Transitions: dispatch + repair
    d1 = Transition("Dispatch M1", "I")
    d2 = Transition("Dispatch M2", "I")
    da = Transition("Dispatch Asm", "I")

    r1 = Transition("Repair M1", "T")
    r1.set_distribution("expon", a=0.0, b=expon_b(cfg["m1_mttr"], mode))

    r2 = Transition("Repair M2", "T")
    r2.set_distribution("expon", a=0.0, b=expon_b(cfg["m2_mttr"], mode))

    ra = Transition("Repair Asm", "T")
    ra.set_distribution("expon", a=0.0, b=expon_b(cfg["asm_mttr"], mode))

    # Transitions: planned/predictive maintenance (PM)
    pm_due_A = Transition("PM due Asm", "T")
    pm_due_A.set_distribution("det", a=float(cfg.get("pm_interval_hours", 72.0)))

    pm_start_A = Transition("Start PM Asm", "I")
    pm_start_A.set_weight(1.0)

    pm_done_A = Transition("PM done Asm", "T")
    pm_done_A.set_distribution("det", a=float(cfg.get("pm_duration_hours", 1.0)))

    # Transitions: optional call-in tech
    t_callin = Transition("Call-in tech arrives", "T")
    t_callin.set_distribution("det", a=float(cfg.get("callin_delay_hours", 4.0)))

    for t in [
        t_arrive, t_split,
        t_app_m1, t_srv_m1, t_app_m2, t_srv_m2,
        t_app_asm, t_assemble,
        f1, f2, fa,
        d1, d2, da, r1, r2, ra,
        pm_due_A, pm_start_A, pm_done_A,
        t_callin
    ]:
        spn.add_transition(t)

    # Arcs: arrivals and split
    spn.add_output_arc(t_arrive, p_order)

    spn.add_input_arc(p_order, t_split)
    spn.add_output_arc(t_split, p_qA)
    spn.add_output_arc(t_split, p_qB)

    # Arcs: Machine 1
    spn.add_input_arc(p_qA, t_app_m1)
    spn.add_output_arc(t_app_m1, p_m1_busy)
    spn.add_inhibitor_arc(t_app_m1, p_m1_busy)  # capacity 1

    spn.add_input_arc(p_m1_busy, t_srv_m1)
    spn.add_output_arc(t_srv_m1, p_A_done)

    # Arcs: Machine 2
    spn.add_input_arc(p_qB, t_app_m2)
    spn.add_output_arc(t_app_m2, p_m2_busy)
    spn.add_inhibitor_arc(t_app_m2, p_m2_busy)  # capacity 1

    spn.add_input_arc(p_m2_busy, t_srv_m2)
    spn.add_output_arc(t_srv_m2, p_B_done)

    # Arcs: Assembly
    spn.add_input_arc(p_A_done, t_app_asm)
    spn.add_input_arc(p_B_done, t_app_asm)
    spn.add_output_arc(t_app_asm, p_asm_busy)
    spn.add_inhibitor_arc(t_app_asm, p_asm_busy)  # capacity 1

    spn.add_input_arc(p_asm_busy, t_assemble)
    spn.add_output_arc(t_assemble, p_finished)

    # Reliability arcs: Fail (Up -> Down)
    spn.add_input_arc(pM1U, f1)
    spn.add_output_arc(f1, pM1D)

    spn.add_input_arc(pM2U, f2)
    spn.add_output_arc(f2, pM2D)

    spn.add_input_arc(pAU, fa)
    spn.add_output_arc(fa, pAD)

    # Option: fail only when idle (inhibit fail while busy)
    if FAIL_ONLY_WHEN_IDLE:
        spn.add_inhibitor_arc(f1, p_m1_busy)
        spn.add_inhibitor_arc(f2, p_m2_busy)
        spn.add_inhibitor_arc(fa, p_asm_busy)

    # Dispatch arcs: Down + TECH -> Repairing   (consumes Down)
    spn.add_input_arc(pM1D, d1)
    spn.add_input_arc(pTECH, d1)
    spn.add_output_arc(d1, pM1R)

    spn.add_input_arc(pM2D, d2)
    spn.add_input_arc(pTECH, d2)
    spn.add_output_arc(d2, pM2R)

    spn.add_input_arc(pAD, da)
    spn.add_input_arc(pTECH, da)
    spn.add_output_arc(da, pAR)

    # Repair arcs: Repairing -> Up + TECH released
    spn.add_input_arc(pM1R, r1)
    spn.add_output_arc(r1, pM1U)
    spn.add_output_arc(r1, pTECH)

    spn.add_input_arc(pM2R, r2)
    spn.add_output_arc(r2, pM2U)
    spn.add_output_arc(r2, pTECH)

    spn.add_input_arc(pAR, ra)
    spn.add_output_arc(ra, pAU)
    spn.add_output_arc(ra, pTECH)

    # Planned/predictive maintenance arcs (consumes Asm Up)
    spn.add_output_arc(pm_due_A, pA_PM_REQ)

    # Start PM: request + Asm Up + TECH -> Asm PM
    spn.add_input_arc(pA_PM_REQ, pm_start_A)
    spn.add_input_arc(pAU, pm_start_A)       # takes Asm Up
    spn.add_input_arc(pTECH, pm_start_A)     # seize technician
    spn.add_output_arc(pm_start_A, pAPM)

    # Do not start PM mid-job
    spn.add_inhibitor_arc(pm_start_A, p_asm_busy)

    # PM done: Asm PM -> Asm Up + TECH release
    spn.add_input_arc(pAPM, pm_done_A)
    spn.add_output_arc(pm_done_A, pAU)
    spn.add_output_arc(pm_done_A, pTECH)

    # Call-in tech arcs: adds TECH tokens after delay
    callin_amount = int(cfg.get("callin_amount", 1))
    if callin_amount <= 0:
        callin_amount = 1
    spn.add_output_arc(t_callin, pTECH, multiplicity=callin_amount)

    # Blocking: no processing while down, in repair or in PM
    # M1 processing blocked if down or repairing
    spn.add_inhibitor_arc(t_srv_m1, pM1D)
    spn.add_inhibitor_arc(t_srv_m1, pM1R)

    # M2 processing blocked if down or repairing
    spn.add_inhibitor_arc(t_srv_m2, pM2D)
    spn.add_inhibitor_arc(t_srv_m2, pM2R)

    # Assembly blocked if down or repairing or PM
    spn.add_inhibitor_arc(t_app_asm, pAD)
    spn.add_inhibitor_arc(t_assemble, pAD)

    spn.add_inhibitor_arc(t_app_asm, pAR)
    spn.add_inhibitor_arc(t_assemble, pAR)

    spn.add_inhibitor_arc(t_app_asm, pAPM)
    spn.add_inhibitor_arc(t_assemble, pAPM)

    # Set the policy through weights and switches; the net stays the same
    set_repair_policy(cfg["repair_policy"], d1, d2, da)

    if not cfg.get("pm_enabled", False):
        disable_timed_transition_after_horizon(pm_due_A, H)

    if not cfg.get("callin_enabled", False):
        disable_timed_transition_after_horizon(t_callin, H)

    handles = {
        "places": {
            "TECH": pTECH,
            "Asm Up": pAU,
            "Asm Down": pAD,
            "Asm Repairing": pAR,
            "Asm PM": pAPM,
            "Asm PM Request": pA_PM_REQ,
        },
        "dispatch": {"M1": d1, "M2": d2, "ASM": da},
        "pm_due_A": pm_due_A,
        "pm_start_A": pm_start_A,
        "pm_done_A": pm_done_A,
        "callin": t_callin,
    }
    return spn, handles


def run_simulation(
    cfg: dict,
    out_dir: str,
    seed: int | None = None,
    verbosity: int = 0,
    protocol: bool = True,
    event_log: bool = True,
):
    """
    Runs one replication and writes protocol/event logs to pyspn's output folders.
    This function changes cwd to out_dir to isolate each replication and creates
    the required output directories to avoid FileNotFoundError in pyspn_simulate.py.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    spn, handles = build_spn(cfg)

    out_path = Path(out_dir)
    os.makedirs(out_path, exist_ok=True)

    with pushd(str(out_path)):
        ensure_pyspn_output_dirs(Path.cwd())
        simulate(
            spn,
            max_time=float(cfg["horizon_hours"]),
            verbosity=verbosity,
            protocol=protocol,
            event_log=event_log,
        )

    return spn, handles


def draw_structure(cfg: dict, rankdir: str = "LR", show: bool = True):
    """
    Draws the SPN graph.
    """
    spn, _ = build_spn(cfg)
    draw_spn(spn, show=show, rankdir=rankdir)
    return spn
