#!/usr/bin/env python3
"""Write the input of every PoF results run (plan: .claude/specs/2026-12-06-results-runs.md) to
pof/inputs/inputs.pof_<case>: a base input followed by the run's own keys (ParmParse takes the
last definition), and the queue in order to pof/runs.txt. Entry temperatures come from
theory/entry_temperature.py. Mirror-symmetric runs use the half domain x >= 0, slip wall at x = 0.

    cd incflo/cryo_3d/pof && ../../../.venv/bin/python make_inputs.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUP = HERE.parent
REPO = CUP.parents[1]
sys.path.insert(0, str(REPO / "theory"))
import entry_temperature as entry                                       # noqa: E402

BASE = HERE / "inputs.pof_base_cup"
R_GOLD, FACE_GOLD = 1.525, 0.019                                        # measured grid: radius, face y [mm]
STOP = 30.0                                                             # [ms] sets 2 and 3: run 0-15 ms, then restart
PLOT_VARS = "velx vely velz magvel vort temperature cell_type p thermal_conductivity cryo_vfrac"


def t_entry_const(body, U):
    return round(float(entry.disk(body, U, 145.0, 1.0, 3, verbose=False)[1][0]), 1)


def t_entry_measured():
    t, T = entry.disk("gold", None, 145.0, 1.0, 13, verbose=False)
    return {"incflo.cryo_temp_entry_time": " ".join("%.3f" % x for x in t),
            "incflo.cryo_temp_entry_value": " ".join("%.2f" % x for x in T)}


HALF = {"geometry.prob_lo": "0.0 -28.0 -10.0", "amr.n_cell": "56 112 20", "xlo.type": '"sw"'}
L8 = {"amr.max_level": "8", "amr.ref_ratio": "2 2 2 2 2 2 2 2", "amr.max_grid_size": "32 32 32 32 64 64 64 64 64",
      "amr.blocking_factor": "4 8 8 8 8 8 8 8 8", "amr.n_error_buf": "2 2 2 2 2 2 2 2 2",
      "incflo.temperr": "155. 155. 155. 120. 120. 1.e9 1.e9 1.e9", "incflo.gradtemperr": "20. 20. 10. 10. 5. 5. 5. 5.",
      "incflo.gradspeederr": "0.9 0.9 0.5 0.5 0.5 1.e9 1.e9 1.e9"}
SAMPLES = {"incflo.cryo_sample_place": '"@REPO@/data/samples/cells.samples_spheroids3"'}
SAMPLES_HALF = {"incflo.cryo_sample_place": '"@REPO@/data/samples/cells.samples_spheroids3_half"'}
GOLD_MAP = {"incflo.cryo_grid_file": '"@REPO@/data/grids/grid_Au_carbon_realAu300QuantifoilR14_v260930.hmap"'}


def layer(t_um=10):
    return {"incflo.cryo_sample_layer": "1", "incflo.cryo_sample_layer_thickness": "%g" % (t_um / 1000)}


def step_stop(U, depth=7.0):
    """Constant speed U [m/s] down to `depth` [mm], then at rest."""
    return {"incflo.cryo_plunge_protocol": "sim_inputs", "incflo.cryo_plunge_vel": "%g 0.0" % -U,
            "incflo.cryo_plunge_time": "0.0 %g" % (depth / U)}


def profile(segments):
    """Piecewise-constant speed: [(v [m/s, < 0 down], duration [ms]), ...], then at rest."""
    t, ts, vs = 0.0, [], []
    for v, d in segments:
        ts.append(t); vs.append(v); t += d
    ts.append(t); vs.append(0.0)
    return {"incflo.cryo_plunge_protocol": "sim_inputs", "incflo.cryo_plunge_vel": " ".join("%g" % v for v in vs),
            "incflo.cryo_plunge_time": " ".join("%g" % x for x in ts)}


CASES = []                                                              # (name, base, keys, note)
DROP = {}                                                               # name -> keys of the base to comment out


def case(name, keys, note, base=BASE, drop=()):
    CASES.append((name, base, keys, note))
    if drop:
        DROP[name] = set(drop)


def set2_keys(stop):
    return {"stop_time": "%g" % stop, "incflo.cryo_geometry": "6", **GOLD_MAP, "incflo.cryo_plunge_protocol": "sample_experiment",
            **SAMPLES, **t_entry_measured()}


def on_grid(motion, T_entry, stop=STOP):
    """Set 2's setup: measured gold grid, the 113 samples at x > 0 mirrored by the half domain; `motion` is the plunge."""
    return {"stop_time": "%g" % stop, "incflo.cryo_geometry": "6", **GOLD_MAP, **motion,
            "incflo.cryo_temp_entry": "%g" % T_entry, **SAMPLES_HALF, **HALF}


# ---- checks before production -------------------------------------------------------
for L, extra, stop in (("L6", {"amr.max_level": "6"}, 1.0), ("L7", {}, 1.0), ("L8", L8, 1.0)):
    case(f"check_res_{L}", {**set2_keys(stop), **extra, "incflo.print_dt_terms": "1"},
         f"resolution check: set 2 at max_level {L[1]}, 0-{stop:g} ms; prints the dt terms")
case("check_forcing_L8", {"stop_time": "0.5", "incflo.godunov_include_diff_in_forcing": "false",
                          "incflo.cryo_grid_file": '"@REPO@/data/grids/grid_Au_carbon_realAu300QuantifoilR14_v260930.hmap"',
                          "incflo.cryo_sample_place": '"@REPO@/data/samples/cells.samples_mixed3"'},
     "Godunov forcing test: the L8 case that blew down under the pin (prod_run_cup_L8), with the diffusion "
     "term left out of the predictor forcing; stable to 0.5 ms supports the hypothesis",
     base=CUP / "inputs.cryo_prod_run_cup_L8")
for half in (False, True):
    case("check_symmetry_" + ("half" if half else "full"),
         {"stop_time": "0.5", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(), **step_stop(1.0),
          "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", 1.0), **(HALF if half else {})},
         "half vs full domain in the cup (EB): set 3 gold at 1 m/s, 0-0.5 ms")

disk_keys = {k: v for k, v in set2_keys(1.0).items() if k != "incflo.cryo_grid_file"}
for L, extra in (("L6", {"amr.max_level": "6"}), ("L7", {})):
    case(f"check_disk_{L}", {**disk_keys, "incflo.cryo_geometry": "7", **extra},
         f"resolution check without the mesh: check_res_{L} on a solid gold disk of the grid's thickness (geometry 7)")
    case(f"check_thick_{L}", {**disk_keys, "incflo.cryo_geometry": "8", **extra},
         f"check_disk_{L} with the disk 4x thicker (geometry 8, 87.2 um): does the gap depend on the cells across the gold?")
    case(f"check_pin_{L}", {**set2_keys(1.0), **extra, "incflo.cryo_temp_top_bc": "pin"},
         f"check_res_{L} with the pin top BC: the Godunov reference for check_mol_{L}")
    case(f"check_mol_{L}", {**set2_keys(1.0), **extra, "incflo.cryo_temp_top_bc": "pin", "incflo.advection_type": '"MOL"'},
         f"check_pin_{L} with MOL instead of Godunov (MOL needs the pin top BC)")

case("check_facek", {"stop_time": "2.0", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(), **step_stop(1.0),
                     "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", 1.0), **HALF,
                     "incflo.geometry": '"all_regular"', "incflo.eb_level0_only": "false", "amr.plot_per_exact": "0.5"},
     "face-averaged k: set 3 gold at 1 m/s, 0-2 ms, half domain without the cup, with arithmetic and "
     "harmonic face k (incflo.scalar_face_average); check_face_k.sh runs both")

# ---- set 1: TC benchmark, the big paper's inputs + volume fractions -------------------
SET1 = {"incflo.cryo_vfrac": "1", "incflo.cryo_vfrac_nsub": "8", "incflo.temp_iface_smooth_iters": "0",
        "incflo.godunov_include_diff_in_forcing": "false", "amr.plotVariables": PLOT_VARS,
        "incflo.cryo_entry_whole_bead": "1"}                         # bead above the surface as one lumped body (Yue, 2026-12-16)
D_EFF = 0.075   # effective junction size of the 25 um-wire beads [mm] (size test 2026-12-16; TC2 SEM: wire crossing + end balls)
for n, stop in ((1, None), (2, None), (3, None)):
    case(f"set1_tc{n}", dict(SET1), f"set 1: inputs.cryo_tc{n}_cup with volume fractions and the whole-bead entry",
         base=CUP / f"inputs.cryo_tc{n}_cup")
case("set1_tc2_d075", {**SET1, "incflo.cryo_tc_bead_diameter": "%.3f" % D_EFF},
     f"set 1: inputs.cryo_tc2_cup with the effective {D_EFF * 1000:.0f} um bead", base=CUP / "inputs.cryo_tc2_cup")
case("check_tc1_L7", {**CASES[-4][2], "amr.max_level": "7"},
     "set1_tc1 at max_level 7 instead of 8: is the 55 um bead converged at L8?", base=CUP / "inputs.cryo_tc1_cup")

# ---- set 1, 2023 data: the ~100 um bead (thesis TC1) in Simon's LE cup at four speeds ----------------
# Contact temperature, bath (end of the record) and the motor speed after contact: results/pof/tc2023.py.
sys.path.insert(0, str(REPO / "results" / "pof"))
import tc2023                                                           # noqa: E402
LE_CUP = {"geometry.prob_lo": "-28.0 -28.0 -10.0", "geometry.prob_hi": "28.0 28.0 0.0", "amr.n_cell": "112 112 20",
          "cylinder.radius": "25.4", "amr.blocking_factor": "4 8 8 8 8 8 8 8 8"}
for code, d_bead in [(c, d) for d in (tc2023.BEAD_D, D_EFF) for c in tc2023.SPEEDS]:
    s = tc2023.summary(code)
    case(f"set1_2023_{code}" + ("" if d_bead == tc2023.BEAD_D else f"_d{d_bead * 1000:03.0f}"),
         {"stop_time": "%g" % s["t_stop"], **SET1, **LE_CUP, "incflo.cryo_geometry": "11",
          "incflo.cryo_tc_bead_diameter": "%.3f" % d_bead, "incflo.cryo_plunge_protocol": "sim_inputs",
          "incflo.cryo_plunge_vel": " ".join("%.4f" % -v for v in s["v"]),
          "incflo.cryo_plunge_time": " ".join("%g" % t for t in s["starts"]),
          "incflo.cryo_temp_entry": "%.1f" % s["T_entry"], "incflo.cryo_temp_eth": "%.1f" % s["T_bath"]},
         f"set 1, 2023: {d_bead * 1000:.0f} um bead in Simon's LE cup, {code} ({s['v_contact']:.2f} m/s at contact), "
         f"enters at {s['T_entry']:.1f} K (mean of {s['n']} trials), bath {s['T_bath']:.1f} K, measured motor speed",
         base=CUP / "inputs.cryo_tc2_cup", drop=("incflo.cryo_tc_contact_time",))

# ---- set 2: spheroids on the gold grid --------------------------------------------------
case("set2_gold_spheroids", on_grid(step_stop(1.0), t_entry_const("gold", 1.0)),
     "set 2: 113 semi-spheroids (A, B, C) at x > 0 on the measured gold grid, mirrored by the half domain (226 in all), "
     "1 m/s to 7 mm, then at rest (as set 3)")

# ---- set 3: set 2 at other speeds (set 2 is the 1 m/s point) and with varying speed --------
for U in (0.5, 2.0, 3.0, 4.0, 5.0):
    case(f"set3_gold_U{int(round(U * 100)):03d}", on_grid(step_stop(U), t_entry_const("gold", U)),
         f"set 3: set 2 at {U:g} m/s to 7 mm, then at rest")
VARY = {"speedup": ([(-0.5, 7.0), (-2.0, 1.75)], 0.5, "0.5 m/s to 3.5 mm, then 2 m/s to 7 mm"),
        "slowdown": ([(-2.0, 1.75), (-0.5, 7.0)], 2.0, "2 m/s to 3.5 mm, then 0.5 m/s to 7 mm"),
        "reversal": ([(-1.0, 7.0), (1.0, 2.0), (-1.0, 2.0)], 1.0, "1 m/s to 7 mm, up 2 mm, down 2 mm"),
        "oscillation": ([(-1.0, 6.0)] + [(1.0, 1.0), (-1.0, 1.0)] * 3, 1.0, "1 m/s to 6 mm, then three 1 mm strokes up and down")}
for name, (segs, U_in, what) in VARY.items():
    case(f"set3_gold_{name}", on_grid(profile(segs), t_entry_const("gold", U_in)),
         f"set 3, varying speed: set 2 with {what}")

# ---- set 4: set 2 plus one design, 10 ms windows ---------------------------------------------
BASE4 = on_grid(step_stop(1.0), t_entry_const("gold", 1.0), stop=10.0)
C_TOP = 0.020                                                           # tallest samples (C) above the face [mm]
for d, gap in ((1, 0.085), (2, 0.085), (4, 0.085), (2, 0.025), (2, 0.200)):
    zs = [-d * (m - 0.5) for m in range(1, 20) if d * (m - 0.5) < 7.0]
    y_bar = FACE_GOLD + C_TOP + gap + 0.075                             # bar center: face, C top, gap, half bar
    keys = {**BASE4, "amr.plot_per_exact": "0.05", "incflo.cryo_n_solids": str(len(zs))}
    for i, z in enumerate(zs):
        keys.update({f"incflo.cryo_solid_{i}_shape": "bar", f"incflo.cryo_solid_{i}_attach": "lab",
                     f"incflo.cryo_solid_{i}_material": "-7", f"incflo.cryo_solid_{i}_center": "0.0 %.4f %g" % (y_bar, z),
                     f"incflo.cryo_solid_{i}_half": "1.7 0.075 0.075"})
    case(f"set4_wiper_d{d}" + ("" if gap == 0.085 else f"_g{gap * 1000:03.0f}"), keys,
         f"set 4 wipers: lab bars every {d} mm (tau = {d} ms at 1 m/s), {gap * 1000:.0f} um over the tallest samples (C)")
for n, duty, tag in ((12, 0.5, "n12"), (24, 0.5, "n24"), (48, 0.5, "n48"), (24, 0.25, "n24_short"), (24, 0.75, "n24_long")):
    pitch = 2 * 3.141592653589793 * R_GOLD / n * 1000
    case(f"set4_serr_{tag}",
         {**BASE4, "incflo.cryo_n_solids": "1", "incflo.cryo_solid_0_shape": "serration",
          "incflo.cryo_solid_0_serr_radius": "%g" % R_GOLD, "incflo.cryo_solid_0_serr_zc": "%g" % R_GOLD,
          "incflo.cryo_solid_0_serr_depth": "0.1", "incflo.cryo_solid_0_serr_nteeth": str(n),
          "incflo.cryo_solid_0_serr_duty": "%g" % duty, "incflo.cryo_solid_0_serr_phase": "%g" % (duty / 2)},
         f"set 4 serrated: {n} teeth over the circle, tooth {duty * pitch:.0f} um and notch {(1 - duty) * pitch:.0f} um "
         f"along the edge, 100 um deep, on the leading arc, a tooth centered on the bottom point (mirror-symmetric)")
BACK_GOLD = -0.0027                                                     # measured grid: back face y [mm]
VANE_H = 0.200                                                          # [mm], above the back face's thermal BL
for tag, ang, what in (("a00", 0, "along the plunge"),
                       ("out22", -22.5, "22.5 deg, downstream end outward"), ("in22", 22.5, "22.5 deg, downstream end inward"),
                       ("out45", -45, "45 deg, downstream end outward"), ("in45", 45, "45 deg, downstream end inward")):
    zs = (0.5, 1.0, 1.5, 2.0, 2.5)
    keys = {**BASE4, "incflo.cryo_n_solids": str(len(zs))}
    for i, z in enumerate(zs):
        keys.update({f"incflo.cryo_solid_{i}_shape": "vane", f"incflo.cryo_solid_{i}_material": "-7",
                     f"incflo.cryo_solid_{i}_center": "0.6 %.4f %g" % (BACK_GOLD - VANE_H / 2, z),
                     f"incflo.cryo_solid_{i}_half": "0.025 %g 0.25" % (VANE_H / 2), f"incflo.cryo_solid_{i}_angle": "%g" % ang})
    case(f"set4_backvane_{tag}", keys,
         f"set 4 back vanes: 5 PTFE vanes (mirror) on the back face at x = 0.6 mm, {VANE_H * 1000:.0f} um tall, "
         f"0.5 mm long, {what}")
# lengths 0.25 and 1.0 mm follow at the angle that cools best (Yue, 2026-12-16)


def write():
    out = HERE / "inputs"
    out.mkdir(exist_ok=True)
    order = []
    for name, base, keys, note in CASES:
        keys = {**keys, "incflo.cryo_temp_stats_file": f"temperature_stats_{name}.dat"}
        btext = "".join(f"# dropped by make_inputs.py: {l}" if l.split("=")[0].strip() in DROP.get(name, ()) else l
                        for l in base.read_text().splitlines(keepends=True))
        text = (f"# PoF run {name}: {note}\n# Generated by pof/make_inputs.py from {base.name}; do not edit, regenerate.\n\n"
                + btext + f"\n#.......................................#\n# {name}\n#.......................................#\n"
                + "".join(f"{k} = {v}\n" for k, v in keys.items()))
        (out / f"inputs.pof_{name}").write_text(text)
        order.append(f"{name:28s} # {note}")
    (HERE / "runs.txt").write_text("# Queue of the PoF results runs, in order (run_pof_queue.sh reads the first column)\n"
                                   + "\n".join(order) + "\n")
    print(f"wrote {len(CASES)} inputs to {out} and runs.txt")


if __name__ == "__main__":
    write()
