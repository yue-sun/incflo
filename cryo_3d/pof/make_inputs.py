#!/usr/bin/env python3
"""Write the input of every PoF results run (plan: .claude/specs/2026-12-06-results-runs.md) to
pof/inputs/inputs.pof_<case>: a base input followed by the run's own keys (ParmParse takes the
last definition), and the queue in order to pof/runs.txt. Entry temperatures come from
theory/entry_temperature.py. Mirror-symmetric runs use the half domain x >= 0, slip wall at x = 0.

    cd incflo/cryo_3d/pof && ../../../.venv/bin/python make_inputs.py
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUP = HERE.parent
REPO = CUP.parents[1]
sys.path.insert(0, str(REPO / "theory"))
import entry_temperature as entry                                       # noqa: E402

BASE = HERE / "inputs.pof_base_cup"
R_GOLD, FACE_GOLD = 1.525, 0.019                                        # measured grid: radius, face y [mm]
GEOM = {"gold": 6, "sapphire": 4, "diamond": 5}
STOP = {"gold": 30.0, "sapphire": 60.0, "diamond": 60.0}               # [ms], until the layer is cold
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


def case(name, keys, note, base=BASE):
    CASES.append((name, base, keys, note))


def set2_keys(stop):
    return {"stop_time": "%g" % stop, "incflo.cryo_geometry": "6", **GOLD_MAP, "incflo.cryo_plunge_protocol": "sample_experiment",
            **SAMPLES, **t_entry_measured()}


# ---- checks before production -------------------------------------------------------
for L, extra, stop in (("L6", {"amr.max_level": "6"}, 2.0), ("L7", {}, 2.0), ("L8", L8, 1.0)):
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

case("check_facek", {"stop_time": "2.0", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(), **step_stop(1.0),
                     "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", 1.0), **HALF,
                     "incflo.geometry": '"all_regular"', "incflo.eb_level0_only": "false", "amr.plot_per_exact": "0.5"},
     "face-averaged k: set 3 gold at 1 m/s, 0-2 ms, half domain without the cup, with the box build (harmonic) "
     "and the EB build (arithmetic); check_face_k.sh runs both")

# ---- set 1: TC benchmark, the big paper's inputs + volume fractions -------------------
for n, stop in ((1, None), (2, None), (3, None)):
    case(f"set1_tc{n}", {"incflo.cryo_vfrac": "1", "incflo.cryo_vfrac_nsub": "8", "incflo.temp_iface_smooth_iters": "0",
                         "amr.plotVariables": PLOT_VARS},
         f"set 1: inputs.cryo_tc{n}_cup unchanged, with volume fractions", base=CUP / f"inputs.cryo_tc{n}_cup")

# ---- set 2: spheroids on the gold grid --------------------------------------------------
case("set2_gold_spheroids", set2_keys(30.0), "set 2: 240 semi-spheroids (A, B, C) on the measured gold grid, measured plunge")

# ---- set 3: 10 um water layer, half domain -----------------------------------------------
for body in ("gold", "sapphire", "diamond"):
    for U in (1.0, 0.5, 2.0):
        case(f"set3_{body}_U{int(round(U * 100)):03d}",
             {"stop_time": "%g" % STOP[body], "incflo.cryo_geometry": str(GEOM[body]), **(GOLD_MAP if body == "gold" else {}),
              **layer(), **step_stop(U),
              "incflo.cryo_temp_entry": "%g" % t_entry_const(body, U), **HALF},
             f"set 3: {body}, 10 um layer, {U} m/s to 7 mm, then at rest")
for t_um in (20, 40):
    case(f"set3_gold_U100_t{t_um:03d}",
         {"stop_time": "30", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(t_um), **step_stop(1.0),
          "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", 1.0), **HALF},
         f"set 3: gold, {t_um} um layer, 1 m/s to 7 mm")
VARY = {"speedup": ([(-0.5, 7.0), (-2.0, 1.75)], 0.5, "0.5 m/s to 3.5 mm, then 2 m/s to 7 mm"),
        "slowdown": ([(-2.0, 1.75), (-0.5, 7.0)], 2.0, "2 m/s to 3.5 mm, then 0.5 m/s to 7 mm"),
        "reversal": ([(-1.0, 7.0), (1.0, 2.0), (-1.0, 2.0)], 1.0, "1 m/s to 7 mm, up 2 mm, down 2 mm"),
        "oscillation": ([(-1.0, 6.0)] + [(1.0, 1.0), (-1.0, 1.0)] * 3, 1.0, "1 m/s to 6 mm, then three 1 mm strokes up and down")}
for name, (segs, U_in, what) in VARY.items():
    case(f"set3_gold_{name}", {"stop_time": "30", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(), **profile(segs),
                               "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", U_in), **HALF},
         f"set 3, varying speed: {what}")

# ---- set 4: designs on the gold grid, 10 ms windows ----------------------------------------
BASE4 = {"stop_time": "10", "incflo.cryo_geometry": "6", **GOLD_MAP, **layer(), **step_stop(1.0),
         "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", 1.0)}
Y_BAR = FACE_GOLD + 0.010 + 0.095 + 0.075                               # face, layer, ~95 um gap, half bar
for d in (1, 2, 4):
    zs = [-d * (m - 0.5) for m in range(1, 20) if d * (m - 0.5) < 7.0]
    keys = {**BASE4, **HALF, "amr.plot_per_exact": "0.05", "incflo.cryo_n_solids": str(len(zs))}
    for i, z in enumerate(zs):
        keys.update({f"incflo.cryo_solid_{i}_shape": "bar", f"incflo.cryo_solid_{i}_attach": "lab",
                     f"incflo.cryo_solid_{i}_material": "-7", f"incflo.cryo_solid_{i}_center": "0.0 %.4f %g" % (Y_BAR, z),
                     f"incflo.cryo_solid_{i}_half": "1.7 0.075 0.075"})
    case(f"set4_wiper_d{d}", keys, f"set 4 wipers: lab bars every {d} mm (tau = {d} ms at 1 m/s), ~95 um over the layer")
for depth in (0.10, 0.25):
    case(f"set4_serr_{int(round(depth * 100)):03d}",
         {**BASE4, "incflo.cryo_n_solids": "1", "incflo.cryo_solid_0_shape": "serration",
          "incflo.cryo_solid_0_serr_radius": "%g" % R_GOLD, "incflo.cryo_solid_0_serr_zc": "%g" % R_GOLD,
          "incflo.cryo_solid_0_serr_depth": "%g" % depth, "incflo.cryo_solid_0_serr_nteeth": "24",
          "incflo.cryo_solid_0_serr_duty": "0.5"},
         f"set 4 serrated: 24 notches {depth * 1000:.0f} um deep on the leading arc; full domain (the teeth are not mirror-symmetric)")
for ang in (30, 45, 60, 90):
    case(f"set4_vane_a{ang}",
         {**BASE4, **HALF, "incflo.cryo_n_solids": "1", "incflo.cryo_solid_0_shape": "vane",
          "incflo.cryo_solid_0_material": "-7", "incflo.cryo_solid_0_center": "0.6 %.4f 0.3" % (FACE_GOLD + 0.010 + 0.05 + 0.05),
          "incflo.cryo_solid_0_half": "0.025 0.05 0.25", "incflo.cryo_solid_0_angle": str(ang)},
         f"set 4 turbulator, PROVISIONAL until our own design: a vane pair (mirror) at {ang} deg, over the lower face")
for ang in (20, 45):
    a = math.radians(ang)
    case(f"set4_oblique_a{ang}",
         {**BASE4, "incflo.cryo_plunge_angle": str(ang), "incflo.cryo_disk_init_x": "%.3f" % (-3.5 * math.tan(a)),
          "incflo.cryo_plunge_vel": "-1.0 0.0", "incflo.cryo_plunge_time": "0.0 %.4f" % (7.0 / math.cos(a)),
          "incflo.cryo_temp_entry": "%g" % t_entry_const("gold", math.cos(a))},
         f"set 4 oblique plunge: {ang} deg in the grid plane, 1 m/s along the axis to 7 mm deep; full domain")


def write():
    out = HERE / "inputs"
    out.mkdir(exist_ok=True)
    order = []
    for name, base, keys, note in CASES:
        keys = {**keys, "incflo.cryo_temp_stats_file": f"temperature_stats_{name}.dat"}
        text = (f"# PoF run {name}: {note}\n# Generated by pof/make_inputs.py from {base.name}; do not edit, regenerate.\n\n"
                + base.read_text() + f"\n#.......................................#\n# {name}\n#.......................................#\n"
                + "".join(f"{k} = {v}\n" for k, v in keys.items()))
        (out / f"inputs.pof_{name}").write_text(text)
        order.append(f"{name:28s} # {note}")
    (HERE / "runs.txt").write_text("# Queue of the PoF results runs, in order (run_pof_queue.sh reads the first column)\n"
                                   + "\n".join(order) + "\n")
    print(f"wrote {len(CASES)} inputs to {out} and runs.txt")


if __name__ == "__main__":
    write()
