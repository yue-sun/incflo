
#ifndef CRYO_
#define CRYO_

// This header is included in incflo.H.
// These functions are members of incflo class.

///////////////////////////////////////////////////////////////////////////
//
// Set geometry
//
///////////////////////////////////////////////////////////////////////////

// Debug sphere
amrex::Real rdebug = amrex::Real(0.5); // debug sphere radius: 0.5mm

// The disk-family geometries (gold EM grid / sapphire / diamond: radius,
// thickness, mesh dimensions) live in the cryo_grid::grids table inside
// cryo_grid.H — the single source of truth shared with cryo_sample.cpp.

// Sample
amrex::Real wsam = amrex::Real(0.01); // sample width: 10um


// Where the plunging kinematics come from. Required input key
// incflo.cryo_plunge_protocol; there is deliberately no default, so a run must
// state which protocol it uses (the TC geometries used to take the measured
// trajectory silently, while cryo_plunge_vel sat in the input file doing
// nothing). Applies to every cryo geometry.
//   sim_inputs    : piecewise-constant cryo_plunge_vel over cryo_plunge_time
//   tc_experiment     : the measured thermocouple-benchmark trajectory in
//                       cryo_tc_experiment (deep plunge, for the TC beads)
//   sample_experiment : the measured sample-plunge trajectory in
//                       cryo_sample_experiment (for the grids)
enum class PlungeProtocol { sim_inputs, tc_experiment, sample_experiment };
PlungeProtocol m_cryo_plunge_protocol = PlungeProtocol::sim_inputs;  // placeholder only: cryo_read_plunge_protocol() aborts unless the key is set

// Wiper/obstacle primitives. The POD definition lives in cryo_stamp.H so the
// per-cell stamper can be a device function; m_cryo_solids_d is the device
// mirror uploaded once by cryo_read_solids.
int m_cryo_n_solids = 0;
amrex::Vector<cryo_stamp::Solid> m_cryo_solids;
amrex::Gpu::DeviceVector<cryo_stamp::Solid> m_cryo_solids_d;

// Discrete biological samples (see cryo_sample.{H,cpp})
#include <cryo_sample.H>

// Measured EM grid (from_map rows of the cryo_grid table, e.g. geometry 6):
// height map read from incflo.cryo_grid_file and uploaded once by
// cryo_read_grid (cryo_grid.cpp). m_cryo_grid_map holds the map header and
// the device pointers into m_cryo_grid_hmap_d (the y_bottom plane, then y_top).
std::string m_cryo_grid_file;
cryo_grid::GridMap m_cryo_grid_map;
amrex::Gpu::DeviceVector<short> m_cryo_grid_hmap_d;

// cryo_update runs an extended __device__ lambda, which CUDA does not allow
// inside a private or protected member function, so the cryo entry points are
// public. The data members above stay private.
public:

void cryo_read_solids();

// Read and upload the height map when cryo_geometry is a from_map row
// (cryo_grid.cpp); a no-op for every other geometry.
void cryo_read_grid();

// The cryo_grid table row for `geometry`, with a from_map row's radius,
// face_y and map filled in from the loaded height map. False if the
// geometry is not a disk.
bool cryo_grid_geom(int geometry, cryo_grid::GridGeom& grid) const;

// Velocity and displacement along the plunger axis (vertical unless
// incflo.cryo_plunge_angle); cryo_disk_params projects them onto z and x.
void cryo_plunge_state(amrex::Real time,
                       amrex::Real &velz_plunge,
                       amrex::Real &plunge_disp) const;

///////////////////////////////////////////////////////////////////////////
//
// Helper functions
//
///////////////////////////////////////////////////////////////////////////

void cryo_init();

void cryo_update(amrex::Real time = amrex::Real(-1.0));

// incflo.cryo_vfrac: the volume fractions of solid and water in every cell of
// level lev, from the stamp at `time` (LevelData::cryo_vfrac). Called by
// cryo_update, which skips a level already at `time`, and with force = true
// wherever a level is made.
void cryo_update_vfrac(int lev, amrex::Real time, bool force = false);

// Host-side packing for the device stampers in cryo_stamp.H: resolve the
// geometry preset (disk-table row, its z offset) and the time-only kinematics
// once per update, so the per-cell path touches no incflo member.
cryo_stamp::DiskParams cryo_disk_params(amrex::Real velz_plunge,
                                        amrex::Real plunge_disp) const;

// Parse + validate incflo.cryo_plunge_protocol (and, for sim_inputs, the
// cryo_plunge_vel / cryo_plunge_time table it needs).
void cryo_read_plunge_protocol();

// Entry temperature at `time`: the constant incflo.cryo_temp_entry, or the
// table cryo_temp_entry_time / _value, linear between points and held beyond.
[[nodiscard]] amrex::Real cryo_temp_entry_at (amrex::Real time) const;
// Heat flow [sim units] from the bead's part above the surface, at T_above, into the bead cells of the top layer
// (finest level, Dirichlet at the surface face), their count and their mean temperature
void cryo_bead_top_flux (amrex::Real T_above, amrex::Real& Q, amrex::Real& n, amrex::Real& T_mean) const;

// incflo.cryo_temp_top_bc = dirichlet: T_entry on zhi above solid columns
[[nodiscard]] bool cryo_temp_top_dirichlet () const noexcept { return m_sim_cryo && m_cryo_temp_top_dirichlet; }
std::unique_ptr<amrex::iMultiFab> make_cryo_temperature_BC_MF (int lev);
amrex::Vector<amrex::MultiFab> make_cryo_temperature_robinBC_MFs (int lev);
void cryo_set_temperature_top_ghost (int lev, amrex::MultiFab& temperature);

private:   // restore the access level incflo.H had before including this header

#endif
