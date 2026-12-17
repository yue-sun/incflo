#include <incflo.H>
#include <cryo_tc_experiment.H>
#include <cryo_sample_experiment.H>
#include <cryo_grid.H>
#include <cryo_mix.H>

#include <algorithm>
#include <limits>

using namespace amrex;

#ifdef INCFLO_SIM_CRYO

void incflo::cryo_update(Real time)
{
    BL_PROFILE("incflo::cryo_update");

    if (!m_sim_cryo)
    {
        return;
    }

    if (time < Real(0.0))
    {
        time = m_cur_time;
    }

#if (AMREX_SPACEDIM == 2)
    amrex::Abort("cryo_update: not implemented in 2D");

#elif (AMREX_SPACEDIM == 3)

    // Time-only kinematics and scalar inputs, evaluated ONCE here instead of
    // per cell: cryo_plunge_state either walks the sim_inputs table or runs two
    // 21-segment spline searches for tc_experiment, and depends on `time` alone. Everything the per-cell path needs is then POD
    // (cryo_stamp::DiskParams / SampleData + a device pointer for the solids),
    // so the kernel below never dereferences `this`.
    Real velz_plunge, plunge_disp;
    cryo_plunge_state(time, velz_plunge, plunge_disp);

    cryo_stamp::DiskParams const disk = cryo_disk_params(velz_plunge, plunge_disp);
    cryo_stamp::SampleData const samples = cryo_sample_data(m_cryo_geometry, disk.plunge_disp, disk.xoff);
    cryo_stamp::Solid const* solids_p = m_cryo_solids_d.dataPtr();
    int const n_solids = m_cryo_n_solids;
    Real const temp_entry = cryo_temp_entry_at(time);
    m_cryo_temp_entry_now = temp_entry;   // the BCs and ghost fills until the next stamp
    Real const temp_wire = (m_cryo_wire_temp_entry >= Real(0.0)) ? m_cryo_wire_temp_entry : temp_entry;
    Real temp_bead = temp_entry;
    if (m_cryo_entry_whole_bead)
    {
        // Part of the bead above the surface (z > 0): a spherical cap of height h
        Real const R = disk.bead_radius;
        Real const h = amrex::max(Real(0.0), amrex::min(Real(2.0) * R, Real(2.0) * R + disk.plunge_disp));
        Real const V_above = Real(M_PI) * h * h * (Real(3.0) * R - h) / Real(3.0);
        if (m_cryo_above_T < Real(0.0)) { m_cryo_above_T = temp_entry; m_cryo_above_time = time; }
        Real const dt_above = time - m_cryo_above_time;
        if (dt_above > Real(0.0) && V_above > Real(1.e-6) * R * R * R)
        {
            Real Q = Real(0.0), n = Real(0.0), T_top = Real(0.0);
            cryo_bead_top_flux(m_cryo_above_T, Q, n, T_top);
            if (n > Real(0.0))
            {
                Real const vhc = cryo_props::rho_mat(-2) * cryo_mix::cp_mat(-2, m_cryo_above_T, Real(1.0));
                Real const T_new = m_cryo_above_T - Q * dt_above / (vhc * V_above);
                // explicit step: never past the wetted top layer it relaxes toward
                m_cryo_above_T = (Q > Real(0.0)) ? amrex::max(T_new, amrex::min(m_cryo_above_T, T_top)) : T_new;
            }
            amrex::Print() << "cryo_bead_above time " << time << " volume " << V_above << " temperature "
                           << m_cryo_above_T << "\n";
        }
        if (time > m_cryo_above_time) { m_cryo_above_time = time; }
        temp_bead = m_cryo_above_T;
    }
    m_cryo_bead_entry_now = temp_bead;
    bool const temp_top_pin = !m_cryo_temp_top_dirichlet;

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        auto &ld = *m_leveldata[lev];
        //  Box const& domain = geom[lev].Domain();
        auto const &dx = geom[lev].CellSizeArray();
        auto const &problo = geom[lev].ProbLoArray();
        auto const &probhi = geom[lev].ProbHiArray();

        for (MFIter mfi(ld.density, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box const &bx = mfi.tilebox();
            Array4<Real> const &vel = ld.velocity.array(mfi);
            Array4<int> const &cell_type = ld.cell_type.array(mfi);
            Array4<Real> const &temperature = ld.temperature.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            // lab coordinates (+ 0 for a domain centered in x, y, top at z = 0)
                            Real x = (i + 0.5) * dx[0] - 0.5 * (probhi[0] - problo[0]) + 0.5 * (problo[0] + probhi[0]);
                            Real y = (j + 0.5) * dx[1] - 0.5 * (probhi[1] - problo[1]) + 0.5 * (problo[1] + probhi[1]);
                            Real z = (k + 0.5) * dx[2] - (probhi[2] - problo[2]) + probhi[2];

                            int &cell_type_ijk = cell_type(i, j, k);
                            Real &velx = vel(i, j, k, 0);
                            Real &vely = vel(i, j, k, 1);
                            Real &velz = vel(i, j, k, 2);
                            Real &temperature_ijk = temperature(i, j, k);
                            int const cell_type_old = cell_type_ijk;

                            // Set geometry and velocity
                            cryo_stamp::set_geom_velocity(x, y, z, velx, vely, velz,
                                                          cell_type_ijk, disk);
                            // Additive wiper/obstacle primitives
                            if (n_solids > 0)
                            {
                                cryo_stamp::apply_solids(x, y, z, velx, vely, velz,
                                                         cell_type_ijk, solids_p, n_solids,
                                                         time, disk.velz_plunge,
                                                         disk.plunge_disp,
                                                         disk.velx_plunge, disk.xoff);
                            }
                            // Discrete biological samples on the disk face
                            if (samples.host_valid)
                            {
                                cryo_stamp::apply_samples(x, y, z, velx, vely, velz,
                                                          cell_type_ijk, disk.velz_plunge,
                                                          disk.velx_plunge,
                                                          samples);
                            }
                            // Set thermal properties (no-op hook) and the top
                            // temperature B.C.
                            cryo_stamp::set_thermal(x, y, z, cell_type_ijk, time);
                            if (temp_top_pin)
                            {
                                cryo_stamp::set_temp_top_bc(z, temperature_ijk, cell_type_ijk,
                                                            dx, probhi, temp_entry);
                            }
                            // Solid entering through the top face this step arrives at T_entry
                            else if (z >= probhi[2] - dx[2] && cell_type_old == -1 && cell_type_ijk != -1)
                            {
                                temperature_ijk = (cell_type_ijk == -8) ? temp_wire
                                                : (cell_type_ijk == -2) ? temp_bead : temp_entry;
                            }
                        });
        }
    }

    // Covered cells take the finer average, so only keep the finest level's pin
    if (m_use_temperature && temp_top_pin)
    {
        for (int lev = finest_level - 1; lev >= 0; --lev)
        {
#ifdef AMREX_USE_EB
            amrex::EB_average_down(m_leveldata[lev + 1]->temperature, m_leveldata[lev]->temperature,
                                   0, 1, refRatio(lev));
#else
            amrex::average_down(m_leveldata[lev + 1]->temperature, m_leveldata[lev]->temperature,
                                0, 1, refRatio(lev));
#endif
        }
    }

    if (m_cryo_vfrac)
    {
        for (int lev = 0; lev <= finest_level; ++lev) { cryo_update_vfrac(lev, time); }
    }

    if (m_use_temperature && m_cryo_ethane_boil_clamp)
    {
        Real const t_sat = cryo_props::T_sat_ethane;
        bool const vfrac = m_cryo_vfrac;
        for (int lev = 0; lev <= finest_level; ++lev)
        {
            auto &ld = *m_leveldata[lev];
            for (MFIter mfi(ld.temperature, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box const &bx = mfi.tilebox();
                Array4<Real> const &T = ld.temperature.array(mfi);
                Array4<int const> const &ct = ld.cell_type.const_array(mfi);
                if (vfrac) {
                    Array4<Real const> const &vf = ld.cryo_vfrac.const_array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        if (ct(i,j,k) == -1 && vf(i,j,k,0) + vf(i,j,k,1) <= Real(0.0) && T(i,j,k) > t_sat) {
                            T(i,j,k) = t_sat;
                        }
                    });
                } else {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        if (ct(i,j,k) == -1 && T(i,j,k) > t_sat) { T(i,j,k) = t_sat; }
                    });
                }
            }
        }
        for (int lev = finest_level - 1; lev >= 0; --lev)
        {
#ifdef AMREX_USE_EB
            amrex::EB_average_down(m_leveldata[lev + 1]->temperature, m_leveldata[lev]->temperature,
                                   0, 1, refRatio(lev));
#else
            amrex::average_down(m_leveldata[lev + 1]->temperature, m_leveldata[lev]->temperature,
                                0, 1, refRatio(lev));
#endif
        }
    }
#endif
}

// A cell whose 26 neighbors all have its material (by the stamp at their
// centers) is that material only; every other cell is sub-sampled with nsub^3
// points of the same stamp. The neighbors are stamped too, on a one-cell halo
// around each box, so no ghost cells are needed.
void incflo::cryo_update_vfrac(int lev, Real time, bool force)
{
    BL_PROFILE("incflo::cryo_update_vfrac");

    if (!m_sim_cryo || !m_cryo_vfrac) { return; }

    // The start-of-step stamp repeats the previous step's end time.
    if (static_cast<int>(m_cryo_vfrac_time.size()) <= lev) {
        m_cryo_vfrac_time.resize(lev + 1, std::numeric_limits<Real>::lowest());
    }
    if (!force && m_cryo_vfrac_time[lev] == time) { return; }
    m_cryo_vfrac_time[lev] = time;

#if (AMREX_SPACEDIM == 3)
    Real velz_plunge, plunge_disp;
    cryo_plunge_state(time, velz_plunge, plunge_disp);

    cryo_stamp::DiskParams const disk = cryo_disk_params(velz_plunge, plunge_disp);
    cryo_stamp::SampleData const samples = cryo_sample_data(m_cryo_geometry, disk.plunge_disp, disk.xoff);
    cryo_stamp::Solid const* solids_p = m_cryo_solids_d.dataPtr();
    int const n_solids = m_cryo_n_solids;
    int const nsub = m_cryo_vfrac_nsub;
    Real const inv_nsub3 = Real(1.0) / Real(nsub * nsub * nsub);

    auto const& dx = geom[lev].CellSizeArray();
    auto const& problo = geom[lev].ProbLoArray();
    auto const& probhi = geom[lev].ProbHiArray();

    MultiFab& vf = m_leveldata[lev]->cryo_vfrac;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(vf); mfi.isValid(); ++mfi)   // whole boxes, so the halo is small
    {
        Box const bx = mfi.validbox();
        Box const gbx = amrex::grow(bx, 1);
        IArrayBox ct_fab(gbx, 1, The_Async_Arena());
        Array4<int> const ct = ct_fab.array();
        Array4<Real> const v = vf.array(mfi);

        // cell centers as in cryo_update
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real const x = (i + 0.5) * dx[0] - 0.5 * (probhi[0] - problo[0]) + 0.5 * (problo[0] + probhi[0]);
            Real const y = (j + 0.5) * dx[1] - 0.5 * (probhi[1] - problo[1]) + 0.5 * (problo[1] + probhi[1]);
            Real const z = (k + 0.5) * dx[2] - (probhi[2] - problo[2]) + probhi[2];
            ct(i,j,k) = cryo_stamp::stamp_type(x, y, z, disk, solids_p, n_solids, time, samples);
        });

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int const c = ct(i,j,k);
            bool cut = false;
            for (int kk = -1; kk <= 1; ++kk) {
                for (int jj = -1; jj <= 1; ++jj) {
                    for (int ii = -1; ii <= 1; ++ii) {
                        if (ct(i+ii, j+jj, k+kk) != c) { cut = true; }
                    }
                }
            }

            if (!cut)
            {
                v(i,j,k,0) = (c <= -2) ? Real(1.0) : Real(0.0);
                v(i,j,k,1) = (c >= 0) ? Real(1.0) : Real(0.0);
                v(i,j,k,2) = (c <= -2) ? Real(c) : Real(-1.0);
                return;
            }

            Real const x = (i + 0.5) * dx[0] - 0.5 * (probhi[0] - problo[0]) + 0.5 * (problo[0] + probhi[0]);
            Real const y = (j + 0.5) * dx[1] - 0.5 * (probhi[1] - problo[1]) + 0.5 * (problo[1] + probhi[1]);
            Real const z = (k + 0.5) * dx[2] - (probhi[2] - problo[2]) + probhi[2];
            int n_s = 0, n_w = 0, ct_s = -1;
            for (int c3 = 0; c3 < nsub; ++c3) {
                Real const zs = z + dx[2] * ((c3 + Real(0.5)) / nsub - Real(0.5));
                for (int b = 0; b < nsub; ++b) {
                    Real const ys = y + dx[1] * ((b + Real(0.5)) / nsub - Real(0.5));
                    for (int a = 0; a < nsub; ++a) {
                        Real const xs = x + dx[0] * ((a + Real(0.5)) / nsub - Real(0.5));
                        int const t = cryo_stamp::stamp_type(xs, ys, zs, disk, solids_p,
                                                             n_solids, time, samples);
                        if (t >= 0) {
                            ++n_w;
                        } else if (t <= -2) {
                            ++n_s;
                            if (ct_s == -1) { ct_s = t; }
                        }
                    }
                }
            }
            v(i,j,k,0) = Real(n_s) * inv_nsub3;
            v(i,j,k,1) = Real(n_w) * inv_nsub3;
            v(i,j,k,2) = Real(ct_s);
        });
    }
#else
    amrex::ignore_unused(lev, time);
#endif
}

Real incflo::cryo_temp_entry_at (Real time) const
{
    auto const& tt = m_cryo_temp_entry_time;
    auto const& vv = m_cryo_temp_entry_value;
    int const n = static_cast<int>(tt.size());
    if (n == 0) { return m_cryo_temp_entry; }
    if (time <= tt[0]) { return vv[0]; }
    if (time >= tt[n-1]) { return vv[n-1]; }
    int const i = static_cast<int>(std::upper_bound(tt.begin(), tt.end(), time) - tt.begin()) - 1;
    Real const w = (time - tt[i]) / (tt[i+1] - tt[i]);
    return vv[i] + w * (vv[i+1] - vv[i]);
}

std::unique_ptr<iMultiFab> incflo::make_cryo_temperature_BC_MF (int lev)
{
    // nghost_state() ghosts: HydroBC::getBC returns int_dir where the stencil reaches past the BC array
    auto BC_MF = std::make_unique<iMultiFab>(grids[lev], dmap[lev], 1, nghost_state());
    *BC_MF = 0;
    Box const& domain = geom[lev].Domain();
    int const ktop = domain.bigEnd(2);
    BCRec const* const bcr = m_bcrec_temperature_d.data();
    iMultiFab const& ct_mf = m_leveldata[lev]->cell_type;

    for (MFIter mfi(*BC_MF); mfi.isValid(); ++mfi)
    {
        Box const gbx = mfi.growntilebox();
        Array4<int> const& bc = BC_MF->array(mfi);
        Array4<int const> const& ct = ct_mf.const_array(mfi);
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            Box const blo = gbx & adjCellLo(domain, dir);
            Box const bhi = gbx & adjCellHi(domain, dir);
            if (blo.ok()) {
                ParallelFor(blo, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    bc(i,j,k) = bcr[0].lo(dir);
                });
            }
            if (bhi.ok()) {
                ParallelFor(bhi, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    bc(i,j,k) = bcr[0].hi(dir);
                    if (dir == 2 && ct.contains(i,j,ktop) && ct(i,j,ktop) != -1) { bc(i,j,k) = BCType::ext_dir; }
                });
            }
        }
    }
    return BC_MF;
}

Vector<MultiFab> incflo::make_cryo_temperature_robinBC_MFs (int lev)
{
    // a T + b dT/dn = f on zhi: Dirichlet T_entry above solid, zero flux above ethane
    Vector<MultiFab> robin(3);
    for (auto& mf : robin) { mf.define(grids[lev], dmap[lev], 1, 1); }
    robin[0].setVal(0.0);
    robin[1].setVal(1.0);
    robin[2].setVal(0.0);

    Box const top = adjCellHi(geom[lev].Domain(), 2);
    int const ktop = geom[lev].Domain().bigEnd(2);
    Real const temp_entry = m_cryo_temp_entry_now;
    Real const temp_wire = (m_cryo_wire_temp_entry >= Real(0.0)) ? m_cryo_wire_temp_entry : temp_entry;
    Real const temp_bead = (m_cryo_bead_entry_now >= Real(0.0)) ? m_cryo_bead_entry_now : temp_entry;
    iMultiFab const& ct_mf = m_leveldata[lev]->cell_type;

    for (MFIter mfi(robin[0]); mfi.isValid(); ++mfi)
    {
        Box const bx = amrex::grow(mfi.validbox(), 1) & top;
        if (!bx.ok()) { continue; }
        Array4<Real> const& a = robin[0].array(mfi);
        Array4<Real> const& b = robin[1].array(mfi);
        Array4<Real> const& f = robin[2].array(mfi);
        Array4<int const> const& ct = ct_mf.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (ct.contains(i,j,ktop) && ct(i,j,ktop) != -1) {
                a(i,j,k) = Real(1.0);
                b(i,j,k) = Real(0.0);
                f(i,j,k) = (ct(i,j,ktop) == -8) ? temp_wire : (ct(i,j,ktop) == -2) ? temp_bead : temp_entry;
            }
        });
    }
    return robin;
}

void incflo::cryo_bead_top_flux (Real T_above, Real& Q, Real& n, Real& T_mean) const
{
    // The bead sits on the finest level (incflo.tag_cell_type); its cells in the top layer touch the surface face,
    // where the diffusion solve holds the temperature of the part above (Dirichlet): flux k (T_above - T) / (dx/2)
    int const lev = finest_level;
    auto const& ld = *m_leveldata[lev];
    int const ktop = geom[lev].Domain().bigEnd(2);
    Real const dx = geom[lev].CellSize(0);
    Real const area_over_half = Real(2.0) * dx;                 // dx^2 / (dx / 2)
    Real const k_default = m_mu_T;
    Q = amrex::ReduceSum(ld.temperature, ld.cell_type, 0,
        [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const& T, Array4<int const> const& ct) -> Real
        {
            Real q = Real(0.0);
            amrex::Loop(bx, [=, &q] (int i, int j, int k) noexcept {
                if (k == ktop && ct(i,j,k) == -2) {
                    q += cryo_mix::k_mat(-2, T(i,j,k), k_default) * (T_above - T(i,j,k)) * area_over_half;
                }
            });
            return q;
        });
    T_mean = amrex::ReduceSum(ld.temperature, ld.cell_type, 0,
        [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const& T, Array4<int const> const& ct) -> Real
        {
            Real s = Real(0.0);
            amrex::Loop(bx, [=, &s] (int i, int j, int k) noexcept { if (k == ktop && ct(i,j,k) == -2) { s += T(i,j,k); } });
            return s;
        });
    n = amrex::ReduceSum(ld.temperature, ld.cell_type, 0,
        [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const&, Array4<int const> const& ct) -> Real
        {
            Real c = Real(0.0);
            amrex::Loop(bx, [=, &c] (int i, int j, int k) noexcept { if (k == ktop && ct(i,j,k) == -2) { c += Real(1.0); } });
            return c;
        });
    ParallelDescriptor::ReduceRealSum(Q);
    ParallelDescriptor::ReduceRealSum(T_mean);
    ParallelDescriptor::ReduceRealSum(n);
    if (n > Real(0.0)) { T_mean /= n; }
}

void incflo::cryo_set_temperature_top_ghost (int lev, MultiFab& temperature)
{
    iMultiFab const& ct_mf = m_leveldata[lev]->cell_type;
    if (!amrex::isMFIterSafe(temperature, ct_mf)) { return; }  // regrid fills into a new BoxArray

    int const ktop = geom[lev].Domain().bigEnd(2);
    Real const temp_entry = m_cryo_temp_entry_now;
    Real const temp_wire = (m_cryo_wire_temp_entry >= Real(0.0)) ? m_cryo_wire_temp_entry : temp_entry;
    Real const temp_bead = (m_cryo_bead_entry_now >= Real(0.0)) ? m_cryo_bead_entry_now : temp_entry;

    for (MFIter mfi(temperature); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.fabbox();
        bx.setSmall(2, ktop + 1);
        if (!bx.ok()) { continue; }
        Array4<Real> const& T = temperature.array(mfi);
        Array4<int const> const& ct = ct_mf.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (ct.contains(i,j,ktop) && ct(i,j,ktop) != -1) {
                T(i,j,k) = (ct(i,j,ktop) == -8) ? temp_wire : (ct(i,j,ktop) == -2) ? temp_bead : temp_entry;
            }
        });
    }
}

void incflo::cryo_read_plunge_protocol()
{
    ParmParse pp("incflo");

    // Required: no default. A cryo run must say where its kinematics come from
    // (before this key existed, geometries 10/11/12 silently used the measured
    // trajectory while cryo_plunge_vel sat in the input file doing nothing).
    std::string protocol;
    if (!pp.query("cryo_plunge_protocol", protocol))
    {
        amrex::Abort("incflo.cryo_plunge_protocol is required for a cryo run: "
                     "set it to 'sim_inputs' (piecewise-constant cryo_plunge_vel "
                     "over cryo_plunge_time), 'tc_experiment' (the measured "
                     "thermocouple-benchmark trajectory in cryo_tc_experiment.cpp) "
                     "or 'sample_experiment' (the measured sample-plunge trajectory "
                     "in cryo_sample_experiment.cpp)");
    }

    if (protocol == "sim_inputs")      { m_cryo_plunge_protocol = PlungeProtocol::sim_inputs; }
    else if (protocol == "tc_experiment") { m_cryo_plunge_protocol = PlungeProtocol::tc_experiment; }
    else if (protocol == "sample_experiment") { m_cryo_plunge_protocol = PlungeProtocol::sample_experiment; }
    else
    {
        amrex::Abort("incflo.cryo_plunge_protocol = '" + protocol +
                     "' is not recognized; use 'sim_inputs', 'tc_experiment' or 'sample_experiment'");
    }

    pp.query("cryo_tc_contact_time", m_cryo_tc_contact_time);
    if (m_cryo_tc_contact_time < Real(0.0))
    {
        amrex::Abort("incflo.cryo_tc_contact_time must be >= 0");
    }
    if (m_cryo_tc_contact_time > Real(0.0) && m_cryo_plunge_protocol != PlungeProtocol::tc_experiment)
    {
        amrex::Abort("incflo.cryo_tc_contact_time is set, but cryo_plunge_protocol is not tc_experiment");
    }

    if (m_cryo_plunge_protocol == PlungeProtocol::sim_inputs)
    {
        int const n_plunge_vel = pp.countval("cryo_plunge_vel");
        int const n_plunge_time = pp.countval("cryo_plunge_time");
        m_cryo_plunge_vel.resize(n_plunge_vel);
        m_cryo_plunge_time.resize(n_plunge_time);
        pp.queryarr("cryo_plunge_vel", m_cryo_plunge_vel);
        pp.queryarr("cryo_plunge_time", m_cryo_plunge_time);

        // These used to fall back to a silent -1.0 mm/ms; with the protocol
        // stated explicitly, an unusable table is an error instead.
        if (n_plunge_vel == 0 || n_plunge_time == 0)
        {
            amrex::Abort("cryo_plunge_protocol = sim_inputs needs both "
                         "cryo_plunge_vel and cryo_plunge_time");
        }
        if (n_plunge_vel != n_plunge_time)
        {
            amrex::Abort("cryo_plunge_vel and cryo_plunge_time must have the same number of entries");
        }
    }
}

void incflo::cryo_plunge_state(Real time, Real &velz_plunge, Real &plunge_disp) const
{
    // The single evaluation point for the plunging kinematics, whichever
    // protocol is in use. Sign convention (shared by every consumer):
    // velz_plunge < 0 and plunge_disp < 0 mean descending, i.e. -z.
    // Both are functions of `time` alone, which is what makes restarts work.
    if (m_cryo_plunge_protocol == PlungeProtocol::tc_experiment)
    {
        // Measured linear-motor trajectory. The speed and position splines are
        // independent fits, so velz_plunge is not exactly d(plunge_disp)/dt
        // (~0.4% over the first interval); that is how geometries 10/11/12 have
        // always been driven and is well inside the off-stamp error the
        // projection already absorbs. cryo_tc uses speed > 0 / depth > 0 for
        // descending, hence the sign flips.
        // Sim t = 0 is liquid contact, cryo_tc_contact_time after the spline's
        // t = 0 (the motor's 230 mm crossing); depth is measured from contact.
        Real const t_contact = m_cryo_tc_contact_time;
        cryo_tc::ThermocoupleMotion const motion = cryo_tc::evaluate_motion(time + t_contact);
        velz_plunge = -motion.speed;
        plunge_disp = -(motion.depth - cryo_tc::evaluate_motion(t_contact).depth);
        return;
    }

    if (m_cryo_plunge_protocol == PlungeProtocol::sample_experiment)
    {
        // Measured sample-plunge trajectory. Here the speed spline is the exact
        // derivative of the position spline, so velz_plunge = d(plunge_disp)/dt.
        cryo_sample_exp::SampleMotion const motion = cryo_sample_exp::evaluate_motion(time);
        velz_plunge = -motion.speed;
        plunge_disp = -motion.depth;
        return;
    }

    // sim_inputs: piecewise-constant velocity from the input file, integrated
    // to a displacement. cryo_read_plunge_protocol has already checked that the
    // two arrays are present and the same length.
    {
        int const nintervals = static_cast<int>(m_cryo_plunge_vel.size());
        velz_plunge = m_cryo_plunge_vel[0];
        plunge_disp = Real(0.0);

        if (time > m_cryo_plunge_time[0])
        {
            for (int n = 0; n < nintervals - 1; ++n)
            {
                Real const t0 = m_cryo_plunge_time[n];
                Real const t1 = m_cryo_plunge_time[n + 1];

                if (time < t1)
                {
                    velz_plunge = m_cryo_plunge_vel[n];
                    plunge_disp += m_cryo_plunge_vel[n] * (time - t0);
                    break;
                }

                plunge_disp += m_cryo_plunge_vel[n] * (t1 - t0);
                velz_plunge = m_cryo_plunge_vel[n + 1];
            }

            if (time >= m_cryo_plunge_time[nintervals - 1])
            {
                plunge_disp += m_cryo_plunge_vel[nintervals - 1] *
                               (time - m_cryo_plunge_time[nintervals - 1]);
                velz_plunge = m_cryo_plunge_vel[nintervals - 1];
            }
        }
    }
}

// Resolve the geometry preset once per update: the disk-table row (if this
// geometry is a disk), its centre z for this time, and the time-only kinematics.
// The result is POD and is what the device stamper reads instead of members.
cryo_stamp::DiskParams incflo::cryo_disk_params (Real velz_plunge, Real plunge_disp) const
{
    cryo_stamp::DiskParams p;
    p.geometry = m_cryo_geometry;
    p.sample_layer = m_cryo_sample_layer ? 1 : 0;
    p.sample_layer_thickness = m_cryo_sample_layer_thickness;
    // The protocol moves the plunger along its axis, tilted by cryo_plunge_angle
    // from the vertical toward +x in the disk plane.
    if (m_cryo_plunge_angle == Real(0.0)) {
        p.velz_plunge = velz_plunge;
        p.plunge_disp = plunge_disp;
        p.xoff = m_cryo_disk_init_x;
    } else {
        p.velz_plunge = velz_plunge * m_cryo_plunge_cos;
        p.plunge_disp = plunge_disp * m_cryo_plunge_cos;
        p.velx_plunge = -velz_plunge * m_cryo_plunge_sin;
        p.xoff = m_cryo_disk_init_x - plunge_disp * m_cryo_plunge_sin;
    }

    if (m_cryo_geometry == 10 || m_cryo_geometry == 11 || m_cryo_geometry == 12)
    {
        // Bead diameter presets: 10: 60 um, 11: 85 um, 12: 420 um
        p.bead_radius = (m_cryo_tc_bead_diameter > Real(0.0)) ? Real(0.5) * m_cryo_tc_bead_diameter
                      : (m_cryo_geometry == 10) ? Real(0.03)
                      : (m_cryo_geometry == 11) ? Real(0.0425)
                                                : Real(0.21);
    }

    p.is_disk = cryo_grid_geom(m_cryo_geometry, p.grid);
    if (p.is_disk)
    {
        Real const init_z = (m_cryo_disk_init_z >= Real(0.0)) ? m_cryo_disk_init_z
                                                             : p.grid.radius;
        p.zoff = init_z + p.plunge_disp;
    }
    return p;
}

void incflo::cryo_read_solids()
{
    ParmParse pp("incflo");
    pp.query("cryo_n_solids", m_cryo_n_solids);
    m_cryo_solids.resize(m_cryo_n_solids);

    for (int n = 0; n < m_cryo_n_solids; ++n)
    {
        auto &s = m_cryo_solids[n];
        std::string const pre = "cryo_solid_" + std::to_string(n) + "_";

        std::string shape = "bar";
        pp.query((pre + "shape").c_str(), shape);
        if (shape == "bar") { s.shape = 0; }
        else if (shape == "vane") { s.shape = 1; }
        else if (shape == "serration") { s.shape = 2; }
        else if (shape == "ring") { s.shape = 3; }
        else if (shape == "gear_rim") { s.shape = 4; }
        else { amrex::Abort(pre + "shape must be bar, vane, serration, ring, or gear_rim"); }

        std::string attach = "plunger";
        pp.query((pre + "attach").c_str(), attach);
        if (attach == "plunger") { s.attach = 0; }
        else if (attach == "lab") { s.attach = 1; }
        else { amrex::Abort(pre + "attach must be plunger or lab"); }
        if ((s.shape == 2 || s.shape == 4) && s.attach != 0)
        {
            amrex::Abort(pre + "serration and gear_rim must be attach = plunger (they co-move with the disk)");
        }

        pp.query((pre + "material").c_str(), s.material);
        if (s.material > -2 || s.material < -8)
        {
            amrex::Abort(pre + "material must be a solid cell_type (-2..-8; -8 = thermocouple wire)");
        }

        Vector<Real> v3;
        pp.queryarr((pre + "center").c_str(), v3);
        if (v3.size() == 3) { s.cx = v3[0]; s.cy = v3[1]; s.cz = v3[2]; }
        v3.clear();
        pp.queryarr((pre + "half").c_str(), v3);
        if (v3.size() == 3) { s.hx = v3[0]; s.hy = v3[1]; s.hz = v3[2]; }

        Real angle_deg = Real(0.0);
        pp.query((pre + "angle").c_str(), angle_deg);
        s.angle = angle_deg * Real(M_PI / 180.0);
        // Cache the rotation: `angle` is a parse-time constant, so computing
        // cos/sin per cell (as the stamper used to) is pure waste.
        s.cos_angle = std::cos(s.angle);
        s.sin_angle = std::sin(s.angle);

        pp.query((pre + "osc_axis").c_str(), s.osc_axis);
        pp.query((pre + "osc_amp").c_str(), s.osc_amp);
        pp.query((pre + "osc_freq").c_str(), s.osc_freq);
        pp.query((pre + "osc_phase").c_str(), s.osc_phase);
        if (s.osc_axis != -1 && s.osc_axis != 0 && s.osc_axis != 2)
        {
            amrex::Abort(pre + "osc_axis must be -1 (none), 0 (x), or 2 (z)");
        }

        pp.query((pre + "serr_radius").c_str(), s.serr_R);
        pp.query((pre + "serr_zc").c_str(), s.serr_zc);
        pp.query((pre + "serr_depth").c_str(), s.serr_depth);
        pp.query((pre + "serr_nteeth").c_str(), s.serr_nteeth);
        pp.query((pre + "serr_duty").c_str(), s.serr_duty);
        pp.query((pre + "serr_phase").c_str(), s.serr_phase);

        v3.clear();
        pp.queryarr((pre + "ring_r").c_str(), v3);
        if (v3.size() == 2) { s.ring_r0 = v3[0]; s.ring_r1 = v3[1]; }

        // gear_rim parameters
        pp.query((pre + "rim_r_inner").c_str(), s.rim_r_inner);
        pp.query((pre + "rim_r_outer").c_str(), s.rim_r_outer);
        pp.query((pre + "rim_zc").c_str(), s.rim_zc);
        pp.query((pre + "rim_base_hy").c_str(), s.rim_base_hy);
        pp.query((pre + "rim_tooth_h").c_str(), s.rim_tooth_h);
        pp.query((pre + "rim_nteeth").c_str(), s.rim_nteeth);
        pp.query((pre + "rim_duty").c_str(), s.rim_duty);

        if ((s.shape == 0 || s.shape == 1) &&
            (s.hx <= Real(0.0) || s.hy <= Real(0.0) || s.hz <= Real(0.0)))
        {
            amrex::Abort(pre + "half must be three positive extents for bar/vane"
                         " (no cryo_solid_<n>_half found? indices must run 0..n_solids-1)");
        }
        if (s.shape == 2 && (s.serr_depth <= Real(0.0) || s.serr_nteeth <= 0))
        {
            amrex::Abort(pre + "serration needs serr_depth > 0 and serr_nteeth > 0");
        }
        if (s.shape == 3 &&
            (s.ring_r0 <= Real(0.0) || s.ring_r1 <= s.ring_r0 || s.hy <= Real(0.0)))
        {
            amrex::Abort(pre + "ring needs ring_r = r0 r1 with r1 > r0 > 0 and half = hx hy hz with hy > 0");
        }
        if (s.shape == 4 &&
            (s.rim_r_inner < Real(0.0) || s.rim_r_outer <= s.rim_r_inner ||
             s.rim_base_hy <= Real(0.0) || s.rim_tooth_h <= Real(0.0) || s.rim_nteeth <= 0))
        {
            amrex::Abort(pre + "gear_rim needs rim_r_inner >= 0, rim_r_outer > rim_r_inner, "
                               "rim_base_hy > 0, rim_tooth_h > 0, rim_nteeth > 0");
        }
    }

    // Mirror the parsed primitives into device memory once: the geometry is
    // fixed for the run, so the per-cell stamper only ever reads this array.
    // (On a CPU build this is an arena allocation in host memory.)
    m_cryo_solids_d.resize(m_cryo_solids.size());
    if (!m_cryo_solids.empty())
    {
        Gpu::copyAsync(Gpu::hostToDevice, m_cryo_solids.begin(), m_cryo_solids.end(),
                       m_cryo_solids_d.begin());
        Gpu::streamSynchronize();
    }
}

#endif
