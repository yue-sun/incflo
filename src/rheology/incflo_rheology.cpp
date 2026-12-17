#include <incflo.H>
#include <incflo_derive_K.H>
#include <cryo/cryo_properties.H>
#include <cryo/cryo_mix.H>

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real expterm (amrex::Real nu) noexcept
{
    return (nu < Real(1.e-9)) ? (Real(1.0)-Real(0.5)*nu+nu*nu*Real(1.0/6.0)-(nu*nu*nu)*Real(1./24.))
                        : -std::expm1(-nu)/nu;
}

struct NonNewtonianViscosity
{
    incflo::FluidModel fluid_model;
    amrex::Real mu, n_flow, tau_0, eta_0, papa_reg;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator() (amrex::Real sr) const noexcept {
        switch (fluid_model)
        {
        case incflo::FluidModel::powerlaw:
        {
            return mu * std::pow(sr,n_flow-Real(1.0));
        }
        case incflo::FluidModel::Bingham:
        {
            return mu + tau_0 * expterm(sr/papa_reg) / papa_reg;
        }
        case incflo::FluidModel::HerschelBulkley:
        {
            return (mu*std::pow(sr,n_flow)+tau_0)*expterm(sr/papa_reg)/papa_reg;
        }
        case incflo::FluidModel::deSouzaMendesDutra:
        {
            return (mu*std::pow(sr,n_flow)+tau_0)*expterm(sr*(eta_0/tau_0))*(eta_0/tau_0);
        }
        default:
        {
            return mu;
        }
        };
    }
};

}

void incflo::compute_viscosity (Vector<MultiFab*> const& vel_eta,
                                Vector<MultiFab*> const& rho,
                                Vector<MultiFab*> const& vel,
                                Real time, int nghost)
{
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        compute_viscosity_at_level(lev, vel_eta[lev], rho[lev], vel[lev], geom[lev], time, nghost);
    }
}

#ifdef AMREX_USE_EB
void incflo::compute_viscosity_at_level (int lev,
#else
void incflo::compute_viscosity_at_level (int /*lev*/,
#endif
                                         MultiFab* vel_eta,
                                         MultiFab* /*rho*/,
                                         MultiFab* vel,
                                         Geometry& lev_geom,
                                         Real /*time*/, int nghost)
{
    if (m_fluid_model == FluidModel::Newtonian)
    {
        vel_eta->setVal(m_mu, 0, 1, nghost);
    }
    else
    {
        NonNewtonianViscosity non_newtonian_viscosity;
        non_newtonian_viscosity.fluid_model = m_fluid_model;
        non_newtonian_viscosity.mu = m_mu;
        non_newtonian_viscosity.n_flow = m_n_0;
        non_newtonian_viscosity.tau_0 = m_tau_0;
        non_newtonian_viscosity.eta_0 = m_eta_0;
        non_newtonian_viscosity.papa_reg = m_papa_reg;

#ifdef AMREX_USE_EB
        auto const& fact = EBFactory(lev);
        auto const& flags = fact.getMultiEBCellFlagFab();
#endif

        Real idx = Real(1.0) / lev_geom.CellSize(0);
        Real idy = Real(1.0) / lev_geom.CellSize(1);
#if (AMREX_SPACEDIM == 3)
        Real idz = Real(1.0) / lev_geom.CellSize(2);
#endif

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*vel_eta,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
                Box const& bx = mfi.growntilebox(nghost);
                Array4<Real> const& eta_arr = vel_eta->array(mfi);
                Array4<Real const> const& vel_arr = vel->const_array(mfi);
#ifdef AMREX_USE_EB
                auto const& flag_fab = flags[mfi];
                auto typ = flag_fab.getType(bx);
                if (typ == FabType::covered)
                {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        eta_arr(i,j,k) = Real(0.0);
                    });
                }
                else if (typ == FabType::singlevalued)
                {
                    auto const& flag_arr = flag_fab.const_array();
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real sr = incflo_strainrate_eb(i,j,k,AMREX_D_DECL(idx,idy,idz),vel_arr,flag_arr(i,j,k));
                        eta_arr(i,j,k) = non_newtonian_viscosity(sr);
                    });
                }
                else
#endif
                {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real sr = incflo_strainrate(i,j,k,AMREX_D_DECL(idx,idy,idz),vel_arr);
                        eta_arr(i,j,k) = non_newtonian_viscosity(sr);
                    });
                }
        }
    }
}

void incflo::compute_tracer_diff_coeff (Vector<MultiFab*> const& tra_eta, int nghost) const
{
    for (auto *mf : tra_eta) {
        for (int n = 0; n < m_ntrac; ++n) {
            mf->setVal(m_mu_s[n], n, 1, nghost);
        }
    }
}

void incflo::compute_temperature_diff_coeff (Real /*time*/, Vector<MultiFab*> const& tem_eta) const
{
    int temp_iface_smooth_iters = 0;
    Real temp_iface_smooth_weight = Real(0.0);
    get_temperature_property_smoothing(temp_iface_smooth_iters, temp_iface_smooth_weight);

    for (int lev = 0; lev < static_cast<int>(tem_eta.size()); ++lev)
    {
        auto *mf = tem_eta[lev];
        // Outside cryo-material regions, use input value m_mu_T.
        mf->setVal(m_mu_T);

        auto& ct_mf = m_leveldata[lev]->cell_type;
        auto& T_mf  = m_leveldata[lev]->temperature;
        Real const l_mu_T = m_mu_T;
#ifdef INCFLO_SIM_CRYO
        bool const vfrac = m_cryo_vfrac;
        bool const film = m_cryo_film_superheat >= Real(0.0);
        Real const T_film = cryo_props::T_sat_ethane + m_cryo_film_superheat;
        Real const k_film = Real(m_cryo_film_h * cryo_props::l_phys * cryo_props::conv_k) * Geom(lev).CellSize(0);
#else
        bool const vfrac = false;
        bool const film = false;
        Real const T_film = Real(0.0);
        Real const k_film = Real(0.0);
#endif
        // Vapor film: switched by the hottest face neighbor without ethane (solid or water), not by the
        // film cell itself, whose temperature sits inside the film. T_dry: that temperature, -1 in cells
        // with ethane and in ghost cells outside the level.
        MultiFab T_dry;
        if (vfrac && film) {
            T_dry.define(mf->boxArray(), mf->DistributionMap(), 1, 1);
            T_dry.setVal(Real(-1.0));
#ifdef INCFLO_SIM_CRYO
            for (MFIter mfi(T_dry, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box const& bx = mfi.tilebox();
                Array4<Real> const& td = T_dry.array(mfi);
                Array4<Real const> const& T_a = T_mf.const_array(mfi);
                auto const& vf = m_leveldata[lev]->cryo_vfrac.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (cryo_mix::phi_ethane(vf(i,j,k,0), vf(i,j,k,1)) <= Real(0.0)) { td(i,j,k) = T_a(i,j,k); }
                });
            }
#endif
            T_dry.FillBoundary(Geom(lev).periodicity());
        }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box const& bx = mfi.tilebox();
            Array4<Real>      const& eta = mf->array(mfi);
            Array4<Real const> const& T_a = T_mf.const_array(mfi);

            if (vfrac && film) {
                // cut cells in series, the ethane next to a dry cell as a vapor film (cryo_mix.H)
                auto const& vf = m_leveldata[lev]->cryo_vfrac.const_array(mfi);
                Array4<Real const> const& td = T_dry.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real w = Real(0.0);
                    if (cryo_mix::phi_ethane(vf(i,j,k,0), vf(i,j,k,1)) > Real(0.0)) {
                        Real const Td = amrex::max(amrex::max(amrex::max(td(i-1,j,k), td(i+1,j,k)),
                                                              amrex::max(td(i,j-1,k), td(i,j+1,k))),
                                                   amrex::max(td(i,j,k-1), td(i,j,k+1)));
                        if (Td > Real(0.0)) { w = cryo_mix::film_weight(Td, T_film); }
                    }
                    eta(i, j, k) = cryo_mix::k_cell(vf(i,j,k,0), vf(i,j,k,1), int(vf(i,j,k,2)),
                                                    T_a(i,j,k), l_mu_T, w, k_film);
                });
            } else if (vfrac) {
                // cut cells: the materials in series (cryo_mix.H)
                auto const& vf = m_leveldata[lev]->cryo_vfrac.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    eta(i, j, k) = cryo_mix::k_cell(vf(i,j,k,0), vf(i,j,k,1), int(vf(i,j,k,2)),
                                                    T_a(i,j,k), l_mu_T);
                });
            } else {
                // by cell_type: splines in W/(m K) -> sim units (cryo_mix.H)
                Array4<int const> const& ct = ct_mf.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    eta(i, j, k) = cryo_mix::k_mat(ct(i, j, k), T_a(i,j,k), l_mu_T);
                });
            }
        }

        smooth_temperature_property_at_interfaces(lev, *mf,
                                                  temp_iface_smooth_iters,
                                                  temp_iface_smooth_weight,
                                                  lev > 0 ? tem_eta[lev-1] : nullptr);
    }

}

