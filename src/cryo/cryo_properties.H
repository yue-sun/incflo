#ifndef INCFLO_CRYO_PROPERTIES_H_
#define INCFLO_CRYO_PROPERTIES_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>

#include <cryo_interp.H>
#include <cryo_grid.H>   // cryo_grid::cp_*/k_* + geometry table for gold/sapphire/diamond

// Material properties for the cryo simulation: bulk SI constants, the
// physical -> simulation unit conversions, and the temperature-dependent
// (spline) thermal properties. This header is free of any incflo coupling;
// incflo members in cryo.H are wired up from the constants and helpers here.

namespace cryo_props
{

    ///////////////////////////////////////////////////////////////////////////
    //
    // Simulation scales (SI units)
    //
    ///////////////////////////////////////////////////////////////////////////

    constexpr double l_phys = 1.e-3;    // length scale [m]  (mm)
    constexpr double t_phys = 1.e-3;    // time scale [s]    (ms)
    constexpr double m_phys = 6.516e-7; // mass scale [kg]   (CHR units)

    ///////////////////////////////////////////////////////////////////////////
    //
    // Unit conversion: physical (SI) -> simulation units
    //
    //   l, t, m are the simulation length [m], time [s] and mass [kg] scales.
    //   Multiply an SI quantity by the matching factor to get sim units.
    //
    ///////////////////////////////////////////////////////////////////////////

    constexpr double conv_rho_factor(double l, double /*t*/, double m) noexcept
    {
        return l * l * l / m; // density
    }
    constexpr double conv_cp_factor(double l, double t, double /*m*/) noexcept
    {
        return t * t / (l * l); // specific heat
    }
    constexpr double conv_vhc_factor(double l, double t, double m) noexcept
    {
        return l * t * t / m; // volumetric heat capacity (rho*cp)
    }
    constexpr double conv_k_factor(double l, double t, double m) noexcept
    {
        return t * t * t / (m * l); // thermal conductivity
    }

    // Conversion factors evaluated at the simulation scales above
    constexpr double conv_rho = conv_rho_factor(l_phys, t_phys, m_phys);
    constexpr double conv_cp = conv_cp_factor(l_phys, t_phys, m_phys);
    constexpr double conv_vhc = conv_vhc_factor(l_phys, t_phys, m_phys);
    constexpr double conv_k = conv_k_factor(l_phys, t_phys, m_phys);

    ///////////////////////////////////////////////////////////////////////////
    //
    // Bulk material constants in SI units
    //   rho [kg/m^3]   cp [J/(kg K)]   k [W/(m K)]
    //
    ///////////////////////////////////////////////////////////////////////////

    // Liquid ethane
    constexpr double rho_eth_phys = 651.6;
    constexpr double cp_eth_phys = 2325.8;  // NIST liquid ethane at 90 K
    constexpr double k_eth_phys = 0.25548;  // NIST liquid ethane at 90 K
    // Thermocouple
    constexpr double rho_tcp_phys = 8860.0;
    constexpr double cp_tcp_phys = 393.0;
    constexpr double k_tcp_phys = 21.8;
    // Plunger (EM grid)
    constexpr double rho_plu_phys = 19300.0;
    constexpr double cp_plu_phys = 125.0;
    constexpr double k_plu_phys = 345.0;
    // Sample (water).  The thermal dispatchers use the temperature-dependent
    // cp_water(T)/lam_water(T) splines below; these
    // single-temperature constants remain as representative values for rho and
    // for dt/CFL estimates.
    constexpr double rho_sam_phys = 1000.0;
    constexpr double cp_sam_phys = 4187.0;   // ~ cp_water near 15 C
    constexpr double k_sam_phys = 0.598;     // ~ lam_water at 20 C
    // Sapphire disk
    constexpr double rho_sap_phys = 3980.0;
    constexpr double cp_sap_phys = 700.0; // TODO: fix average
    constexpr double k_sap_phys = 40.0;
    // Diamond disk
    constexpr double rho_dia_phys = 3515.0;
    constexpr double cp_dia_phys = 500.0;
    constexpr double k_dia_phys = 1800.0; // TODO: fix average
    // Wiper solid (PTFE / Teflon) — low alpha keeps dt large even at 90 K
    // TODO(wiper-material): replace with measured cryo splines when available
    constexpr double rho_wip_phys = 2200.0;  // [kg/m³]
    constexpr double cp_wip_phys  = 1000.0;  // [J/(kg·K)], roughly flat 90–300 K
    constexpr double k_wip_phys   = 0.20;    // [W/(m·K)], roughly flat 90–300 K

    ///////////////////////////////////////////////////////////////////////////
    //
    // Convert bulk material constants in simulation units
    //
    ///////////////////////////////////////////////////////////////////////////
    // TODO: check if this is necessary given we're doing spline interpolation for the thermal properties; if so, add the conversion to the spline coefficients instead of doing it here.

    // Liquid ethane
    constexpr amrex::Real rho_eth = rho_eth_phys * conv_rho;
    constexpr amrex::Real cp_eth = cp_eth_phys * conv_cp;
    constexpr amrex::Real vhc_eth = rho_eth_phys * cp_eth_phys * conv_vhc;
    constexpr amrex::Real k_eth = k_eth_phys * conv_k;
    constexpr amrex::Real kappa_eth = k_eth / vhc_eth;
    // Thermocouple
    constexpr amrex::Real rho_tcp = rho_tcp_phys * conv_rho;
    constexpr amrex::Real cp_tcp = cp_tcp_phys * conv_cp;
    constexpr amrex::Real vhc_tcp = rho_tcp_phys * cp_tcp_phys * conv_vhc;
    constexpr amrex::Real k_tcp = k_tcp_phys * conv_k;
    constexpr amrex::Real kappa_tcp = k_tcp / vhc_tcp;
    // Plunger (EM grid)
    constexpr amrex::Real rho_plu = rho_plu_phys * conv_rho;
    constexpr amrex::Real cp_plu = cp_plu_phys * conv_cp;
    constexpr amrex::Real vhc_plu = rho_plu_phys * cp_plu_phys * conv_vhc;
    constexpr amrex::Real k_plu = k_plu_phys * conv_k;
    constexpr amrex::Real kappa_plu = k_plu / vhc_plu;
    // Sample
    constexpr amrex::Real rho_sam = rho_sam_phys * conv_rho;
    constexpr amrex::Real cp_sam = cp_sam_phys * conv_cp;
    constexpr amrex::Real vhc_sam = rho_sam_phys * cp_sam_phys * conv_vhc;
    constexpr amrex::Real k_sam = k_sam_phys * conv_k;
    constexpr amrex::Real kappa_sam = k_sam / vhc_sam;
    // Sapphire disk
    constexpr amrex::Real rho_sap = rho_sap_phys * conv_rho;
    constexpr amrex::Real cp_sap = cp_sap_phys * conv_cp;
    constexpr amrex::Real vhc_sap = rho_sap_phys * cp_sap_phys * conv_vhc;
    constexpr amrex::Real k_sap = k_sap_phys * conv_k;
    constexpr amrex::Real kappa_sap = k_sap / vhc_sap;
    // Diamond disk
    constexpr amrex::Real rho_dia = rho_dia_phys * conv_rho;
    constexpr amrex::Real cp_dia = cp_dia_phys * conv_cp;
    constexpr amrex::Real vhc_dia = rho_dia_phys * cp_dia_phys * conv_vhc;
    constexpr amrex::Real k_dia = k_dia_phys * conv_k;
    constexpr amrex::Real kappa_dia = k_dia / vhc_dia;
    // Wiper solid (PTFE)
    constexpr amrex::Real rho_wip = rho_wip_phys * conv_rho;
    constexpr amrex::Real cp_wip  = cp_wip_phys  * conv_cp;
    constexpr amrex::Real vhc_wip = rho_wip_phys * cp_wip_phys * conv_vhc;
    constexpr amrex::Real k_wip   = k_wip_phys   * conv_k;
    constexpr amrex::Real kappa_wip = k_wip / vhc_wip;

    ///////////////////////////////////////////////////////////////////////////
    //
    // Temperature-dependent thermal properties (cubic splines)
    //
    ///////////////////////////////////////////////////////////////////////////

    // Material (thermal-mass) density by cell_type [sim units]. This is the
    // single source for rho in vhc = rho_mat*cp(T). Hydrodynamic
    // density stays uniform at ro_0 and must NOT be stamped from these.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real rho_mat (int cell_type) noexcept
    {
        if (cell_type >= 0) { return rho_sam; }  // sample (water)
        switch (cell_type) {
        case -2:                                 // thermocouple bead
        case -8: return rho_tcp;                 // thermocouple wire
        case -3:                                 // gold EM grid
        case -6: return rho_plu;                 // gold plunger / debug sphere
        case -4: return rho_sap;                 // sapphire disk
        case -5: return rho_dia;                 // diamond disk
        case -7: return rho_wip;                 // wiper (PTFE)
        default: return rho_eth;                 // -1: liquid ethane
        }
    }

    // -----------------------------------------------------------------------
    // Type-K TC (Chromel + Alumel average), 90-290 K
    //   cp_typeK  : J / (g·K)
    //   lam_typeK : W / (m·K)
    // Spline knots and coefficients fitted from Chung & Brill (1993) and
    // Sundqvist (1992); see theory/tc_properties.ipynb for derivation.
    // -----------------------------------------------------------------------
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        cp_typeK(amrex::Real T_K) noexcept
    {
        constexpr double knots[10] = {
            90., 100., 125., 150., 175., 200., 225., 250., 275., 290.};
        constexpr double c[4][9] = {
            {-2.90577482e-07, -2.90577482e-07, +2.01293765e-07, -6.78285054e-08, +3.50179982e-08, +3.49118649e-08, +5.49395759e-08, -9.48646471e-08, -9.48646471e-08},
            {+1.23071413e-05, +3.58981688e-06, -1.82034943e-05, -3.10646189e-06, -8.19359979e-06, -5.56724992e-06, -2.94886005e-06, +1.17160814e-06, -5.94324039e-06},
            {+2.19490020e-03, +2.35386978e-03, +1.98852784e-03, +1.45577894e-03, +1.17327740e-03, +8.29256156e-04, +6.16353406e-04, +5.71922109e-04, +4.52631302e-04},
            {+2.07254507e-01, +2.30143645e-01, +2.86693752e-01, +3.28174979e-01, +3.61568094e-01, +3.86326185e-01, +4.04123556e-01, +4.18547784e-01, +4.32095832e-01},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        lam_typeK(amrex::Real T_K) noexcept
    {
        constexpr double knots[10] = {
            90., 100., 125., 150., 175., 200., 225., 250., 275., 290.};
        constexpr double c[4][9] = {
            {+1.22113173e-06, +1.22113173e-06, +2.38465207e-06, -4.35974002e-06, -9.45691994e-07, +1.74250800e-06, +3.75660008e-07, -4.51480277e-08, -4.51480277e-08},
            {-1.02762836e-04, -6.61288843e-05, +2.54559958e-05, +2.04304901e-04, -1.22675600e-04, -1.93602500e-04, -6.29144001e-05, -3.47398996e-05, -3.81260016e-05},
            {+4.05789320e-02, +3.88900148e-02, +3.78731926e-02, +4.36172150e-02, +4.56579475e-02, +3.77509950e-02, +3.13380725e-02, +2.88967150e-02, +2.70750675e-02},
            {+1.57532658e+01, +1.61500000e+01, +1.71000000e+01, +1.81000000e+01, +1.92500000e+01, +2.03000000e+01, +2.11500000e+01, +2.19000000e+01, +2.26000000e+01},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    // Normal boiling point of ethane [K] (incflo.cryo_ethane_boil_clamp)
    constexpr amrex::Real T_sat_ethane = 184.57;

    // Liquid ethane, NIST WebBook (C74840), 1 atm isobar, 90.4-184.6 K.
    // Cubic spline (not-a-knot); see theory/material_properties.ipynb.
    // Liquid-ethane interpolant. The argument is clamped at T_sat = 184.57 K,
    // so above saturation the property is held flat at its last liquid value
    // (simplest "hold at last point" surrogate; swap for a vapor floor / smooth
    // clamp here if desired — see theory/k_eff_boiling.ipynb).
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        cp_ethane(amrex::Real T_K) noexcept
    {
        T_K = (T_K > amrex::Real(184.57)) ? amrex::Real(184.57) : T_K;
        constexpr double knots[11] = {
            90.368, 100.370, 110.370, 120.370, 130.370, 140.370, 150.370, 160.370, 170.370, 180.370, 184.570};
        constexpr double c[4][10] = {
            {-3.70949769e-06, -3.70949769e-06, -1.03871073e-06, -5.35659386e-07, -1.86517272e-08, +1.02662944e-08, +1.77586550e-07, +1.79387507e-07, +2.04863421e-07, +2.04863421e-07},
            {+2.87238184e-04, +1.75930996e-04, +6.46460652e-05, +3.34847433e-05, +1.74149617e-05, +1.68554099e-05, +1.71633987e-05, +2.24909952e-05, +2.78726204e-05, +3.40185231e-05},
            {-6.90097833e-03, -2.26836019e-03, +1.37410421e-04, +1.11871851e-03, +1.62771556e-03, +1.97041927e-03, +2.31060736e-03, +2.70715130e-03, +3.21078745e-03, +3.82969889e-03},
            {+2.32580000e+00, +2.28180000e+00, +2.27300000e+00, +2.27980000e+00, +2.29380000e+00, +2.31180000e+00, +2.33320000e+00, +2.35820000e+00, +2.38770000e+00, +2.42280000e+00},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        lam_ethane(amrex::Real T_K) noexcept
    {
        T_K = (T_K > amrex::Real(184.57)) ? amrex::Real(184.57) : T_K;
        constexpr double knots[11] = {
            90.368, 100.370, 110.370, 120.370, 130.370, 140.370, 150.370, 160.370, 170.370, 180.370, 184.570};
        constexpr double c[4][10] = {
            {+2.19018048e-08, +2.19018048e-08, +2.20327376e-08, +2.99672448e-08, +1.80982832e-08, +7.63962246e-09, +2.13432270e-08, -3.01253041e-09, +1.07068946e-08, +1.07068946e-08},
            {-3.81489436e-06, -3.15770881e-06, -2.50065466e-06, -1.83967254e-06, -9.40655192e-07, -3.97706696e-07, -1.68518023e-07, +4.71778787e-07, +3.81402875e-07, +7.02609714e-07},
            {-7.70873116e-04, -8.40613092e-04, -8.97196727e-04, -9.40599999e-04, -9.68403276e-04, -9.81786895e-04, -9.87449142e-04, -9.84416535e-04, -9.75884718e-04, -9.65044592e-04},
            {+2.55480000e-01, +2.47410000e-01, +2.38710000e-01, +2.29510000e-01, +2.19950000e-01, +2.10190000e-01, +2.00340000e-01, +1.90470000e-01, +1.80670000e-01, +1.70960000e-01},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    // cp_water_cold below 0 C: the vitrification path (theory/water_vitreous.py), J/(g K)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        cp_water_cold(amrex::Real T_K) noexcept
    {
        constexpr double knots[21] = {
            90.000, 100.000, 110.000, 120.000, 130.000, 136.000, 160.000, 185.000, 210.000, 235.150, 236.000, 237.000, 238.000, 240.000, 243.000, 248.000, 253.000, 258.000, 263.000, 268.000, 273.150};
        constexpr double c[4][20] = {
            {-5.11184785e-08, +2.39044946e-07, +3.90951292e-07, +4.91174378e-07, +1.01159481e-04, -6.71345723e-05, +2.22044605e-20, -4.44089210e-20, -7.75868546e-05, +4.27912546e-01, -1.17324203e-03, +3.56864400e-03, +1.12561631e-03, +3.06263195e-04, -1.65860519e-05, -3.93791712e-05, -1.36739589e-05, -5.04481660e-06, +8.13559622e-06, +1.35126611e-05},
            {-1.93575756e-05, -2.17480251e-05, -2.01282666e-05, -1.68067280e-05, -6.16623903e-04, +3.22245947e-03, -5.55111512e-19, +1.66533454e-18, +1.95130939e-03, -6.92259919e-01, +2.65017783e-02, +1.58843693e-02, +8.57433351e-03, +5.67308956e-03, +3.15998891e-03, +1.85010956e-03, +9.34413766e-04, +5.20267578e-04, +2.58327172e-04, +1.28824815e-04},
            {+8.11997675e-03, +7.71748969e-03, +7.35424267e-03, +7.06896273e-03, +6.88018048e-03, +1.04059176e-02, +4.90754312e-02, +4.90754312e-02, +4.90754312e-02, +0.00000000e+00, -2.49341418e-01, -1.99857588e-01, -1.57382917e-01, -1.09578187e-01, -6.72705439e-02, -3.69146087e-02, -2.13669509e-02, -1.30483601e-02, -8.22404561e-03, -5.03060417e-03},
            {+7.94928459e-01, +8.74141351e-01, +9.49380490e-01, +1.02130104e+00, +1.09080117e+00, +1.13173424e+00, +2.30954459e+00, +3.53643037e+00, +4.76331615e+00, +5.99756325e+00, +5.76019725e+00, +5.53618437e+00, +5.35577979e+00, +5.08431622e+00, +4.81490857e+00, +4.55548232e+00, +4.41223962e+00, +4.32705596e+00, +4.27419025e+00, +4.24054515e+00},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    // lam_water_cold below 0 C: the vitrification path (theory/water_vitreous.py), W/(m K)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        lam_water_cold(amrex::Real T_K) noexcept
    {
        constexpr double knots[21] = {
            90.000, 100.000, 110.000, 120.000, 130.000, 136.000, 160.000, 185.000, 210.000, 235.150, 236.000, 237.000, 238.000, 240.000, 243.000, 248.000, 253.000, 258.000, 263.000, 268.000, 273.150};
        constexpr double c[4][20] = {
            {+0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +8.54422747e-07, -3.46944695e-22, -3.46944695e-22, +7.78071140e-07, -1.78304972e-02, +8.46116951e-06, -9.23267910e-05, -3.67735724e-05, -1.47787291e-05, +4.54630520e-07, +3.69768176e-06, +2.42418072e-06, +1.67421963e-06, +1.55491776e-06, -4.82468683e-07},
            {+0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, -4.10122919e-05, +2.16840434e-20, +8.67361738e-21, -1.95684892e-05, +2.97725278e-02, -4.57024133e-04, -3.15377945e-04, -2.07841385e-04, -1.86604617e-04, -1.59156393e-04, -1.40649069e-04, -9.70295729e-05, -6.97178402e-05, -5.34816437e-05, -3.04037835e-05},
            {+0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, +0.00000000e+00, -4.92147502e-04, -4.92147502e-04, -4.92147502e-04, +0.00000000e+00, +1.19656945e-02, +1.10770298e-02, +1.01692935e-02, +8.89664510e-03, +7.37799171e-03, +5.82052507e-03, +4.69136051e-03, +3.90287833e-03, +3.33126640e-03, +2.91306880e-03},
            {+4.00000000e-01, +4.00000000e-01, +4.00000000e-01, +4.00000000e-01, +4.00000000e-01, +4.00000000e-01, +3.88188460e-01, +3.75884772e-01, +3.63581085e-01, +3.51203575e-01, +3.61764072e-01, +3.73281204e-01, +3.83950529e-01, +4.03163562e-01, +4.27775030e-01, +4.60742907e-01, +4.86791516e-01, +5.08125602e-01, +5.26106325e-01, +5.41619981e-01},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    // Liquid water (sample), Engineering ToolBox / IAPWS, 1 atm, 0-100 C.
    // Cubic spline (not-a-knot); see theory/material_properties.ipynb.
    // Below 0 C cp_water / lam_water hand over to the *_cold splines above
    // (supercooled liquid, then glass: no ice, no latent heat); above 100 C the
    // 100 C value is held.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        cp_water(amrex::Real T_K) noexcept
    {
        if (T_K < amrex::Real(273.15)) { return cp_water_cold(T_K); }
        constexpr double knots[11] = {
            273.150, 283.150, 293.150, 303.150, 313.150, 323.150, 333.150, 343.150, 353.150, 363.150, 373.150};
        constexpr double c[4][10] = {
            {-1.22237819e-06, -1.22237819e-06, -3.88109045e-07, -2.25185628e-07, -1.11148441e-07, -3.02206063e-08, +3.20308665e-08, +2.09714040e-09, +5.95805719e-08, +5.95805719e-08},
            {+1.03171346e-04, +6.65000000e-05, +2.98286543e-05, +1.81853829e-05, +1.14298141e-05, +8.09536082e-06, +7.18874264e-06, +8.14966863e-06, +8.21258284e-06, +1.00000000e-05},
            {-3.34947564e-03, -1.65276218e-03, -6.89475638e-04, -2.09335266e-04, +8.68167035e-05, +2.82068452e-04, +4.34909487e-04, +5.88293600e-04, +7.51916114e-04, +9.34041943e-04},
            {+4.21990000e+00, +4.19550000e+00, +4.18440000e+00, +4.18010000e+00, +4.17960000e+00, +4.18150000e+00, +4.18510000e+00, +4.19020000e+00, +4.19690000e+00, +4.20530000e+00},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real
        lam_water(amrex::Real T_K) noexcept
    {
        if (T_K < amrex::Real(273.15)) { return lam_water_cold(T_K); }
        constexpr double knots[11] = {
            273.150, 283.150, 293.150, 303.150, 313.150, 323.150, 333.150, 343.150, 353.150, 363.150, 373.150};
        constexpr double c[4][10] = {
            {+9.86249693e-08, +9.86249693e-08, +8.68751534e-08, +6.38744170e-08, +4.76271784e-08, +3.56168692e-08, +9.90534487e-09, +4.76175135e-09, -4.89523503e-08, -4.89523503e-08},
            {-2.04587491e-05, -1.75000000e-05, -1.45412509e-05, -1.19349963e-05, -1.00187638e-05, -8.58994845e-06, -7.52144238e-06, -7.22428203e-06, -7.08142949e-06, -8.55000000e-06},
            {+2.48372499e-03, +2.10413750e-03, +1.78372499e-03, +1.51896252e-03, +1.29942492e-03, +1.11333780e-03, +9.52223889e-04, +8.04766645e-04, +6.61709530e-04, +5.05395235e-04},
            {+5.55750000e-01, +5.78640000e-01, +5.98030000e-01, +6.14500000e-01, +6.28560000e-01, +6.40600000e-01, +6.50910000e-01, +6.59690000e-01, +6.67020000e-01, +6.72880000e-01},
        };
        return cryo_interp::eval_piecewise_cubic(T_K, knots, c);
    }

} // namespace cryo_props

#endif
