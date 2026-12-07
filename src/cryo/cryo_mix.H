#ifndef CRYO_MIX_H_
#define CRYO_MIX_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>

#include <cryo_properties.H>

// Thermal properties by material, and their mixture in cells that an interface
// cuts (incflo.cryo_vfrac). Materials are cell_type values: -1 ethane, -2..-7
// solids, >= 0 water (samples and the sample layer).
namespace cryo_mix
{
    // Specific heat of material ct at T [K], sim units; cp_default for an
    // unknown cell_type.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real cp_mat (int ct, amrex::Real T, amrex::Real cp_default) noexcept
    {
        using amrex::Real;
        if (ct >= 0) { return Real(cryo_props::cp_water(T)) * Real(1000.0) * cryo_props::conv_cp; }
        switch (ct) {
        case -1: return Real(cryo_props::cp_ethane(T)) * Real(1000.0) * cryo_props::conv_cp;
        case -2: return Real(cryo_props::cp_typeK(T)) * Real(1000.0) * cryo_props::conv_cp;
        case -3:                                                    // gold EM grid
        case -6: return Real(cryo_grid::cp_gold(T)) * Real(1000.0) * cryo_props::conv_cp;
        case -4: return Real(cryo_grid::cp_sap(T)) * Real(1000.0) * cryo_props::conv_cp;
        case -5: return Real(cryo_grid::cp_dia(T)) * Real(1000.0) * cryo_props::conv_cp;
        case -7: return cryo_props::cp_wip;                         // PTFE, constant
        default: return cp_default;
        }
    }

    // Thermal conductivity of material ct at T [K], sim units; k_default for an
    // unknown cell_type.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real k_mat (int ct, amrex::Real T, amrex::Real k_default) noexcept
    {
        using amrex::Real;
        if (ct >= 0) { return Real(cryo_props::lam_water(T)) * cryo_props::conv_k; }
        switch (ct) {
        case -1: return Real(cryo_props::lam_ethane(T)) * cryo_props::conv_k;
        case -2: return Real(cryo_props::lam_typeK(T)) * cryo_props::conv_k;
        case -3:
        case -6: return Real(cryo_grid::k_gold(T)) * cryo_props::conv_k;
        case -4: return Real(cryo_grid::k_sap(T)) * cryo_props::conv_k;
        case -5: return Real(cryo_grid::k_dia(T)) * cryo_props::conv_k;
        case -7: return cryo_props::k_wip;
        default: return k_default;
        }
    }

    // A cell's content, as LevelData::cryo_vfrac stores it: the volume
    // fractions phi_s of solid (of cell_type ct_s) and phi_w of water; the rest
    // is ethane.
    constexpr int mixed = -100;   // not a cell_type

    // The material of a cell that holds one material only (water as 0), else
    // `mixed`.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int pure_material (amrex::Real phi_s, amrex::Real phi_w, int ct_s) noexcept
    {
        if (phi_s >= amrex::Real(1.0)) { return ct_s; }
        if (phi_w >= amrex::Real(1.0)) { return 0; }
        if (phi_s <= amrex::Real(0.0) && phi_w <= amrex::Real(0.0)) { return -1; }
        return mixed;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real phi_ethane (amrex::Real phi_s, amrex::Real phi_w) noexcept
    {
        amrex::Real const phi_e = amrex::Real(1.0) - phi_s - phi_w;
        return phi_e > amrex::Real(0.0) ? phi_e : amrex::Real(0.0);
    }

    // Thermal-mass density: by volume.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real rho_cell (amrex::Real phi_s, amrex::Real phi_w, int ct_s) noexcept
    {
        int const m = pure_material(phi_s, phi_w, ct_s);
        if (m != mixed) { return cryo_props::rho_mat(m); }
        return phi_s * cryo_props::rho_mat(ct_s) + phi_w * cryo_props::rho_sam
             + phi_ethane(phi_s, phi_w) * cryo_props::rho_eth;
    }

    // Specific heat such that rho_cell * cp_cell is the volume average of rho cp.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real cp_cell (amrex::Real phi_s, amrex::Real phi_w, int ct_s,
                         amrex::Real T, amrex::Real cp_default) noexcept
    {
        int const m = pure_material(phi_s, phi_w, ct_s);
        if (m != mixed) { return cp_mat(m, T, cp_default); }
        amrex::Real const vhc = phi_s * cryo_props::rho_mat(ct_s) * cp_mat(ct_s, T, cp_default)
                              + phi_w * cryo_props::rho_sam * cp_mat(0, T, cp_default)
                              + phi_ethane(phi_s, phi_w) * cryo_props::rho_eth * cp_mat(-1, T, cp_default);
        return vhc / rho_cell(phi_s, phi_w, ct_s);
    }

    // Conductivity in series, 1/k = sum phi/k_m. With the harmonic face average
    // of the diffusion operator this gives the exact resistance across a planar
    // interface parallel to the cell faces, for any fraction.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real k_cell (amrex::Real phi_s, amrex::Real phi_w, int ct_s,
                        amrex::Real T, amrex::Real k_default) noexcept
    {
        int const m = pure_material(phi_s, phi_w, ct_s);
        if (m != mixed) { return k_mat(m, T, k_default); }
        amrex::Real r = phi_ethane(phi_s, phi_w) / k_mat(-1, T, k_default);
        if (phi_s > amrex::Real(0.0)) { r += phi_s / k_mat(ct_s, T, k_default); }
        if (phi_w > amrex::Real(0.0)) { r += phi_w / k_mat(0, T, k_default); }
        return amrex::Real(1.0) / r;
    }
}

#endif
