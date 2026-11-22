/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS

// clang-format off
PairStyle(mlip/opt, PairMLIPOPT)
// clang-format on

#else

#ifndef LMP_PAIR_MLIPOPT_H
#define LMP_PAIR_MLIPOPT_H

//#define MLIP_DEBUG
#define MLIP_G_S 20
// #define COUNT_TIME

#include "pair.h"
#if __has_include("mlip_pair_metadata.h")
#include "mlip_pair_metadata.h"
#else
#include "../mlip_pair_metadata.h"
#endif
#include "radial_basis_opt.h"
#include "mtp_graph_cpu.h"
#include "mtp_graph_reverse_plan.h"
#include "mtp_terminal_energy.h"
#if __has_include("mlip_restart.h")
#include "mlip_restart.h"
#else
#include "../mlip_restart.h"
#endif
#if __has_include("cpu/mtp_cpu.h")
#include "cpu/mtp_cpu.h"
#else
#include "mtp_cpu.h"
#endif
#include <vector>
#if __has_include("family_adapter.h")
#include "family_adapter.h"
#else
#include "../family/family_adapter.h"
#endif

namespace LAMMPS_NS
{

class PairMLIPOPT : public Pair
{
  public:
    double cutoff;

    struct alpha_basic_t
    {
        int mu, b1, b2, b3;
    };

    struct alpha_times_t
    {
        int l1, l2, c, id;
    };

    struct alpha_times_group_t
    {
        int begin, end, id;
        bool assign;
    };

    struct powk_t
    {
        double rpowk, pow0, pow1, pow2;
    };

    struct coordpow_t
    {
        double x, y, z;
    };

    PairMLIPOPT(class LAMMPS *);
    void LoadPot(const std::string &model_text);
    virtual ~PairMLIPOPT();
    virtual void compute(int, int);
    void setup() override;
    void init_style();
    double init_one(int, int);
    void settings(int, char **);
    virtual void coeff(int, char **);
    void write_restart(FILE *) override;
    void read_restart(FILE *) override;
    void *extract(const char *, int &) override;

    // void born_matrix(int, int, int, int, double, double, double, double &, double &) override;

    //void reverse_comm_callback(double *);

  protected:
    MTPMetadata::PairArguments metadata_arguments_;
    std::unique_ptr<MLIPCore::Family::Adapter> family_;
    void compute_family();
    template <bool FoldEnergy> void compute_scalar();
    bool load_batched_head(const MLIPCore::mlip &);
    void load_classic(const MLIPCore::mlip &);
    void prepare_classic(bool classic_linear = true);
    MLIPOptGraphCPU::TerminalEnergyPlan terminal_energy_;
    bool terminal_energy_pending_ = false;
    MLIPCore::Family::Options family_options_;
    MLIPCore::Cpu::Model mtp_model_;
    std::unique_ptr<MLIPCore::Cpu::Executor> mtp_executor_;
    std::unique_ptr<MLIPCore::Cpu::Workspace> mtp_workspace_;
    std::vector<int> mtp_species_map_;
    MLIPCore::Cpu::DerivativeMode derivative_mode_ = MLIPCore::Cpu::DerivativeMode::Auto;
    void compute_mtp_m();
    MLIPCore::mlip::site_model_type batched_head_ = MLIPCore::mlip::MODEL_LINEAR;
    std::vector<double> head_coefficients_, descriptor_bias_;
    MLIPCore::Cpu::NeuralHeadWorkspace neural_;
    MLIPCore::mlip::activation_type activation_ = MLIPCore::mlip::ACTIVATION_TANH;
    int descriptors_ = 0;
    std::vector<double> projected_, projected_gradient_, head_input_, head_gradient_;
    bool report_step_ = false;
    struct LabBatchSite
    {
        int atom = 0, central_type = 0, count = 0;
        std::vector<double> basic, jacobian, gradient, radial_cache, geometry_inverse, geometry_dist;
        std::vector<coordpow_t> geometry_coords;
        std::vector<double> shared_cache;
        std::vector<int> neighbors;
    };
    std::vector<LabBatchSite> lab_sites_;
    std::vector<double> lab_moments_, lab_adjoints_;
    std::vector<float> lab_moments_f32_, lab_adjoints_f32_;
    // Always present so plugin factory and adapter agree on class layout.
    unsigned long long lab_profile_calls_ = 0, lab_profile_batches_ = 0;
    unsigned long long lab_profile_forward_ns_ = 0, lab_profile_graph_forward_ns_ = 0;
    unsigned long long lab_profile_head_parts_[3] = {};
    unsigned long long lab_profile_graph_reverse_ns_ = 0, lab_profile_reverse_ns_ = 0;
    unsigned long long lab_profile_neighbor_count_ = 0, lab_profile_samples_ = 0;
    unsigned long long lab_profile_radial_ns_ = 0, lab_profile_edge_ns_ = 0;
    unsigned long long lab_profile_scatter_ns_ = 0;
    bool lab_work_reported_ = false;
    bool lab_forward_supported_ = false;
    std::vector<double> lab_radial_coefficients_, lab_forward_partial_;
    unsigned long long lab_profile_forward_detail_[6] = {};

    struct LabWorkspaceCounters
    {
        std::size_t live = 0, capacity = 0;
    };

    LabWorkspaceCounters lab_workspace_counters(int active, int graph_moments, int width,
                                                std::size_t graph_real_bytes) const noexcept;
    template <bool Nonlinear, bool FoldEnergy = false> void compute_batched();
    MLIPCore::RestartState restart_state_;
    std::string pending_restart_model_text_;
    bool inited;

    double cutoffsq;
    char MLIPpot_filename[1000];
    void allocate();
    void deallocate();
    // read constants
    int species_count;
    int alpha_moments_count;
    int alpha_index_basic_count;
    int alpha_index_times_count;
    int alpha_scalar_moments;
    int rb_size;
    int radial_func_count;
    // to be determined by potential
    int max_alpha_index_basic = 0;
    int max_mu = 0;

    double scaling;
    double scaling2;
    int spmap[MLIP_G_S];
    alpha_basic_t *alpha_index_basic = NULL;
    alpha_times_t *alpha_index_times = NULL;
    alpha_times_group_t *alpha_times_groups = NULL;
    int alpha_times_group_count = 0;
    int *alpha_moment_mapping = NULL;
    int *moment_zero_ids = NULL;
    int moment_zero_count = 0;
    // Experimental generated basic kernel; selected only after an exact basic-index match.
    bool lab_generated_basic_ = false;
    // Keep the class layout identical in the adapter and plugin factory for every build option.
    bool lab_generated_graph_ = false;
    bool lab_runtime_graph_ = false;
    std::vector<MLIPOptGraphCPU::Rule> lab_graph_rules_;
    std::vector<unsigned char> lab_graph_terminal_;
    MLIPOptGraphCPU::ProjectionPlan lab_projection_plan_;
    MLIPOptGraphCPU::ForcePlan lab_force_graph_;
    MLIPOptGraphCPU::ReversePlan lab_reverse_plan_, lab_force_reverse_plan_;
    MLIPOptGraphCPU::TerminalWeights<double> lab_terminal64_;
    MLIPOptGraphCPU::TerminalWeights<float> lab_terminal32_;

    // radical basis
    double min_dist;
    double max_dist;
    bool radial_basis_split = false;
    std::vector<MLIPOpt::RadialBasis> radial_bases;

    // regression coeffs
    double *radial_coeffs = NULL;
    double *moment_coeffs = NULL;
    double *specie_coeffs = NULL;

    // usfule ones
    int *nu_arr_list = NULL;

    //template variables
    double *moment_vals = NULL;                   // tmp
    double *site_energy_ders_wrt_moments_ = NULL; // tmp
    double *dist_powers = NULL;
    coordpow_t *coords_powers = NULL;
    // Neighbor-major layout: [neighbor][xyz][basic moment].
    double *moment_jacobian = NULL; // tmp
    int jnum_capacity = 0;          // tmp
    double *rb_vals = NULL;         // tmp
    double *rb_ders = NULL;         // tmp
    double *val_mu = NULL;
    double *der_mu = NULL;
    int *jlist_true = NULL;
    // opt template variables
    powk_t *powks;
    double *mults;
    double *valmus;
    double *dermus;

    //int pack_reverse_comm(int, int, double *);
    //void unpack_reverse_comm(int, int *, double *);
};

}

#endif
#endif

    /* ERROR/WARNING messages:

E: Illegal ... command

Self-explanatory.  Check the input script syntax and compare to the
documentation for the command.  You can use -echo screen as a
command-line option when running LAMMPS to see the offending line.

E: Incorrect args for pair coefficients

Self-explanatory.  Check the input script or data file.

E: All pair coeffs are not set

All pair coefficients must be set in the data file or by the
pair_coeff command before running a simulation.

*/
