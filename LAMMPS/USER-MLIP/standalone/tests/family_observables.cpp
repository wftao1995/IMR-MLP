// Exercise actual LAMMPS compute ownership, including uncompute after a pair
// replacement. Link against a matching liblammps; no IMR-MLP library is needed.
#include "register.h"
#include "family/family_adapter.h"
#include "lammps.h"
#include "input.h"
#include "force.h"
#include "pair.h"
#include <mpi.h>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int status = 0;
    try
    {
        if (argc != 3)
            throw std::runtime_error(
                "Usage: test_family_observables MODEL.gpm 'PAIR_STYLE OPTIONS'");
        char name[] = "observable-test", screen[] = "-screen", none[] = "none", log[] = "-log";
        char *args[] = {name, screen, none, log, none};
        LAMMPS_NS::LAMMPS lmp(5, args, MPI_COMM_WORLD);
        register_mtp_standalone(&lmp);
        auto command = [&](const std::string &text)
        {
            lmp.input->one(text.c_str());
        };
        auto require = [](bool condition, const char *message)
        {
            if (!condition)
                throw std::runtime_error(message);
        };
        command("units metal");
        command("atom_style charge");
        command("boundary p p p");
        command("region box block 0 12 0 12 0 12");
        command("create_box 2 box");
        command("create_atoms 1 single 2 2 2");
        command("create_atoms 2 single 4.4 2.6 2.5");
        command("mass * 27");
        const std::string pair = std::string("pair_style ") + argv[2];
        const std::string coefficients = std::string("pair_coeff * * ") + argv[1] + " 0 1";
        command(pair);
        command(coefficients);
        int dimension = 0;
        auto *adapter = static_cast<MLIPCore::Family::Adapter *>(
            lmp.force->pair->extract("mlip_standalone", dimension));
        require(adapter != nullptr, "fixture must use a family adapter");
        auto requests = adapter->observable_requests();
        require(requests->charges == 0 && requests->latents == 0,
                "unexpected initial subscription");
        const bool charge = adapter->has_charge();
        require(charge || adapter->latent_channels() > 0, "fixture has no observable");
        const std::string kind = charge ? "charge" : "latent";
        auto count = [&]()
        {
            return charge ? requests->charges : requests->latents;
        };
        auto values = [&]() -> const std::vector<double> &
        {
            const auto *result = adapter->last_result();
            require(result != nullptr, "missing evaluation result");
            return charge ? result->charges : result->latents;
        };
        command("compute first all mlip/standalone/" + kind);
        command("compute second all mlip/standalone/" + kind);
        require(count() == 2, "two computes must retain two subscriptions");
        command("run 0");
        require(!values().empty(), "requested observable was not returned");
        command("uncompute first");
        require(count() == 1, "uncompute removed the wrong number of subscriptions");
        command("run 0");
        require(!values().empty(), "remaining compute lost its observable");
        command("uncompute second");
        require(count() == 0, "last uncompute retained its subscription");
        command("run 0");
        require(values().empty(), "unrequested observable was still copied to the host result");
        command("compute survivor all mlip/standalone/" + kind);
        command("pair_style zero 1.0");
        command("pair_coeff * *");
        require(count() == 1, "pair destruction invalidated a live compute's subscription state");
        command("uncompute survivor");
        require(count() == 0, "uncompute after pair destruction failed");
        command(pair);
        command(coefficients);
        adapter = static_cast<MLIPCore::Family::Adapter *>(
            lmp.force->pair->extract("mlip_standalone", dimension));
        require(adapter->observable_requests() != requests,
                "replacement pair reused obsolete subscription identity");
        command("compute final all mlip/standalone/" + kind);
        command("run 0");
        require(!values().empty(), "replacement pair did not return its observable");
        std::cout << "observable subscription lifecycle passed: " << kind << '\n';
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        status = 1;
    }
    MPI_Finalize();
    return status;
}
