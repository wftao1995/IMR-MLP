#pragma once
#include "property_problem.h"
#include "io/gpio_session.h"
#include <bit>

namespace Training::Properties::Detail
{
inline std::uint64_t property_geometry_identity(const Atoms &atoms)
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&](std::uint64_t value)
    {
        hash = (hash ^ value) * 1099511628211ULL;
    };
    const auto real = [&](double value)
    {
        mix(std::bit_cast<std::uint64_t>(value));
    };
    mix(atoms.size());
    mix(atoms.cartesian);
    for (int k = 0; k < 9; ++k)
        real(atoms.cell_.data()[k]);
    for (bool periodic : atoms.pbc_)
        mix(periodic);
    for (int species : atoms.chemmap_)
        mix(species);
    for (const auto &position : atoms.pos_)
        for (int k = 0; k < 3; ++k)
            real(position[k]);
    mix(atoms.has_energy());
    if (atoms.has_energy())
        real(atoms.energy_);
    mix(atoms.has_stresses());
    if (atoms.has_stresses())
        for (int k = 0; k < 9; ++k)
            real(atoms.stress_.data()[k]);
    mix(atoms.forces_.size());
    for (const auto &force : atoms.forces_)
        for (int k = 0; k < 3; ++k)
            real(force[k]);
    return hash;
}

class PropertySources
{
    struct Cursor
    {
        std::unique_ptr<GPIOReader> reader;
        int next = 0;
    };

    std::map<std::pair<std::string, std::string>, Cursor> cursors_;

  public:
    Atoms frame(const std::string &file, const std::string &format, int index)
    {
        auto &cursor = cursors_[{file, format}];
        if (!cursor.reader || cursor.next > index)
        {
            GPIO io;
            cursor.reader = std::make_unique<GPIOReader>(io, file, format);
            cursor.next = 0;
        }
        std::optional<Atoms> frame;
        while (cursor.next <= index)
        {
            frame = cursor.reader->next();
            if (!frame)
                throw std::runtime_error("Property source frame disappeared: " + file);
            ++cursor.next;
        }
        if (!frame->cartesian)
            frame->to_cartesian();
        return std::move(*frame);
    }

    Atoms read(const State &state)
    {
        if (state.source_file.empty())
            return state.atoms;
        Atoms result = frame(state.source_file, state.source_format, state.source_frame);
        if (result.size() != state.atom_count() ||
            property_geometry_identity(result) != state.source_identity)
            throw std::runtime_error("Property source geometry/labels changed: " +
                                     state.source_file);
        return result;
    }
};
}
