#pragma once

#include "property_problem.h"
#include "utils/temporary_directory.h"
#include <chrono>
#include <fstream>
#include <limits>

namespace Training::Properties::Detail
{
// A session-owned row stream. Disk records contain two exact integer-valued
// doubles (group, component), followed by the float64 coefficients. No mmap:
// even the disk path has an explicit, bounded userspace buffer.
class PropertyRowCache
{
    size_t columns_, expected_, written_ = 0, block_rows_ = 1;
    bool disk_;
    std::vector<int> component_limits_;
    std::vector<double> data_, buffer_;
    std::unique_ptr<Utils::TemporaryDirectory> directory_;
    std::fstream file_;
    size_t buffered_ = 0;
    size_t read_row_ = 0, read_count_ = 0, read_index_ = 0;

    void flush()
    {
        if (!buffered_)
            return;
        const size_t bytes = buffered_ * (columns_ + 2) * sizeof(double);
        file_.write(reinterpret_cast<const char *>(buffer_.data()), bytes);
        if (!file_)
            throw std::runtime_error("Cannot write property row cache");
        write_bytes += bytes;
        buffered_ = 0;
    }

  public:
    double io_seconds = 0;
    size_t read_bytes = 0, write_bytes = 0;

    PropertyRowCache(size_t columns, size_t rows, size_t budget, const Options &options)
        : columns_(columns), expected_(rows)
    {
        if (columns > (std::numeric_limits<size_t>::max() / sizeof(double)) - 2 ||
            rows > std::numeric_limits<size_t>::max() / ((columns + 2) * sizeof(double)))
            throw std::runtime_error("Property row cache size overflow");
        const size_t bytes = rows * (columns + 2) * sizeof(double);
        const size_t record = (columns + 2) * sizeof(double);
        disk_ = rows && (options.cache_mode == "disk" || bytes > budget);
        if (disk_ && options.cache_mode == "memory")
            throw std::runtime_error("Property rows exceed in-memory cache budget");
        if (rows && record > budget)
            throw std::runtime_error("Property cache budget cannot hold one row");
        if (!disk_)
        {
            data_.resize(rows * (columns + 2));
            return;
        }
        const auto parent = options.cache_directory.empty()
                                ? std::filesystem::temp_directory_path()
                                : std::filesystem::path(options.cache_directory);
        if (std::filesystem::space(parent).available < bytes)
            throw std::runtime_error("Insufficient disk space for property row cache");
        directory_ = std::make_unique<Utils::TemporaryDirectory>(parent);
        file_.open(directory_->path / "rows.bin",
                   std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        if (!file_)
            throw std::runtime_error("Cannot create property row cache");
        block_rows_ = std::max<size_t>(1, std::min<size_t>(budget, 8 << 20) / record);
        buffer_.resize(block_rows_ * (columns + 2));
    }

    size_t rows() const
    {
        return expected_;
    }

    size_t columns() const
    {
        return columns_;
    }

    size_t memory_bytes() const
    {
        return (data_.capacity() + buffer_.capacity()) * sizeof(double);
    }

    size_t disk_bytes() const
    {
        return disk_ ? expected_ * (columns_ + 2) * sizeof(double) : 0;
    }

    void append(size_t group, size_t component, const Eigen::VectorXd &row)
    {
        if (row.size() != Eigen::Index(columns_) || written_ >= expected_ || !row.allFinite())
            throw std::runtime_error("Invalid property cache row");
        if (group >= component_limits_.size())
            component_limits_.resize(group + 1);
        component_limits_[group] = std::max(component_limits_[group], int(component) + 1);
        double *record = disk_ ? buffer_.data() + buffered_ * (columns_ + 2)
                               : data_.data() + written_ * (columns_ + 2);
        record[0] = double(group);
        record[1] = double(component);
        Eigen::Map<Eigen::VectorXd>(record + 2, columns_) = row;
        ++written_;
        if (disk_ && ++buffered_ == block_rows_)
        {
            const auto start = std::chrono::steady_clock::now();
            flush();
            io_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
    }

    void finish()
    {
        if (written_ != expected_)
            throw std::runtime_error("Incomplete property row cache");
        if (disk_)
        {
            const auto start = std::chrono::steady_clock::now();
            flush();
            file_.flush();
            if (!file_)
                throw std::runtime_error("Cannot flush property row cache");
            io_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
    }

    void rewind()
    {
        read_row_ = read_count_ = read_index_ = 0;
        if (disk_)
        {
            file_.clear();
            file_.seekg(0);
        }
    }

    void next(size_t group, int component, Eigen::VectorXd &row)
    {
        if (read_row_ >= expected_)
            throw std::runtime_error("Property projection cache ended early");
        const double *record;
        if (disk_)
        {
            if (read_index_ == read_count_)
            {
                read_count_ = std::min(block_rows_, expected_ - read_row_);
                read_index_ = 0;
                const size_t bytes = read_count_ * (columns_ + 2) * sizeof(double);
                const auto start = std::chrono::steady_clock::now();
                file_.read(reinterpret_cast<char *>(buffer_.data()), bytes);
                if (!file_)
                    throw std::runtime_error("Cannot read property projection cache");
                read_bytes += bytes;
                io_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            record = buffer_.data() + read_index_++ * (columns_ + 2);
        }
        else
            record = data_.data() + read_row_ * (columns_ + 2);
        if (record[0] != double(group) || record[1] != double(component))
            throw std::runtime_error("Property projection cache row mismatch");
        row = Eigen::Map<const Eigen::VectorXd>(record + 2, columns_);
        ++read_row_;
    }

    template <class F> void visit(F &&consume)
    {
        if (written_ != expected_)
            throw std::runtime_error("Incomplete property row cache");
        if (disk_)
        {
            file_.clear();
            file_.seekg(0);
        }
        for (size_t offset = 0; offset < expected_;)
        {
            const size_t count = disk_ ? std::min(block_rows_, expected_ - offset) : expected_;
            const double *block = data_.data();
            if (disk_)
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t bytes = count * (columns_ + 2) * sizeof(double);
                file_.read(reinterpret_cast<char *>(buffer_.data()), bytes);
                if (!file_)
                    throw std::runtime_error("Cannot read property row cache");
                read_bytes += bytes;
                io_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                block = buffer_.data();
            }
            for (size_t j = 0; j < count; ++j)
            {
                const double *record = block + j * (columns_ + 2);
                if (!std::isfinite(record[0]) || record[0] < 0 ||
                    record[0] >= component_limits_.size() || record[0] != std::floor(record[0]) ||
                    !std::isfinite(record[1]) || record[1] < 0 ||
                    record[1] >= component_limits_[size_t(record[0])] ||
                    record[1] != std::floor(record[1]))
                    throw std::runtime_error("Corrupt property cache row index");
                Eigen::Map<const Eigen::VectorXd> row(record + 2, columns_);
                if (!row.allFinite())
                    throw std::runtime_error("Nonfinite property cache row");
                consume(size_t(record[0]), int(record[1]), row);
            }
            offset += count;
        }
    }
};
}
