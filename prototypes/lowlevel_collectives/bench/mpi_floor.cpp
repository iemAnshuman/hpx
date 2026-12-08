//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reference floor for all 10 MPI collectives, measured the same way as
// lowlevel_bench: back-to-back iterations, each rank times its own call,
// per-iteration max over ranks, median over iterations. No HPX.
//
//   mpicxx -O2 -std=c++20 mpi_floor.cpp -o mpi_floor
//   srun -n 32 ./mpi_floor [sizes in bytes, comma separated] [ops, comma separated]

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace {

    int ranks = 0;
    int rank = 0;
    std::string suffix;

    double now()
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void report(char const* op, char const* algo, std::size_t bytes,
        int inflight, std::vector<double>& local)
    {
        std::vector<double> global(local.size());
        MPI_Reduce(local.data(), global.data(), static_cast<int>(local.size()),
            MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank != 0)
        {
            return;
        }
        std::sort(global.begin(), global.end());
        auto at = [&](double q) {
            return global[static_cast<std::size_t>(
                q * static_cast<double>(global.size() - 1))];
        };
        std::printf("%s,%s%s,%d,1,%zu,%d,%zu,%g,%g,%g,%g,%g\n", op, algo,
            suffix.c_str(), ranks, bytes, inflight, global.size(), at(0.5),
            at(0.25), at(0.75), global.front(), global.back());
        std::fflush(stdout);
    }

    std::size_t iterations_for(std::size_t bytes, int inflight)
    {
        std::size_t const denom = (std::max) (bytes, std::size_t(8)) *
            static_cast<std::size_t>(ranks) *
            static_cast<std::size_t>(inflight);
        std::size_t const n = 400000000 / denom;
        return std::clamp<std::size_t>(n, 10, 500);
    }

    void bench_all_reduce(std::size_t bytes, int inflight)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, inflight);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<std::vector<int>> in(
            inflight, std::vector<int>(count, rank + 1));
        std::vector<std::vector<int>> out(inflight, std::vector<int>(count));
        std::vector<MPI_Request> requests(inflight);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            if (inflight == 1)
            {
                MPI_Allreduce(in[0].data(), out[0].data(),
                    static_cast<int>(count), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            }
            else
            {
                for (int k = 0; k != inflight; ++k)
                {
                    MPI_Iallreduce(in[k].data(), out[k].data(),
                        static_cast<int>(count), MPI_INT, MPI_SUM,
                        MPI_COMM_WORLD, &requests[k]);
                }
                MPI_Waitall(inflight, requests.data(), MPI_STATUSES_IGNORE);
            }
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok && out[0][count - 1] == ranks * (ranks + 1) / 2;
        }
        if (!ok)
        {
            std::fprintf(stderr, "all_reduce: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("all_reduce", inflight == 1 ? "mpi" : "mpi_nonblocking",
            count * sizeof(int), inflight, times);
    }

    void bench_reduce(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count, rank + 1);
        std::vector<int> out(count, 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Reduce(in.data(), out.data(), static_cast<int>(count), MPI_INT,
                MPI_SUM, 0, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            if (rank == 0)
            {
                ok = ok && out[count - 1] == ranks * (ranks + 1) / 2;
            }
        }
        if (!ok)
        {
            std::fprintf(stderr, "reduce: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("reduce", "mpi", count * sizeof(int), 1, times);
    }

    void bench_broadcast(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> buf(count, rank == 0 ? 42 : 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            if (rank == 0)
            {
                buf[count - 1] = static_cast<int>(it + 7);
            }
            double const t0 = now();
            MPI_Bcast(buf.data(), static_cast<int>(count), MPI_INT, 0,
                MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok && buf[count - 1] == static_cast<int>(it + 7);
        }
        if (!ok)
        {
            std::fprintf(stderr, "broadcast: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("broadcast", "mpi", count * sizeof(int), 1, times);
    }

    void bench_all_gather(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count, rank + 1);
        std::vector<int> out(count * static_cast<std::size_t>(ranks));
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Allgather(in.data(), static_cast<int>(count), MPI_INT,
                out.data(), static_cast<int>(count), MPI_INT, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok && out.back() == ranks;
        }
        if (!ok)
        {
            std::fprintf(stderr, "all_gather: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("all_gather", "mpi", count * sizeof(int), 1, times);
    }

    void bench_gather(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count, rank + 1);
        std::vector<int> out(
            rank == 0 ? count * static_cast<std::size_t>(ranks) : 1);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Gather(in.data(), static_cast<int>(count), MPI_INT, out.data(),
                static_cast<int>(count), MPI_INT, 0, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            if (rank == 0)
            {
                ok = ok && out.back() == ranks;
            }
        }
        if (!ok)
        {
            std::fprintf(stderr, "gather: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("gather", "mpi", count * sizeof(int), 1, times);
    }

    void bench_scatter(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(
            rank == 0 ? count * static_cast<std::size_t>(ranks) : 1);
        if (rank == 0)
        {
            for (int r = 0; r != ranks; ++r)
            {
                std::fill_n(
                    in.data() + static_cast<std::size_t>(r) * count, count, r + 1);
            }
        }
        std::vector<int> out(count, 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Scatter(in.data(), static_cast<int>(count), MPI_INT, out.data(),
                static_cast<int>(count), MPI_INT, 0, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok && out[count - 1] == rank + 1;
        }
        if (!ok)
        {
            std::fprintf(stderr, "scatter: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("scatter", "mpi", count * sizeof(int), 1, times);
    }

    void bench_all_to_all(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(
            bytes * static_cast<std::size_t>(ranks), 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count * static_cast<std::size_t>(ranks));
        for (int r = 0; r != ranks; ++r)
        {
            std::fill_n(in.data() + static_cast<std::size_t>(r) * count, count,
                rank * 1000 + r);
        }
        std::vector<int> out(count * static_cast<std::size_t>(ranks), 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Alltoall(in.data(), static_cast<int>(count), MPI_INT, out.data(),
                static_cast<int>(count), MPI_INT, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok &&
                out[static_cast<std::size_t>(ranks - 1) * count] ==
                    (ranks - 1) * 1000 + rank;
        }
        if (!ok)
        {
            std::fprintf(stderr, "all_to_all: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("all_to_all", "mpi", count * sizeof(int), 1, times);
    }

    void bench_inclusive_scan(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count, rank + 1);
        std::vector<int> out(count, 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Scan(in.data(), out.data(), static_cast<int>(count), MPI_INT,
                MPI_SUM, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            ok = ok && out[count - 1] == (rank + 1) * (rank + 2) / 2;
        }
        if (!ok)
        {
            std::fprintf(stderr, "inclusive_scan: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("inclusive_scan", "mpi", count * sizeof(int), 1, times);
    }

    void bench_exclusive_scan(std::size_t bytes)
    {
        std::size_t const count = (std::max) (bytes / sizeof(int), std::size_t(1));
        std::size_t const iterations = iterations_for(bytes, 1);
        std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));

        std::vector<int> in(count, rank + 1);
        std::vector<int> out(count, 0);
        std::vector<double> times(iterations);

        bool ok = true;
        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Exscan(in.data(), out.data(), static_cast<int>(count), MPI_INT,
                MPI_SUM, MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
            if (rank > 0)
            {
                ok = ok && out[count - 1] == rank * (rank + 1) / 2;
            }
        }
        if (!ok)
        {
            std::fprintf(stderr, "exclusive_scan: wrong result\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        report("exclusive_scan", "mpi", count * sizeof(int), 1, times);
    }

    void bench_barrier()
    {
        std::size_t const iterations = 500;
        std::size_t const warmup = 50;
        std::vector<double> times(iterations);

        for (std::size_t it = 0; it != warmup + iterations; ++it)
        {
            double const t0 = now();
            MPI_Barrier(MPI_COMM_WORLD);
            double const elapsed = now() - t0;
            if (it >= warmup)
            {
                times[it - warmup] = elapsed;
            }
        }
        report("barrier", "mpi", 0, 1, times);
    }

    std::vector<std::string> split(std::string const& s)
    {
        std::vector<std::string> out;
        std::istringstream in(s);
        for (std::string p; std::getline(in, p, ',');)
        {
            if (!p.empty())
            {
                out.push_back(p);
            }
        }
        return out;
    }
}    // namespace

int main(int argc, char* argv[])
{
    int required = MPI_THREAD_SINGLE;
    if (char const* const t = std::getenv("MPI_FLOOR_THREAD"))
    {
        if (std::string(t) == "multiple")
        {
            required = MPI_THREAD_MULTIPLE;
            suffix = "_mt";
        }
        else if (std::string(t) == "serialized")
        {
            required = MPI_THREAD_SERIALIZED;
            suffix = "_ser";
        }
    }
    int provided = 0;
    MPI_Init_thread(&argc, &argv, required, &provided);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    std::vector<std::size_t> sizes = {8, 4096};
    if (argc > 1)
    {
        sizes.clear();
        for (auto const& part : split(argv[1]))
        {
            sizes.push_back(std::stoull(part));
        }
    }
    std::vector<std::string> ops = {"all_reduce", "reduce", "broadcast",
        "all_gather", "gather", "scatter", "all_to_all", "inclusive_scan",
        "exclusive_scan", "barrier"};
    if (argc > 2)
    {
        ops = split(argv[2]);
    }

    if (rank == 0)
    {
        std::printf("op,algo,localities,threads,size_bytes,inflight,"
                    "iterations,median_s,p25_s,p75_s,min_s,max_s\n");
        std::fflush(stdout);
    }

    for (auto const& op : ops)
    {
        if (op == "barrier")
        {
            bench_barrier();
            continue;
        }
        for (std::size_t const bytes : sizes)
        {
            if (op == "all_reduce")
            {
                bench_all_reduce(bytes, 1);
                bench_all_reduce(bytes, 16);
            }
            else if (op == "reduce")
            {
                bench_reduce(bytes);
            }
            else if (op == "broadcast")
            {
                bench_broadcast(bytes);
            }
            else if (op == "all_gather")
            {
                bench_all_gather(bytes);
            }
            else if (op == "gather")
            {
                bench_gather(bytes);
            }
            else if (op == "scatter")
            {
                bench_scatter(bytes);
            }
            else if (op == "all_to_all")
            {
                bench_all_to_all(bytes);
            }
            else if (op == "inclusive_scan")
            {
                bench_inclusive_scan(bytes);
            }
            else if (op == "exclusive_scan")
            {
                bench_exclusive_scan(bytes);
            }
        }
    }

    MPI_Finalize();
    return 0;
}
