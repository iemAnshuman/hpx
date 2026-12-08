//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run state, backend construction and the timing loop of the benchmark.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/collectives.hpp>

#include <lowlevel/mailbox_collectives.hpp>
#include <lowlevel/progress.hpp>
#include <lowlevel/shm_collectives.hpp>

#include "backends.hpp"
#include "inputs.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

struct context
{
    std::size_t n = 0;
    std::size_t here = 0;
    std::size_t budget = 0;
    std::size_t max_iterations = 0;
    std::string csv;
    std::size_t block = 0;    // every block uses fresh communicators
    hpx::collectives::communicator sync;
    std::size_t sync_generation = 0;
    std::int64_t lead_ns = 0;
    bool local_timing = false;
    bool progress_wait = false;
    bool all_ok = true;

    std::string name(char const* what) const
    {
        return "/lowlevel_bench/" + std::to_string(block) + "/" + what + "/";
    }
};

///////////////////////////////////////////////////////////////////////////////
// Backends by name

inline backends::proto_backend make_proto_backend(context const& ctx)
{
    auto const n = static_cast<std::uint32_t>(ctx.n);
    lowlevel::communicator comm(ctx.name("proto"),
        hpx::collectives::num_sites_arg(ctx.n),
        hpx::collectives::this_site_arg(ctx.here),
        lowlevel::make_schedules(
            n, lowlevel::reduce_algorithm::recursive_multiplying, 2));
    return backends::proto_backend(HPX_MOVE(comm), ctx.here);
}

// shmp_rd2, shmp_r<radix> or shmp_binomial: the schedule between the nodes
inline backends::shm_backend make_shm_backend(
    context const& ctx, std::string const& algo)
{
    std::string const leaders = algo.substr(5);
    auto shape = lowlevel::reduce_algorithm::recursive_multiplying;
    std::uint32_t radix = 2;
    if (leaders == "binomial")
    {
        shape = lowlevel::reduce_algorithm::binomial_tree;
        radix = 0;
    }
    else if (leaders.starts_with("r") && leaders != "rd2")
    {
        radix = static_cast<std::uint32_t>(std::stoul(leaders.substr(1)));
    }
    lowlevel::shm_communicator comm(ctx.name("shmp"),
        hpx::collectives::num_sites_arg(ctx.n),
        hpx::collectives::this_site_arg(ctx.here), shape, radix);
    return backends::shm_backend(HPX_MOVE(comm), ctx.here);
}

// Calls f with the backend that algo names. Each call makes new communicators.
template <typename F>
void with_backend(
    context const& ctx, std::string const& algo, std::size_t root, F&& f)
{
    using namespace hpx::collectives;
    if (algo == "base_flat")
    {
        backends::hpx_backend<communicator> b(
            create_communicator(ctx.name("flat").c_str(), num_sites_arg(ctx.n),
                this_site_arg(ctx.here), generation_arg(),
                root_site_arg(root)),
            ctx.here, root);
        f(b);
    }
    else if (algo == "base_hier")
    {
        backends::hpx_backend<hierarchical_communicator> b(
            create_hierarchical_communicator(ctx.name("hier").c_str(),
                num_sites_arg(ctx.n), this_site_arg(ctx.here), arity_arg(2),
                generation_arg(1), root_site_arg(root),
                flat_fallback_threshold_arg(0)),
            ctx.here, root);
        f(b);
    }
    else if (algo == "proto_rd2")
    {
        auto b = make_proto_backend(ctx);
        f(b);
    }
    else if (algo.starts_with("shmp_"))
    {
        auto b = make_shm_backend(ctx, algo);
        f(b);
    }
    else
    {
        throw std::runtime_error("unknown algorithm: " + algo);
    }
}

///////////////////////////////////////////////////////////////////////////////
// Timing

inline std::int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// All sites agree on a start time slightly in the future and spin until then.
inline std::int64_t common_start(context& ctx)
{
    using namespace hpx::collectives;
    generation_arg const generation(++ctx.sync_generation);
    std::int64_t const start = ctx.here == 0 ?
        broadcast_to(ctx.sync, now_ns() + ctx.lead_ns, this_site_arg(ctx.here),
            generation)
            .get() :
        broadcast_from<std::int64_t>(
            ctx.sync, this_site_arg(ctx.here), generation)
            .get();
    while (now_ns() < start)
    {
    }
    return start;
}

inline std::vector<double> max_over_sites(
    context const& ctx, char const* what, std::vector<double> local)
{
    using namespace hpx::collectives;
    auto const comm = create_communicator(
        ctx.name(what).c_str(), num_sites_arg(ctx.n), this_site_arg(ctx.here));
    return all_reduce(
        comm, HPX_MOVE(local), vector_double_max{}, this_site_arg(ctx.here))
        .get();
}

struct stats
{
    double median = 0, p25 = 0, p75 = 0, min = 0, max = 0, mean = 0;
};

inline stats make_stats(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
        return v[static_cast<std::size_t>(
            q * static_cast<double>(v.size() - 1))];
    };
    stats s;
    s.median = at(0.5);
    s.p25 = at(0.25);
    s.p75 = at(0.75);
    s.min = v.front();
    s.max = v.back();
    for (double const x : v)
    {
        s.mean += x;
    }
    s.mean /= static_cast<double>(v.size());
    return s;
}

// One CSV row: one operation, one backend, one size, one inflight count.
struct block_spec
{
    char const* op;
    std::string const& algo;
    std::size_t bytes;          // payload of one site
    std::size_t budget_bytes;   // bytes one site moves, sets the iterations
    std::size_t inflight;
};

inline std::size_t iterations_for(context const& ctx, block_spec const& spec)
{
    std::size_t const bytes_per_iteration =
        (std::max) (spec.budget_bytes, std::size_t(8)) * ctx.n * spec.inflight;
    return std::clamp<std::size_t>(
        ctx.budget / bytes_per_iteration, 10, ctx.max_iterations);
}

template <typename Future>
void wait_for(context const& ctx, std::vector<Future>& futures)
{
    if (!ctx.progress_wait)
    {
        hpx::wait_all(futures);
        return;
    }
    // Poll in this thread. Yield now and then, and always when nothing
    // registered an engine, so the scheduler still runs other work.
    std::size_t polls = 0;
    for (auto const& f : futures)
    {
        while (!f.is_ready())
        {
            if (!lowlevel::progress() || ++polls % 64 == 0)
            {
                hpx::this_thread::yield();
            }
        }
    }
}

template <typename Future, typename Check>
bool check_result(Future& f, Check& check, std::size_t gen)
{
    using result_type = typename hpx::traits::future_traits<Future>::type;
    if constexpr (std::is_void_v<result_type>)
    {
        f.get();
        return check(gen);
    }
    else
    {
        auto result = f.get();
        return check(result, gen);
    }
}

inline void print_row(context const& ctx, block_spec const& spec,
    std::size_t iterations, std::size_t warmup, std::vector<double> global)
{
    double const sent = global[iterations + 1];
    double const received = global[iterations + 2];
    bool const ok = global[iterations] == 0.0;
    global.resize(iterations);
    stats const s = make_stats(HPX_MOVE(global));

    std::ostringstream row;
    row << spec.op << ',' << spec.algo
        << (ctx.progress_wait ? "+progress" : "") << ',' << ctx.n << ','
        << hpx::get_os_thread_count() << ',' << spec.bytes << ','
        << spec.inflight << ',' << iterations << ',' << warmup << ','
        << s.median << ',' << s.p25 << ',' << s.p75 << ',' << s.min << ','
        << s.max << ',' << s.mean << ',' << (ok ? "OK" : "FAIL") << ','
        << sent << ',' << received << '\n';

    std::cout << row.str() << std::flush;
    if (!ctx.csv.empty())
    {
        std::ofstream out(ctx.csv, std::ios_base::app);
        out << row.str();
    }
}

// Times one block. make_input(gen) gives the input of one operation,
// launch(gen, input) starts it and check(result, gen) checks its result
// (check(gen) for a barrier). Generations start at 1. Each site measures
// its own time; the row reports the slowest site of every iteration.
template <typename MakeInput, typename Launch, typename Check>
void run_block(context& ctx, block_spec const& spec, MakeInput&& make_input,
    Launch&& launch, Check&& check)
{
    std::size_t const iterations = iterations_for(ctx, spec);
    std::size_t const warmup = (std::max) (iterations / 10, std::size_t(3));
    std::size_t const inflight = spec.inflight;

    using input_type = decltype(make_input(std::size_t(1)));
    using future_type =
        decltype(launch(std::size_t(1), std::declval<input_type>()));

    // timings, then: any check failed, messages sent, messages received
    std::vector<double> local(iterations + 3, 0.0);
    auto& reg = lowlevel::get_registry();
    std::uint64_t const sent0 = reg.sent.load();
    std::uint64_t const received0 = reg.received.load();

    bool ok = true;
    for (std::size_t it = 0; it != warmup + iterations; ++it)
    {
        std::size_t const first_gen = it * inflight + 1;
        std::vector<input_type> inputs;
        inputs.reserve(inflight);
        for (std::size_t j = 0; j != inflight; ++j)
        {
            inputs.push_back(make_input(first_gen + j));
        }

        std::vector<future_type> futures;
        futures.reserve(inflight);
        std::int64_t const start =
            ctx.local_timing ? now_ns() : common_start(ctx);
        for (std::size_t j = 0; j != inflight; ++j)
        {
            futures.push_back(launch(first_gen + j, HPX_MOVE(inputs[j])));
        }
        wait_for(ctx, futures);
        std::int64_t const end = now_ns();

        if (it >= warmup)
        {
            local[it - warmup] = static_cast<double>(end - start) * 1e-9;
        }
        for (std::size_t j = 0; j != inflight; ++j)
        {
            ok = check_result(futures[j], check, first_gen + j) && ok;
        }
    }

    auto const ops = static_cast<double>((warmup + iterations) * inflight);
    local[iterations] = ok ? 0.0 : 1.0;
    local[iterations + 1] = static_cast<double>(reg.sent.load() - sent0) / ops;
    local[iterations + 2] =
        static_cast<double>(reg.received.load() - received0) / ops;

    auto global = max_over_sites(ctx, "timing", HPX_MOVE(local));
    ctx.all_ok = ctx.all_ok && global[iterations] == 0.0;
    if (ctx.here == 0)
    {
        print_row(ctx, spec, iterations, warmup, HPX_MOVE(global));
    }
    ++ctx.block;
}
