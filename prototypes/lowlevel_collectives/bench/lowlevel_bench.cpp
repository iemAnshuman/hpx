//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Times the ten communicator collectives on the existing HPX communicators
// (base_flat, base_hier) and on the two new designs (proto_rd2, shmp_*), and
// checks every result. One CSV row per operation, backend, size and number
// of operations in flight.

#include <hpx/config.hpp>

#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/collectives.hpp>
#include <hpx/modules/parcelset.hpp>

#include "backends.hpp"
#include "harness.hpp"
#include "inputs.hpp"
#include "selftest.hpp"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// One block of one operation on one backend. bytes is the payload of one
// site, count the number of ints in it.
struct block
{
    std::string const& algo;
    std::size_t bytes;
    std::size_t count;
    std::size_t inflight;
    std::size_t root;
};

template <typename Backend>
void bench_all_reduce(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"all_reduce", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.all_reduce(HPX_MOVE(in), vector_adder{}, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return check_sum(r, ctx.n, gen, k.count);
        });
}

template <typename Backend>
void bench_reduce(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"reduce", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.reduce(HPX_MOVE(in), vector_adder{}, k.root, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return ctx.here != k.root || check_sum(r, ctx.n, gen, k.count);
        });
}

template <typename Backend>
void bench_broadcast(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"broadcast", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) {
            return ctx.here == k.root ? make_input(k.root, gen, k.count) :
                                        data_type{};
        },
        [&](std::size_t gen, data_type&& in) {
            return b.broadcast(HPX_MOVE(in), k.root, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return check_site(r, k.root, gen, k.count);
        });
}

template <typename Backend>
void bench_all_gather(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"all_gather", k.algo, k.bytes, k.bytes * ctx.n, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.all_gather(HPX_MOVE(in), gen);
        },
        [&](std::vector<data_type> const& r, std::size_t gen) {
            return check_all(r, ctx.n, gen, k.count);
        });
}

template <typename Backend>
void bench_gather(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"gather", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.gather(HPX_MOVE(in), k.root, gen);
        },
        [&](std::vector<data_type> const& r, std::size_t gen) {
            return ctx.here != k.root || check_all(r, ctx.n, gen, k.count);
        });
}

template <typename Backend>
void bench_scatter(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"scatter", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) {
            return ctx.here == k.root ?
                make_scatter_input(ctx.n, gen, k.count) :
                std::vector<data_type>{};
        },
        [&](std::size_t gen, std::vector<data_type>&& in) {
            return b.scatter(HPX_MOVE(in), k.root, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return check_site(r, ctx.here, gen, k.count);
        });
}

template <typename Backend>
void bench_all_to_all(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"all_to_all", k.algo, k.bytes, k.bytes * ctx.n, k.inflight},
        [&](std::size_t gen) {
            return make_a2a_input(ctx.here, ctx.n, gen, k.count);
        },
        [&](std::size_t gen, std::vector<data_type>&& in) {
            return b.all_to_all(HPX_MOVE(in), gen);
        },
        [&](std::vector<data_type> const& r, std::size_t gen) {
            return check_a2a(r, ctx.here, ctx.n, gen, k.count);
        });
}

template <typename Backend>
void bench_inclusive_scan(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"inclusive_scan", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.inclusive_scan(HPX_MOVE(in), vector_adder{}, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return check_prefix_sum(r, ctx.here + 1, gen, k.count);
        });
}

template <typename Backend>
void bench_exclusive_scan(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"exclusive_scan", k.algo, k.bytes, k.bytes, k.inflight},
        [&](std::size_t gen) { return make_input(ctx.here, gen, k.count); },
        [&](std::size_t gen, data_type&& in) {
            return b.exclusive_scan(HPX_MOVE(in), vector_adder{}, gen);
        },
        [&](data_type const& r, std::size_t gen) {
            return check_prefix_sum(r, ctx.here, gen, k.count);
        });
}

template <typename Backend>
void bench_barrier(context& ctx, Backend& b, block const& k)
{
    run_block(
        ctx, {"barrier", k.algo, 0, 8, k.inflight},
        [](std::size_t) { return 0; },
        [&](std::size_t gen, int) { return b.barrier(gen); },
        [](std::size_t) { return true; });
}

///////////////////////////////////////////////////////////////////////////////
struct operation
{
    void (*run)(context&, std::string const& algo, block const&);
    bool rooted;
};

// Wraps bench_<op> so that it runs on the backend that algo names.
#define LOWLEVEL_OPERATION(op, rooted)                                         \
    {#op,                                                                      \
        operation{                                                             \
            [](context& ctx, std::string const& algo, block const& k) {        \
                with_backend(ctx, algo, k.root,                                \
                    [&](auto& b) { bench_##op(ctx, b, k); });                  \
            },                                                                 \
            rooted}}

std::map<std::string, operation> const operations = {
    LOWLEVEL_OPERATION(all_reduce, false),
    LOWLEVEL_OPERATION(reduce, true),
    LOWLEVEL_OPERATION(broadcast, true),
    LOWLEVEL_OPERATION(all_gather, false),
    LOWLEVEL_OPERATION(gather, true),
    LOWLEVEL_OPERATION(scatter, true),
    LOWLEVEL_OPERATION(all_to_all, false),
    LOWLEVEL_OPERATION(inclusive_scan, false),
    LOWLEVEL_OPERATION(exclusive_scan, false),
    LOWLEVEL_OPERATION(barrier, false),
};

#undef LOWLEVEL_OPERATION

std::vector<std::string> split(std::string const& s)
{
    std::vector<std::string> parts;
    std::istringstream in(s);
    for (std::string part; std::getline(in, part, ',');)
    {
        if (!part.empty())
        {
            parts.push_back(part);
        }
    }
    return parts;
}

std::vector<std::size_t> split_numbers(std::string const& s)
{
    std::vector<std::size_t> numbers;
    for (auto const& part : split(s))
    {
        numbers.push_back(std::stoull(part));
    }
    return numbers;
}

void write_csv_header(context const& ctx)
{
    if (ctx.here != 0 || ctx.csv.empty() || std::ifstream(ctx.csv).good())
    {
        return;
    }
    std::ofstream out(ctx.csv);
    out << "op,algo,localities,threads,size_bytes,inflight,"
           "iterations,warmup,median_s,p25_s,p75_s,min_s,max_s,"
           "mean_s,check,proto_sent_max,proto_received_max\n";
}

void print_parcelport(context const& ctx)
{
    if (ctx.here != 0)
    {
        return;
    }
    auto const pp = hpx::get_runtime_distributed()
                        .get_parcel_handler()
                        .get_bootstrap_parcelport();
    std::cout << "parcelport: " << (pp ? pp->type() : "none") << std::endl;
}

// A barrier moves no data, so it runs once per inflight count, not per size.
void run_operation(context& ctx, std::string const& op,
    std::string const& algo, hpx::program_options::variables_map& vm)
{
    auto const it = operations.find(op);
    if (it == operations.end())
    {
        throw std::runtime_error("unknown operation: " + op);
    }
    std::size_t const root =
        it->second.rooted ? vm["root"].as<std::size_t>() : 0;
    auto const sizes = op == "barrier" ?
        std::vector<std::size_t>{0} :
        split_numbers(vm["sizes"].as<std::string>());
    for (std::size_t const bytes : sizes)
    {
        std::size_t const count =
            (std::max) (bytes / sizeof(int), std::size_t(1));
        for (std::size_t const k :
            split_numbers(vm["inflight"].as<std::string>()))
        {
            it->second.run(
                ctx, algo, block{algo, count * sizeof(int), count, k, root});
        }
    }
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    using namespace hpx::collectives;

    context ctx;
    ctx.n = hpx::get_num_localities(hpx::launch::sync);
    ctx.here = hpx::get_locality_id();
    if (ctx.n < 2)
    {
        std::cerr << "at least two localities are needed\n";
        return hpx::finalize();
    }
    ctx.budget = vm["budget"].as<std::size_t>();
    ctx.max_iterations = vm["iterations"].as<std::size_t>();
    ctx.csv = vm["csv"].as<std::string>();
    ctx.sync = create_communicator(
        "/lowlevel_bench/sync/", num_sites_arg(ctx.n), this_site_arg(ctx.here));
    ctx.local_timing = vm["timing"].as<std::string>() == "local";
    ctx.progress_wait = vm["wait"].as<std::string>() == "progress";
    ctx.lead_ns =
        static_cast<std::int64_t>(vm["lead"].as<std::size_t>()) * 1000;

    write_csv_header(ctx);
    print_parcelport(ctx);

    if (!vm.count("no-selftest"))
    {
        ctx.all_ok = selftest(ctx) && ctx.all_ok;
    }
    for (auto const& op : split(vm["ops"].as<std::string>()))
    {
        for (auto const& algo : split(vm["algos"].as<std::string>()))
        {
            run_operation(ctx, op, algo, vm);
        }
    }

    if (ctx.here == 0)
    {
        std::cout << "result check: " << (ctx.all_ok ? "OK" : "FAIL")
                  << std::endl;
    }
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;
    options_description desc("lowlevel_bench");

    // clang-format off
    desc.add_options()
        ("ops", value<std::string>()->default_value(
            "all_reduce,reduce,broadcast,all_gather,gather,scatter,"
            "all_to_all,inclusive_scan,exclusive_scan,barrier"),
            "comma-separated list of collectives")
        ("algos", value<std::string>()->default_value(
            "base_flat,base_hier,proto_rd2,shmp_rd2"),
            "comma-separated list of: base_flat, base_hier, proto_rd2, "
            "shmp_rd2, shmp_r<radix>, shmp_binomial")
        ("sizes", value<std::string>()->default_value("8,4096"),
            "message sizes in bytes")
        ("inflight", value<std::string>()->default_value("1"),
            "operations in flight")
        ("iterations", value<std::size_t>()->default_value(200),
            "maximum number of timed iterations per block")
        ("budget", value<std::size_t>()->default_value(400000000),
            "bytes budget per block")
        ("lead", value<std::size_t>()->default_value(1000),
            "common-start lead time in microseconds")
        ("timing", value<std::string>()->default_value("local"),
            "common or local")
        ("wait", value<std::string>()->default_value("suspend"),
            "suspend or progress")
        ("root", value<std::size_t>()->default_value(0),
            "root site for rooted collectives")
        ("csv", value<std::string>()->default_value(""),
            "CSV output file")
        ("no-selftest", "skip selftest");
    // clang-format on

    hpx::init_params params;
    params.desc_cmdline = desc;
    params.cfg = {"hpx.run_hpx_main!=1"};
    return hpx::init(argc, argv, params);
}
#endif
