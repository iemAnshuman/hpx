//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Correctness test of the two new designs before any timing: all ten
// collectives, several generations in flight that each site starts in a
// different order, roots other than 0, a non-commutative scan and, for the
// shared memory design, values too large for a shared memory slot.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>

#include "harness.hpp"
#include "inputs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace selftest_detail {

    constexpr std::size_t small_count = 17;

    inline affine_pair affine_for(std::size_t site, std::size_t gen)
    {
        return affine_pair{
            static_cast<std::int32_t>((site * 3 + gen + 2) % 97 + 1),
            static_cast<std::int32_t>((site * 7 + gen * 5 + 1) % 89)};
    }

    constexpr affine_pair affine_init{5, 11};

    inline affine_pair expected_inclusive(std::size_t site, std::size_t gen)
    {
        affine_pair acc = affine_for(0, gen);
        for (std::size_t s = 1; s <= site; ++s)
        {
            acc = affine_compose{}(acc, affine_for(s, gen));
        }
        return acc;
    }

    inline affine_pair expected_exclusive(std::size_t site, std::size_t gen)
    {
        affine_pair acc = affine_init;
        for (std::size_t s = 0; s < site; ++s)
        {
            acc = affine_compose{}(acc, affine_for(s, gen));
        }
        return acc;
    }

    // Generations 1..4, each site in another order, odd sites reversed.
    inline std::vector<std::size_t> start_order(context const& ctx)
    {
        constexpr std::size_t gens = 4;
        std::vector<std::size_t> order(gens);
        for (std::size_t j = 0; j != gens; ++j)
        {
            order[j] = (j + ctx.here) % gens + 1;
        }
        if (ctx.here % 2 == 1)
        {
            std::reverse(order.begin(), order.end());
        }
        return order;
    }

    struct in_flight
    {
        hpx::future<data_type> all_reduce, broadcast, scatter, inclusive,
            exclusive;
        hpx::future<std::vector<data_type>> all_gather, all_to_all;
        hpx::future<void> barrier;
        hpx::future<affine_pair> affine_inclusive, affine_exclusive;
    };

    template <typename Backend>
    in_flight start_all(
        context const& ctx, Backend& b, std::size_t g, std::size_t root)
    {
        std::size_t const here = ctx.here;
        in_flight f;
        f.all_reduce = b.all_reduce(make_input(here, g, small_count),
            vector_adder_in_place{}, g);
        f.broadcast = b.broadcast(here == root ?
                make_input(root, g, small_count) :
                data_type{},
            root, g);
        f.all_gather = b.all_gather(make_input(here, g, small_count), g);
        f.scatter = b.scatter(here == root ?
                make_scatter_input(ctx.n, g, small_count) :
                std::vector<data_type>{},
            root, g);
        f.all_to_all =
            b.all_to_all(make_a2a_input(here, ctx.n, g, small_count), g);
        f.inclusive = b.inclusive_scan(
            make_input(here, g, small_count), vector_adder{}, g);
        f.exclusive = b.exclusive_scan(
            make_input(here, g, small_count), vector_adder{}, g);
        f.barrier = b.barrier(g);
        f.affine_inclusive =
            b.inclusive_scan(affine_for(here, g), affine_compose{}, 100 + g);
        f.affine_exclusive = b.exclusive_scan(
            affine_for(here, g), affine_init, affine_compose{}, 100 + g);
        return f;
    }

    inline bool check_all_results(
        context const& ctx, in_flight& f, std::size_t g, std::size_t root)
    {
        std::size_t const here = ctx.here;
        bool ok = check_sum(f.all_reduce.get(), ctx.n, g, small_count);
        ok = check_site(f.broadcast.get(), root, g, small_count) && ok;
        ok = check_all(f.all_gather.get(), ctx.n, g, small_count) && ok;
        ok = check_site(f.scatter.get(), here, g, small_count) && ok;
        ok = check_a2a(f.all_to_all.get(), here, ctx.n, g, small_count) && ok;
        ok = check_prefix_sum(f.inclusive.get(), here + 1, g, small_count) &&
            ok;
        ok = check_prefix_sum(f.exclusive.get(), here, g, small_count) && ok;
        f.barrier.get();
        ok = f.affine_inclusive.get() == expected_inclusive(here, g) && ok;
        ok = f.affine_exclusive.get() == expected_exclusive(here, g) && ok;
        return ok;
    }

    // reduce and gather with root 0 and root 1
    template <typename Backend>
    bool check_rooted(context const& ctx, Backend& b)
    {
        bool ok = true;
        for (std::size_t r = 0; r != (std::min) (ctx.n, std::size_t(2)); ++r)
        {
            std::size_t const g = 50 + r;
            auto sum = b.reduce(make_input(ctx.here, g, small_count),
                            vector_adder{}, r, g)
                           .get();
            auto all = b.gather(make_input(ctx.here, g, small_count), r, g)
                           .get();
            if (ctx.here == r)
            {
                ok = check_sum(sum, ctx.n, g, small_count) && ok;
                ok = check_all(all, ctx.n, g, small_count) && ok;
            }
        }
        return ok;
    }

    template <typename Backend>
    bool check_backend(context const& ctx, Backend& b)
    {
        auto const order = start_order(ctx);
        std::vector<in_flight> started;
        for (std::size_t const g : order)
        {
            started.push_back(start_all(ctx, b, g, g % ctx.n));
        }
        bool ok = true;
        for (std::size_t j = 0; j != order.size(); ++j)
        {
            ok = check_all_results(ctx, started[j], order[j],
                     order[j] % ctx.n) &&
                ok;
        }
        return check_rooted(ctx, b) && ok;
    }

    // 80 KiB values do not fit a 64 KiB shared memory slot and go by parcel.
    inline bool check_large_values(context const& ctx, backends::shm_backend& b)
    {
        constexpr std::size_t large_count = 20000;
        std::size_t const g = 200;
        std::size_t const root = ctx.n > 1 ? 1 : 0;

        auto sum = b.all_reduce(make_input(ctx.here, g, large_count),
                        vector_adder_in_place{}, g)
                       .get();
        bool ok = check_sum(sum, ctx.n, g, large_count);

        auto value = b.broadcast(ctx.here == root ?
                              make_input(root, g, large_count) :
                              data_type{},
                          root, g)
                         .get();
        ok = check_site(value, root, g, large_count) && ok;

        // 20 KiB per site fits a slot, but the gathered result does not
        auto all =
            b.all_gather(make_input(ctx.here, g + 1, 5000), g + 1).get();
        return check_all(all, ctx.n, g + 1, 5000) && ok;
    }
}    // namespace selftest_detail

inline bool selftest(context& ctx)
{
    using namespace selftest_detail;

    auto proto = make_proto_backend(ctx);
    ++ctx.block;
    auto shm = make_shm_backend(ctx, "shmp_rd2");
    ++ctx.block;

    bool ok = check_backend(ctx, proto);
    ok = check_backend(ctx, shm) && ok;
    ok = check_large_values(ctx, shm) && ok;

    auto const global =
        max_over_sites(ctx, "selftest_result", {ok ? 0.0 : 1.0});
    ++ctx.block;
    bool const all_ok = global[0] == 0.0;
    if (ctx.here == 0)
    {
        std::cout << "selftest (all 10 collectives, proto + untyped SHM + "
                     "non-commutative scan + >64KiB fallback), "
                  << ctx.n << " sites: " << (all_ok ? "OK" : "FAIL")
                  << std::endl;
    }
    return all_ok;
}
