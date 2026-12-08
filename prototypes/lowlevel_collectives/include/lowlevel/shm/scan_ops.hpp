//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file scan_ops.hpp
///
/// inclusive and exclusive scan over shared memory and node leaders.

#pragma once

#include <lowlevel/shm/detail.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace lowlevel {

    namespace detail {

        ///////////////////////////////////////////////////////////////////////
        // 8 & 9. shm_scan_op (inclusive, exclusive without init, exclusive with init)
        template <typename T, bool Inclusive>
        struct shm_scan_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = Inclusive ? 8 : 9;
            using reducer_type =
                hpx::move_only_function<T(T const&, T const&)>;
            using leader_reducer_type = typename op_state<T>::reducer_type;

            enum class phase : std::uint8_t
            {
                write,
                wait_down,
                wait_local_fallback,
                gather,
                between,
                publish_down
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            phase at = phase::write;
            T value{};
            bool has_init = false;
            T init_val{};
            std::vector<T> local_vals;
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            std::vector<T> out_vals;
            reducer_type op;
            leader_reducer_type leader_left_op;
            hpx::promise<T> promise;
            std::atomic<bool> between_done{false};
            T node_prefix{};

            bool advance() override
            {
                shm_state const& c = *comm;
                switch (at)
                {
                case phase::write:
                {
                    shm_slot& s = c.up_slot(c.local_index, generation, kind);
                    if (!shm_state::is_1to1_free(s))
                    {
                        return false;
                    }
                    shm_codec<T>::try_encode(value, s);
                    s.seq.store(tag, std::memory_order_release);
                    at = phase::wait_down;
                    [[fallthrough]];
                }
                case phase::wait_down:
                {
                    shm_slot& d = c.down_slot(c.local_index, generation, kind);
                    if (d.seq.load(std::memory_order_acquire) != tag)
                    {
                        return false;
                    }
                    bool const fallback = d.flags == shm_flag_fallback;
                    if (!fallback)
                    {
                        value = shm_codec<T>::decode(d);
                    }
                    d.ack.store(tag, std::memory_order_release);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<T>(c.local_comm,
                        (Inclusive ? 48 : 49) +
                            static_cast<std::uint64_t>(c.local_index) * 64,
                        c.local_comm.p2p_schedule(0, c.local_index),
                        shared_payload<T>(), {}, c.local_index, generation,
                        [this](T&& res) {
                            node_prefix = HPX_MOVE(res);
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(node_prefix);
                    return true;
                case phase::gather:
                {
                    if (got.empty())
                    {
                        local_vals.resize(c.local_count);
                        local_vals[0] = HPX_MOVE(value);
                        got.assign(c.local_count, 0);
                        remaining = c.local_count - 1;
                    }
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        if (!got[i] &&
                            c.up_slot(i, generation, kind)
                                    .seq.load(std::memory_order_acquire) == tag)
                        {
                            shm_slot& s = c.up_slot(i, generation, kind);
                            local_vals[i] = shm_codec<T>::decode(s);
                            s.ack.store(tag, std::memory_order_release);
                            got[i] = 1;
                            --remaining;
                        }
                    }
                    if (remaining != 0)
                    {
                        return false;
                    }
                    T node_total = local_vals[0];
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        node_total = op(node_total, local_vals[i]);
                    }
                    if (c.nodes == 1)
                    {
                        build_outputs(false);
                        at = phase::publish_down;
                        return advance();
                    }
                    T start_val = (!Inclusive && has_init && c.node == 0) ?
                        op(init_val, node_total) :
                        HPX_MOVE(node_total);
                    at = phase::between;
                    detail::start_with<T>(c.leaders, Inclusive ? 28 : 29,
                        c.leaders.algorithms().exclusive_scan,
                        shared_payload<T>(HPX_MOVE(start_val)),
                        HPX_MOVE(leader_left_op), c.node, generation,
                        [this](T&& res) {
                            node_prefix = HPX_MOVE(res);
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::between:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    build_outputs(c.node > 0);
                    at = phase::publish_down;
                    [[fallthrough]];
                case phase::publish_down:
                {
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        if (!shm_state::is_1to1_free(
                                c.down_slot(i, generation, kind)))
                        {
                            return false;
                        }
                    }
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        shm_slot& d = c.down_slot(i, generation, kind);
                        bool const fits =
                            shm_codec<T>::try_encode(out_vals[i], d);
                        if (!fits)
                        {
                            d.bytes = 0;
                            d.flags = shm_flag_fallback;
                        }
                        d.seq.store(tag, std::memory_order_release);
                        if (!fits)
                        {
                            detail::start_with_void<T>(c.local_comm,
                                (Inclusive ? 48 : 49) +
                                    static_cast<std::uint64_t>(i) * 64,
                                c.local_comm.p2p_schedule(0, i),
                                shared_payload<T>(HPX_MOVE(out_vals[i])), {}, 0,
                                generation, []() {});
                        }
                    }
                    value = HPX_MOVE(out_vals[0]);
                    return true;
                }
                }
                return false;
            }

            void build_outputs(bool has_node_prefix)
            {
                shm_state const& c = *comm;
                out_vals.resize(c.local_count);
                if constexpr (Inclusive)
                {
                    out_vals[0] = has_node_prefix ?
                        op(node_prefix, local_vals[0]) :
                        local_vals[0];
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        out_vals[i] = op(out_vals[i - 1], local_vals[i]);
                    }
                }
                else
                {
                    if (has_node_prefix)
                    {
                        out_vals[0] = HPX_MOVE(node_prefix);
                        for (std::uint32_t i = 1; i != c.local_count; ++i)
                        {
                            out_vals[i] = op(out_vals[i - 1], local_vals[i - 1]);
                        }
                    }
                    else if (has_init)
                    {
                        out_vals[0] = HPX_MOVE(init_val);
                        for (std::uint32_t i = 1; i != c.local_count; ++i)
                        {
                            out_vals[i] = op(out_vals[i - 1], local_vals[i - 1]);
                        }
                    }
                    else
                    {
                        out_vals[0] = T{};
                        if (c.local_count > 1)
                        {
                            out_vals[1] = local_vals[0];
                            for (std::uint32_t i = 2; i != c.local_count; ++i)
                            {
                                out_vals[i] =
                                    op(out_vals[i - 1], local_vals[i - 1]);
                            }
                        }
                    }
                }
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(value));
            }
        };
    }    // namespace detail
}    // namespace lowlevel
