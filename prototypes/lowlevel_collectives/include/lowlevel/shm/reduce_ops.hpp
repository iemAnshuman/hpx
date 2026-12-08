//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file reduce_ops.hpp
///
/// all_reduce and reduce over shared memory and node leaders.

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
        // 1. shm_all_reduce_op
        template <typename T>
        struct shm_all_reduce_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 1;
            using reducer_type = hpx::move_only_function<T(T&&, T const&)>;
            using leader_reducer_type = typename op_state<T>::reducer_type;

            enum class phase : std::uint8_t
            {
                write,
                wait,
                wait_local_fallback,
                gather,
                between,
                publish
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            phase at = phase::write;
            T value{};
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            reducer_type reducer;
            leader_reducer_type leader_reducer;
            hpx::promise<T> promise;
            std::atomic<bool> between_done{false};
            T between_result{};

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
                    at = phase::wait;
                    [[fallthrough]];
                }
                case phase::wait:
                {
                    shm_slot& r = c.bcast_slot(generation, kind);
                    if (r.seq.load(std::memory_order_acquire) != tag)
                    {
                        return false;
                    }
                    bool const fallback = r.flags == shm_flag_fallback;
                    if (!fallback)
                    {
                        value = shm_codec<T>::decode(r);
                    }
                    r.readers.fetch_add(1, std::memory_order_acq_rel);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<T>(c.local_comm, 41,
                        c.local_comm.broadcast_schedule(0), shared_payload<T>(),
                        {}, c.local_index, generation, [this](T&& res) {
                            between_result = HPX_MOVE(res);
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(between_result);
                    return true;
                case phase::gather:
                {
                    if (got.empty() && c.local_count > 1)
                    {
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
                            T incoming = shm_codec<T>::decode(s);
                            s.ack.store(tag, std::memory_order_release);
                            value = reducer(HPX_MOVE(value), incoming);
                            got[i] = 1;
                            --remaining;
                        }
                    }
                    if (remaining != 0)
                    {
                        return false;
                    }
                    if (c.nodes == 1)
                    {
                        at = phase::publish;
                        return advance();
                    }
                    at = phase::between;
                    detail::start_with<T>(c.leaders, 21,
                        c.leaders.algorithms().all_reduce,
                        shared_payload<T>(HPX_MOVE(value)),
                        HPX_MOVE(leader_reducer), c.node, generation,
                        [this](T&& res) {
                            between_result = HPX_MOVE(res);
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::between:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(between_result);
                    at = phase::publish;
                    [[fallthrough]];
                case phase::publish:
                {
                    if (c.local_count == 1)
                    {
                        return true;
                    }
                    shm_slot& r = c.bcast_slot(generation, kind);
                    if (!shm_state::is_bcast_free(r))
                    {
                        return false;
                    }
                    bool const fits = shm_codec<T>::try_encode(value, r);
                    if (!fits)
                    {
                        r.bytes = 0;
                        r.flags = shm_flag_fallback;
                    }
                    r.expected_readers = c.local_count - 1;
                    r.readers.store(0, std::memory_order_relaxed);
                    r.seq.store(tag, std::memory_order_release);
                    if (!fits)
                    {
                        detail::start_with_void<T>(c.local_comm, 41,
                            c.local_comm.broadcast_schedule(0),
                            shared_payload<T>(value), {}, 0, generation,
                            []() {});
                    }
                    return true;
                }
                }
                return false;
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(value));
            }
        };

        ///////////////////////////////////////////////////////////////////////
        // 2. shm_reduce_op (handles both reduce_here<T> and reduce_there<void>)
        template <typename T, bool IsRoot>
        struct shm_reduce_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 2;
            using result_type = std::conditional_t<IsRoot, T, void>;
            using reducer_type = hpx::move_only_function<T(T&&, T const&)>;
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
            std::uint32_t root_site = 0;
            std::uint32_t root_node = 0;
            std::uint32_t root_local = 0;
            phase at = phase::write;
            T value{};
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            reducer_type reducer;
            leader_reducer_type leader_reducer;
            hpx::promise<result_type> promise;
            std::atomic<bool> between_done{false};
            T between_result{};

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
                    if constexpr (!IsRoot)
                    {
                        return true;
                    }
                    else
                    {
                        at = phase::wait_down;
                        [[fallthrough]];
                    }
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
                    detail::start_with<T>(c.local_comm, 42,
                        c.local_comm.p2p_schedule(0, c.local_index),
                        shared_payload<T>(), {}, c.local_index, generation,
                        [this](T&& res) {
                            between_result = HPX_MOVE(res);
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(between_result);
                    return true;
                case phase::gather:
                {
                    if (got.empty() && c.local_count > 1)
                    {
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
                            T incoming = shm_codec<T>::decode(s);
                            s.ack.store(tag, std::memory_order_release);
                            value = reducer(HPX_MOVE(value), incoming);
                            got[i] = 1;
                            --remaining;
                        }
                    }
                    if (remaining != 0)
                    {
                        return false;
                    }
                    if (c.nodes == 1)
                    {
                        at = phase::publish_down;
                        return advance();
                    }
                    at = phase::between;
                    if (c.node == root_node)
                    {
                        detail::start_with<T>(c.leaders, 22,
                            c.leaders.reduce_schedule(root_node),
                            shared_payload<T>(HPX_MOVE(value)),
                            HPX_MOVE(leader_reducer), c.node, generation,
                            [this](T&& res) {
                                between_result = HPX_MOVE(res);
                                between_done.store(
                                    true, std::memory_order_release);
                            });
                    }
                    else
                    {
                        detail::start_with_void<T>(c.leaders, 22,
                            c.leaders.reduce_schedule(root_node),
                            shared_payload<T>(HPX_MOVE(value)),
                            HPX_MOVE(leader_reducer), c.node, generation,
                            [this]() {
                                between_done.store(
                                    true, std::memory_order_release);
                            });
                    }
                    [[fallthrough]];
                }
                case phase::between:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    if (c.node != root_node)
                    {
                        return true;
                    }
                    value = HPX_MOVE(between_result);
                    at = phase::publish_down;
                    [[fallthrough]];
                case phase::publish_down:
                {
                    if (root_local == 0)
                    {
                        return true;
                    }
                    shm_slot& d = c.down_slot(root_local, generation, kind);
                    if (!shm_state::is_1to1_free(d))
                    {
                        return false;
                    }
                    bool const fits = shm_codec<T>::try_encode(value, d);
                    if (!fits)
                    {
                        d.bytes = 0;
                        d.flags = shm_flag_fallback;
                    }
                    d.seq.store(tag, std::memory_order_release);
                    if (!fits)
                    {
                        detail::start_with_void<T>(c.local_comm, 42,
                            c.local_comm.p2p_schedule(0, root_local),
                            shared_payload<T>(HPX_MOVE(value)), {}, 0,
                            generation, []() {});
                    }
                    return true;
                }
                }
                return false;
            }

            void complete() override
            {
                if constexpr (IsRoot)
                {
                    promise.set_value(HPX_MOVE(value));
                }
                else
                {
                    promise.set_value();
                }
            }
        };
    }    // namespace detail
}    // namespace lowlevel
