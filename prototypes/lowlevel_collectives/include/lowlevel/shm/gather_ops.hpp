//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file gather_ops.hpp
///
/// gather and scatter over shared memory and node leaders.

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
        // 5. shm_gather_op
        template <typename T, bool IsRoot>
        struct shm_gather_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 5;
            using vec_type = std::vector<T>;
            using result_type = std::conditional_t<IsRoot, vec_type, void>;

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
            T local_val{};
            vec_type local_vec;
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            vec_type result;
            hpx::promise<result_type> promise;
            std::atomic<bool> async_done{false};
            std::vector<vec_type> leader_parts;
            vec_type fallback_result;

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
                    shm_codec<T>::try_encode(local_val, s);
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
                        result = shm_codec<vec_type>::decode(d);
                    }
                    d.ack.store(tag, std::memory_order_release);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<vec_type>(c.local_comm, 45,
                        c.local_comm.p2p_schedule(0, c.local_index),
                        shared_payload<vec_type>(), {}, c.local_index,
                        generation, [this](vec_type&& res) {
                            fallback_result = HPX_MOVE(res);
                            async_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    result = HPX_MOVE(fallback_result);
                    return true;

                case phase::gather:
                {
                    if (got.empty())
                    {
                        local_vec.resize(c.local_count);
                        local_vec[0] = HPX_MOVE(local_val);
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
                            local_vec[i] = shm_codec<T>::decode(s);
                            s.ack.store(tag, std::memory_order_release);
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
                        result.resize(c.num_sites);
                        for (std::uint32_t i = 0; i != c.local_count; ++i)
                        {
                            result[c.local_sites[i]] = HPX_MOVE(local_vec[i]);
                        }
                        at = phase::publish_down;
                        return advance();
                    }
                    at = phase::between;
                    if (c.node == root_node)
                    {
                        detail::start_with_parts<vec_type>(c.leaders, 25,
                            c.leaders.gather_schedule(root_node),
                            shared_payload<vec_type>(HPX_MOVE(local_vec)),
                            c.node, generation,
                            [this](std::vector<vec_type>&& parts) {
                                leader_parts = HPX_MOVE(parts);
                                async_done.store(
                                    true, std::memory_order_release);
                            });
                    }
                    else
                    {
                        detail::start_with_void<vec_type>(c.leaders, 25,
                            c.leaders.gather_schedule(root_node),
                            shared_payload<vec_type>(HPX_MOVE(local_vec)), {},
                            c.node, generation, [this]() {
                                async_done.store(
                                    true, std::memory_order_release);
                            });
                    }
                    [[fallthrough]];
                }
                case phase::between:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    if (c.node != root_node)
                    {
                        return true;
                    }
                    result.resize(c.num_sites);
                    for (std::uint32_t nd = 0; nd != c.nodes; ++nd)
                    {
                        auto const& sites = c.node_sites[nd];
                        for (std::size_t j = 0; j != sites.size(); ++j)
                        {
                            result[sites[j]] = HPX_MOVE(leader_parts[nd][j]);
                        }
                    }
                    leader_parts.clear();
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
                    bool const fits = shm_codec<vec_type>::try_encode(result, d);
                    if (!fits)
                    {
                        d.bytes = 0;
                        d.flags = shm_flag_fallback;
                    }
                    d.seq.store(tag, std::memory_order_release);
                    if (!fits)
                    {
                        detail::start_with_void<vec_type>(c.local_comm, 45,
                            c.local_comm.p2p_schedule(0, root_local),
                            shared_payload<vec_type>(HPX_MOVE(result)), {}, 0,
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
                    promise.set_value(HPX_MOVE(result));
                }
                else
                {
                    promise.set_value();
                }
            }
        };

        ///////////////////////////////////////////////////////////////////////
        // 6. shm_scatter_op
        template <typename T>
        struct shm_scatter_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 6;
            using vec_type = std::vector<T>;

            enum class phase : std::uint8_t
            {
                root_write_up,
                wait_down,
                wait_local_fallback,
                leader_wait_root,
                leader_wait_up_fallback,
                between,
                publish_down
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            std::uint32_t root_site = 0;
            std::uint32_t root_node = 0;
            std::uint32_t root_local = 0;
            phase at = phase::wait_down;
            vec_type all_values;
            vec_type node_values;
            T value{};
            hpx::promise<T> promise;
            std::atomic<bool> async_done{false};
            vec_type async_vec;
            T async_val{};

            bool advance() override
            {
                shm_state const& c = *comm;
                switch (at)
                {
                case phase::root_write_up:
                {
                    shm_slot& s = c.up_slot(c.local_index, generation, kind);
                    if (!shm_state::is_1to1_free(s))
                    {
                        return false;
                    }
                    value = all_values[root_site];
                    if (!shm_codec<vec_type>::try_encode(all_values, s))
                    {
                        s.bytes = 0;
                        s.flags = shm_flag_fallback;
                        s.seq.store(tag, std::memory_order_release);
                        detail::start_with_void<vec_type>(c.local_comm, 36,
                            c.local_comm.p2p_schedule(c.local_index, 0),
                            shared_payload<vec_type>(HPX_MOVE(all_values)), {},
                            c.local_index, generation, []() {});
                    }
                    else
                    {
                        s.seq.store(tag, std::memory_order_release);
                    }
                    return true;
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
                        46 + static_cast<std::uint64_t>(c.local_index) * 64,
                        c.local_comm.p2p_schedule(0, c.local_index),
                        shared_payload<T>(), {}, c.local_index, generation,
                        [this](T&& res) {
                            async_val = HPX_MOVE(res);
                            async_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(async_val);
                    return true;

                case phase::leader_wait_root:
                {
                    shm_slot& s = c.up_slot(root_local, generation, kind);
                    if (s.seq.load(std::memory_order_acquire) != tag)
                    {
                        return false;
                    }
                    if (s.flags == shm_flag_fallback)
                    {
                        s.ack.store(tag, std::memory_order_release);
                        at = phase::leader_wait_up_fallback;
                        detail::start_with<vec_type>(c.local_comm, 36,
                            c.local_comm.p2p_schedule(root_local, 0),
                            shared_payload<vec_type>(), {}, 0, generation,
                            [this](vec_type&& res) {
                                async_vec = HPX_MOVE(res);
                                async_done.store(
                                    true, std::memory_order_release);
                            });
                        return advance();
                    }
                    all_values = shm_codec<vec_type>::decode(s);
                    s.ack.store(tag, std::memory_order_release);
                    start_from_root_leader();
                    return advance();
                }
                case phase::leader_wait_up_fallback:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    all_values = HPX_MOVE(async_vec);
                    async_done.store(false, std::memory_order_relaxed);
                    start_from_root_leader();
                    return advance();

                case phase::between:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    if (c.node != root_node)
                    {
                        node_values = HPX_MOVE(async_vec);
                    }
                    at = phase::publish_down;
                    [[fallthrough]];
                case phase::publish_down:
                {
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        if (c.node == root_node && i == root_local)
                        {
                            continue;
                        }
                        if (!shm_state::is_1to1_free(
                                c.down_slot(i, generation, kind)))
                        {
                            return false;
                        }
                    }
                    for (std::uint32_t i = 1; i != c.local_count; ++i)
                    {
                        if (c.node == root_node && i == root_local)
                        {
                            continue;
                        }
                        shm_slot& d = c.down_slot(i, generation, kind);
                        bool const fits =
                            shm_codec<T>::try_encode(node_values[i], d);
                        if (!fits)
                        {
                            d.bytes = 0;
                            d.flags = shm_flag_fallback;
                        }
                        d.seq.store(tag, std::memory_order_release);
                        if (!fits)
                        {
                            detail::start_with_void<T>(c.local_comm,
                                46 + static_cast<std::uint64_t>(i) * 64,
                                c.local_comm.p2p_schedule(0, i),
                                shared_payload<T>(node_values[i]), {}, 0,
                                generation, []() {});
                        }
                    }
                    value = HPX_MOVE(node_values[0]);
                    return true;
                }
                }
                return false;
            }

            void start_from_root_leader()
            {
                shm_state const& c = *comm;
                if (c.nodes == 1)
                {
                    node_values.resize(c.local_count);
                    for (std::uint32_t i = 0; i != c.local_count; ++i)
                    {
                        node_values[i] = HPX_MOVE(all_values[c.local_sites[i]]);
                    }
                    all_values.clear();
                    at = phase::publish_down;
                    return;
                }
                std::vector<shared_payload<vec_type>> slices(c.nodes);
                for (std::uint32_t nd = 0; nd != c.nodes; ++nd)
                {
                    vec_type slice;
                    slice.reserve(c.node_sites[nd].size());
                    for (std::uint32_t s : c.node_sites[nd])
                    {
                        slice.push_back(HPX_MOVE(all_values[s]));
                    }
                    if (nd == c.node)
                    {
                        node_values = HPX_MOVE(slice);
                        slices[nd] = shared_payload<vec_type>(vec_type{});
                    }
                    else
                    {
                        slices[nd] = shared_payload<vec_type>(HPX_MOVE(slice));
                    }
                }
                all_values.clear();
                at = phase::between;
                shared_payload<vec_type> mine = slices[c.node];
                detail::start_with<vec_type>(c.leaders, 26,
                    c.leaders.scatter_schedule(root_node), HPX_MOVE(mine), {},
                    c.node, generation,
                    [this](vec_type&&) {
                        async_done.store(true, std::memory_order_release);
                    },
                    HPX_MOVE(slices));
            }

            void start_non_root_leader()
            {
                shm_state const& c = *comm;
                at = phase::between;
                detail::start_with<vec_type>(c.leaders, 26,
                    c.leaders.scatter_schedule(root_node),
                    shared_payload<vec_type>(), {}, c.node, generation,
                    [this](vec_type&& res) {
                        async_vec = HPX_MOVE(res);
                        async_done.store(true, std::memory_order_release);
                    });
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(value));
            }
        };
    }    // namespace detail
}    // namespace lowlevel
