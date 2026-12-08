//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file broadcast_ops.hpp
///
/// broadcast and all_gather over shared memory and node leaders.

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
        // 3. shm_broadcast_op
        template <typename T>
        struct shm_broadcast_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 3;

            enum class phase : std::uint8_t
            {
                root_write_up,
                wait_bcast,
                wait_local_fallback,
                leader_wait_root,
                leader_wait_up_fallback,
                between,
                publish
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            std::uint32_t root_site = 0;
            std::uint32_t root_node = 0;
            std::uint32_t root_local = 0;
            phase at = phase::wait_bcast;
            T value{};
            hpx::promise<T> promise;
            std::atomic<bool> async_done{false};
            T async_result{};

            bool advance() override
            {
                shm_state const& c = *comm;
                switch (at)
                {
                case phase::root_write_up:
                {
                    // Non-leader root sends value up to local leader.
                    shm_slot& s = c.up_slot(c.local_index, generation, kind);
                    if (!shm_state::is_1to1_free(s))
                    {
                        return false;
                    }
                    if (!shm_codec<T>::try_encode(value, s))
                    {
                        s.bytes = 0;
                        s.flags = shm_flag_fallback;
                        s.seq.store(tag, std::memory_order_release);
                        // Push directly to local leader (site 0 of local_comm).
                        detail::start_with_void<T>(c.local_comm, 33,
                            c.local_comm.p2p_schedule(c.local_index, 0),
                            shared_payload<T>(value), {}, c.local_index,
                            generation, []() {});
                    }
                    else
                    {
                        s.seq.store(tag, std::memory_order_release);
                    }
                    at = phase::wait_bcast;
                    [[fallthrough]];
                }
                case phase::wait_bcast:
                {
                    shm_slot& r = c.bcast_slot(generation, kind);
                    if (r.seq.load(std::memory_order_acquire) != tag)
                    {
                        return false;
                    }
                    bool const fallback = r.flags == shm_flag_fallback;
                    if (!fallback && c.this_site != root_site)
                    {
                        value = shm_codec<T>::decode(r);
                    }
                    r.readers.fetch_add(1, std::memory_order_acq_rel);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<T>(c.local_comm, 43,
                        c.local_comm.broadcast_schedule(0), shared_payload<T>(),
                        {}, c.local_index, generation, [this](T&& res) {
                            async_result = HPX_MOVE(res);
                            async_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::wait_local_fallback:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    if (c.this_site != root_site)
                    {
                        value = HPX_MOVE(async_result);
                    }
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
                        detail::start_with<T>(c.local_comm, 33,
                            c.local_comm.p2p_schedule(root_local, 0),
                            shared_payload<T>(), {}, 0, generation,
                            [this](T&& res) {
                                async_result = HPX_MOVE(res);
                                async_done.store(
                                    true, std::memory_order_release);
                            });
                        return advance();
                    }
                    value = shm_codec<T>::decode(s);
                    s.ack.store(tag, std::memory_order_release);
                    if (c.nodes == 1)
                    {
                        at = phase::publish;
                        return advance();
                    }
                    at = phase::between;
                    start_leaders_bcast();
                    return advance();
                }
                case phase::leader_wait_up_fallback:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    value = HPX_MOVE(async_result);
                    async_done.store(false, std::memory_order_relaxed);
                    if (c.nodes == 1)
                    {
                        at = phase::publish;
                        return advance();
                    }
                    at = phase::between;
                    start_leaders_bcast();
                    [[fallthrough]];
                case phase::between:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    if (c.node != root_node)
                    {
                        value = HPX_MOVE(async_result);
                    }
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
                        detail::start_with_void<T>(c.local_comm, 43,
                            c.local_comm.broadcast_schedule(0),
                            shared_payload<T>(value), {}, 0, generation,
                            []() {});
                    }
                    return true;
                }
                }
                return false;
            }

            void start_leaders_bcast()
            {
                shm_state const& c = *comm;
                if (c.node == root_node)
                {
                    detail::start_with<T>(c.leaders, 23,
                        c.leaders.broadcast_schedule(root_node),
                        shared_payload<T>(value), {}, c.node, generation,
                        [this](T&&) {
                            async_done.store(true, std::memory_order_release);
                        });
                }
                else
                {
                    detail::start_with<T>(c.leaders, 23,
                        c.leaders.broadcast_schedule(root_node),
                        shared_payload<T>(), {}, c.node, generation,
                        [this](T&& res) {
                            async_result = HPX_MOVE(res);
                            async_done.store(true, std::memory_order_release);
                        });
                }
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(value));
            }
        };

        ///////////////////////////////////////////////////////////////////////
        // 4. shm_all_gather_op
        template <typename T>
        struct shm_all_gather_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 4;
            using vec_type = std::vector<T>;

            enum class phase : std::uint8_t
            {
                write,
                wait_bcast,
                wait_local_fallback,
                gather,
                between,
                publish
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            phase at = phase::write;
            T local_val{};
            vec_type local_vec;
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            vec_type result;
            hpx::promise<vec_type> promise;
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
                    at = phase::wait_bcast;
                    [[fallthrough]];
                }
                case phase::wait_bcast:
                {
                    shm_slot& r = c.bcast_slot(generation, kind);
                    if (r.seq.load(std::memory_order_acquire) != tag)
                    {
                        return false;
                    }
                    bool const fallback = r.flags == shm_flag_fallback;
                    if (!fallback)
                    {
                        result = shm_codec<vec_type>::decode(r);
                    }
                    r.readers.fetch_add(1, std::memory_order_acq_rel);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<vec_type>(c.local_comm, 44,
                        c.local_comm.broadcast_schedule(0),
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
                        at = phase::publish;
                        return advance();
                    }
                    at = phase::between;
                    detail::start_with_parts<vec_type>(c.leaders, 24,
                        c.leaders.algorithms().all_gather,
                        shared_payload<vec_type>(HPX_MOVE(local_vec)), c.node,
                        generation, [this](std::vector<vec_type>&& parts) {
                            leader_parts = HPX_MOVE(parts);
                            async_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::between:
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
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
                    bool const fits = shm_codec<vec_type>::try_encode(result, r);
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
                        detail::start_with_void<vec_type>(c.local_comm, 44,
                            c.local_comm.broadcast_schedule(0),
                            shared_payload<vec_type>(result), {}, 0, generation,
                            []() {});
                    }
                    return true;
                }
                }
                return false;
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(result));
            }
        };
    }    // namespace detail
}    // namespace lowlevel
