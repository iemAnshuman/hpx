//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file exchange_ops.hpp
///
/// all_to_all and barrier over shared memory and node leaders.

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
        // 7. shm_all_to_all_op
        template <typename T>
        struct shm_all_to_all_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 7;
            using vec_type = std::vector<T>;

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
            vec_type values;
            std::vector<vec_type> in_rows;
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            std::vector<vec_type> out_rows;
            hpx::promise<vec_type> promise;
            std::atomic<bool> async_done{false};
            std::vector<vec_type> received_blocks;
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
                    shm_codec<vec_type>::try_encode(values, s);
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
                        values = shm_codec<vec_type>::decode(d);
                    }
                    d.ack.store(tag, std::memory_order_release);
                    if (!fallback)
                    {
                        return true;
                    }
                    at = phase::wait_local_fallback;
                    detail::start_with<vec_type>(c.local_comm,
                        47 + static_cast<std::uint64_t>(c.local_index) * 64,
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
                    values = HPX_MOVE(fallback_result);
                    return true;
                case phase::gather:
                {
                    if (got.empty())
                    {
                        in_rows.resize(c.local_count);
                        in_rows[0] = HPX_MOVE(values);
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
                            in_rows[i] = shm_codec<vec_type>::decode(s);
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
                        out_rows.assign(
                            c.local_count, vec_type(c.num_sites));
                        for (std::uint32_t src_li = 0; src_li != c.local_count;
                             ++src_li)
                        {
                            std::uint32_t const src_g = c.local_sites[src_li];
                            for (std::uint32_t dst_li = 0;
                                 dst_li != c.local_count; ++dst_li)
                            {
                                std::uint32_t const dst_g =
                                    c.local_sites[dst_li];
                                out_rows[dst_li][src_g] =
                                    HPX_MOVE(in_rows[src_li][dst_g]);
                            }
                        }
                        at = phase::publish_down;
                        return advance();
                    }
                    std::vector<shared_payload<vec_type>> send_blocks(c.nodes);
                    for (std::uint32_t d = 0; d != c.nodes; ++d)
                    {
                        auto const& dst_sites = c.node_sites[d];
                        vec_type block;
                        block.reserve(c.local_count * dst_sites.size());
                        for (std::uint32_t src_li = 0; src_li != c.local_count;
                             ++src_li)
                        {
                            for (std::uint32_t dst_g : dst_sites)
                            {
                                block.push_back(
                                    HPX_MOVE(in_rows[src_li][dst_g]));
                            }
                        }
                        send_blocks[d] =
                            shared_payload<vec_type>(HPX_MOVE(block));
                    }
                    shared_payload<vec_type> mine = send_blocks[c.node];
                    at = phase::between;
                    detail::start_with_parts<vec_type>(c.leaders, 27,
                        c.leaders.algorithms().all_to_all, HPX_MOVE(mine),
                        c.node, generation,
                        [this](std::vector<vec_type>&& blocks) {
                            received_blocks = HPX_MOVE(blocks);
                            async_done.store(true, std::memory_order_release);
                        },
                        HPX_MOVE(send_blocks));
                    [[fallthrough]];
                }
                case phase::between:
                {
                    if (!async_done.load(std::memory_order_acquire))
                    {
                        return false;
                    }
                    out_rows.assign(c.local_count, vec_type(c.num_sites));
                    for (std::uint32_t src_nd = 0; src_nd != c.nodes; ++src_nd)
                    {
                        auto const& src_sites = c.node_sites[src_nd];
                        vec_type& block = received_blocks[src_nd];
                        std::size_t idx = 0;
                        for (std::uint32_t src_g : src_sites)
                        {
                            for (std::uint32_t dst_li = 0;
                                 dst_li != c.local_count; ++dst_li)
                            {
                                out_rows[dst_li][src_g] = HPX_MOVE(block[idx++]);
                            }
                        }
                    }
                    received_blocks.clear();
                    at = phase::publish_down;
                    [[fallthrough]];
                }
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
                            shm_codec<vec_type>::try_encode(out_rows[i], d);
                        if (!fits)
                        {
                            d.bytes = 0;
                            d.flags = shm_flag_fallback;
                        }
                        d.seq.store(tag, std::memory_order_release);
                        if (!fits)
                        {
                            detail::start_with_void<vec_type>(c.local_comm,
                                47 + static_cast<std::uint64_t>(i) * 64,
                                c.local_comm.p2p_schedule(0, i),
                                shared_payload<vec_type>(HPX_MOVE(out_rows[i])),
                                {}, 0, generation, []() {});
                        }
                    }
                    values = HPX_MOVE(out_rows[0]);
                    return true;
                }
                }
                return false;
            }

            void complete() override
            {
                promise.set_value(HPX_MOVE(values));
            }
        };

        ///////////////////////////////////////////////////////////////////////
        // 10. shm_barrier_op
        struct shm_barrier_op final : shm_op_base
        {
            static constexpr std::uint64_t kind = 10;

            enum class phase : std::uint8_t
            {
                write,
                wait,
                gather,
                between,
                publish
            };

            std::shared_ptr<shm_state const> comm;
            std::uint64_t generation = 0;
            std::uint64_t tag = 0;
            phase at = phase::write;
            std::vector<std::uint8_t> got;
            std::uint32_t remaining = 0;
            hpx::promise<void> promise;
            std::atomic<bool> between_done{false};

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
                    s.bytes = 0;
                    s.flags = shm_flag_inline;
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
                    r.readers.fetch_add(1, std::memory_order_acq_rel);
                    return true;
                }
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
                            c.up_slot(i, generation, kind)
                                .ack.store(tag, std::memory_order_release);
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
                    detail::start_with_void<empty_payload>(c.leaders, 30,
                        c.leaders.algorithms().barrier,
                        shared_payload<empty_payload>(empty_payload{}), {},
                        c.node, generation, [this]() {
                            between_done.store(true, std::memory_order_release);
                        });
                    [[fallthrough]];
                }
                case phase::between:
                    if (!between_done.load(std::memory_order_acquire))
                    {
                        return false;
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
                    r.bytes = 0;
                    r.flags = shm_flag_inline;
                    r.expected_readers = c.local_count - 1;
                    r.readers.store(0, std::memory_order_relaxed);
                    r.seq.store(tag, std::memory_order_release);
                    return true;
                }
                }
                return false;
            }

            void complete() override
            {
                promise.set_value();
            }
        };
    }    // namespace detail
}    // namespace lowlevel
