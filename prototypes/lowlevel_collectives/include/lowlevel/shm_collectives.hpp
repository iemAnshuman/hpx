//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file shm_collectives.hpp
///
/// Generalized untyped two-level asynchronous collectives (100% HPX-only):
///  - Intra-node: POSIX shared memory slots (up_slots, bcast_slots, down_slots)
///    with zero blocking .get() on the operation hot path and a single
///    type-erased progress engine per locality.
///  - Inter-node: HPX parcels among node leaders via mailbox_collectives.hpp.
///  - Automatic fallback: any payload larger than \a shm_capacity seamlessly
///    uses HPX parcels (per-node local_comm or full_comm) with zero size limit.
///
/// Supports all 10 communicator collectives on one untyped shm_communicator:
///   shm_all_reduce, shm_reduce_here / shm_reduce_there,
///   shm_broadcast_to / shm_broadcast_from,
///   shm_all_gather, shm_gather_here / shm_gather_there,
///   shm_scatter_to / shm_scatter_from, shm_all_to_all,
///   shm_inclusive_scan, shm_exclusive_scan, shm_barrier.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/collectives.hpp>

#include <lowlevel/mailbox_collectives.hpp>
#include <lowlevel/shm/broadcast_ops.hpp>
#include <lowlevel/shm/communicator.hpp>
#include <lowlevel/shm/detail.hpp>
#include <lowlevel/shm/exchange_ops.hpp>
#include <lowlevel/shm/gather_ops.hpp>
#include <lowlevel/shm/reduce_ops.hpp>
#include <lowlevel/shm/scan_ops.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace lowlevel {

    ///////////////////////////////////////////////////////////////////////////
    namespace detail {

        // Generations name the shared memory slots, so they must be explicit.
        inline void check_generation(
            hpx::collectives::generation_arg generation, char const* what)
        {
            if (generation.is_default() || generation.argument_ == 0)
            {
                throw std::invalid_argument(std::string(what) +
                    ": explicit non-zero generation required");
            }
        }

        // One site per node, or a value too large for a slot: use parcels.
        template <typename T>
        bool needs_parcels(shm_state const& st, T const& value)
        {
            return st.all_single_site ||
                shm_codec<T>::encoded_size_hint(value) > shm_capacity;
        }

        template <typename Op>
        std::unique_ptr<Op> make_op(std::shared_ptr<shm_state const> comm,
            hpx::collectives::generation_arg generation)
        {
            auto op = std::make_unique<Op>();
            op->comm = HPX_MOVE(comm);
            op->generation = generation.argument_;
            op->tag = make_shm_tag(generation.argument_, Op::kind);
            return op;
        }

        template <typename Op>
        auto submit(std::unique_ptr<Op> op)
        {
            auto f = op->promise.get_future();
            shm_engine::get().add(HPX_MOVE(op));
            return f;
        }

        template <typename T, typename F>
        hpx::move_only_function<T(T&&, T const&)> make_shm_reducer(F&& op)
        {
            return [op = HPX_FORWARD(F, op)](T&& a, T const& b) {
                return HPX_INVOKE(op, HPX_MOVE(a), b);
            };
        }
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    // 1. shm_all_reduce
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> shm_all_reduce(shm_communicator const& comm,
        T&& value, F&& op, hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_all_reduce");
        auto const& st = *comm.state();
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::all_reduce(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(F, op),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_all_reduce_op<value_type>>(
            comm.state(), generation);
        op_state->value = HPX_FORWARD(T, value);
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_all_reduce_op<value_type>::phase::gather :
            detail::shm_all_reduce_op<value_type>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_reducer = detail::make_reducer<value_type>(op);
        }
        op_state->reducer =
            detail::make_shm_reducer<value_type>(HPX_FORWARD(F, op));
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 2. shm_reduce_here / shm_reduce_there
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> shm_reduce_here(shm_communicator const& comm,
        T&& value, F&& op, hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_reduce_here");
        auto const& st = *comm.state();
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::reduce_here(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(F, op),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state =
            detail::make_op<detail::shm_reduce_op<value_type, true>>(
                comm.state(), generation);
        op_state->root_site = st.this_site;
        op_state->root_node = st.node;
        op_state->root_local = st.local_index;
        op_state->value = HPX_FORWARD(T, value);
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_reduce_op<value_type, true>::phase::gather :
            detail::shm_reduce_op<value_type, true>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_reducer = detail::make_reducer<value_type>(op);
        }
        op_state->reducer =
            detail::make_shm_reducer<value_type>(HPX_FORWARD(F, op));
        return detail::submit(HPX_MOVE(op_state));
    }

    template <typename T, typename F>
    hpx::future<void> shm_reduce_there(shm_communicator const& comm, T&& value,
        F&& op, hpx::collectives::root_site_arg root,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_reduce_there");
        auto const& st = *comm.state();
        std::uint32_t const rsite =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::reduce_there(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(F, op), root,
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state =
            detail::make_op<detail::shm_reduce_op<value_type, false>>(
                comm.state(), generation);
        op_state->root_site = rsite;
        op_state->root_node = st.site_to_node[rsite];
        op_state->root_local = st.site_to_local_index[rsite];
        op_state->value = HPX_FORWARD(T, value);
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_reduce_op<value_type, false>::phase::gather :
            detail::shm_reduce_op<value_type, false>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_reducer = detail::make_reducer<value_type>(op);
        }
        op_state->reducer =
            detail::make_shm_reducer<value_type>(HPX_FORWARD(F, op));
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 3. shm_broadcast_to / shm_broadcast_from
    template <typename T>
    hpx::future<std::decay_t<T>> shm_broadcast_to(shm_communicator const& comm,
        T&& value, hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_broadcast_to");
        auto const& st = *comm.state();
        if (st.all_single_site)
        {
            return lowlevel::broadcast_to(st.full_comm, HPX_FORWARD(T, value),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_broadcast_op<value_type>>(
            comm.state(), generation);
        op_state->root_site = st.this_site;
        op_state->root_node = st.node;
        op_state->root_local = st.local_index;
        op_state->value = HPX_FORWARD(T, value);
        if (st.local_index == 0)
        {
            if (st.nodes == 1)
            {
                op_state->at =
                    detail::shm_broadcast_op<value_type>::phase::publish;
            }
            else
            {
                op_state->at =
                    detail::shm_broadcast_op<value_type>::phase::between;
                op_state->start_leaders_bcast();
            }
        }
        else
        {
            op_state->at =
                detail::shm_broadcast_op<value_type>::phase::root_write_up;
        }
        return detail::submit(HPX_MOVE(op_state));
    }

    template <typename T>
    hpx::future<T> shm_broadcast_from(shm_communicator const& comm,
        hpx::collectives::root_site_arg root,
        hpx::collectives::generation_arg generation)
    {
        detail::check_generation(generation, "shm_broadcast_from");
        auto const& st = *comm.state();
        std::uint32_t const rsite =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        if (st.all_single_site)
        {
            return lowlevel::broadcast_from<T>(st.full_comm, root,
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_broadcast_op<T>>(
            comm.state(), generation);
        op_state->root_site = rsite;
        op_state->root_node = st.site_to_node[rsite];
        op_state->root_local = st.site_to_local_index[rsite];
        if (st.local_index == 0)
        {
            if (st.node == op_state->root_node)
            {
                op_state->at =
                    detail::shm_broadcast_op<T>::phase::leader_wait_root;
            }
            else
            {
                op_state->at = detail::shm_broadcast_op<T>::phase::between;
                op_state->start_leaders_bcast();
            }
        }
        else
        {
            op_state->at = detail::shm_broadcast_op<T>::phase::wait_bcast;
        }
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 4. shm_all_gather
    template <typename T>
    hpx::future<std::vector<std::decay_t<T>>> shm_all_gather(
        shm_communicator const& comm, T&& value,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_all_gather");
        auto const& st = *comm.state();
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::all_gather(st.full_comm, HPX_FORWARD(T, value),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_all_gather_op<value_type>>(
            comm.state(), generation);
        op_state->local_val = HPX_FORWARD(T, value);
        op_state->at = st.local_index == 0 ?
            detail::shm_all_gather_op<value_type>::phase::gather :
            detail::shm_all_gather_op<value_type>::phase::write;
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 5. shm_gather_here / shm_gather_there
    template <typename T>
    hpx::future<std::vector<std::decay_t<T>>> shm_gather_here(
        shm_communicator const& comm, T&& value,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_gather_here");
        auto const& st = *comm.state();
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::gather_here(st.full_comm, HPX_FORWARD(T, value),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state =
            detail::make_op<detail::shm_gather_op<value_type, true>>(
                comm.state(), generation);
        op_state->root_site = st.this_site;
        op_state->root_node = st.node;
        op_state->root_local = st.local_index;
        op_state->local_val = HPX_FORWARD(T, value);
        op_state->at = st.local_index == 0 ?
            detail::shm_gather_op<value_type, true>::phase::gather :
            detail::shm_gather_op<value_type, true>::phase::write;
        return detail::submit(HPX_MOVE(op_state));
    }

    template <typename T>
    hpx::future<void> shm_gather_there(shm_communicator const& comm, T&& value,
        hpx::collectives::root_site_arg root,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_gather_there");
        auto const& st = *comm.state();
        std::uint32_t const rsite =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        if (detail::needs_parcels(st, value))
        {
            return lowlevel::gather_there(st.full_comm, HPX_FORWARD(T, value),
                root, hpx::collectives::this_site_arg(st.this_site),
                generation);
        }

        auto op_state =
            detail::make_op<detail::shm_gather_op<value_type, false>>(
                comm.state(), generation);
        op_state->root_site = rsite;
        op_state->root_node = st.site_to_node[rsite];
        op_state->root_local = st.site_to_local_index[rsite];
        op_state->local_val = HPX_FORWARD(T, value);
        op_state->at = st.local_index == 0 ?
            detail::shm_gather_op<value_type, false>::phase::gather :
            detail::shm_gather_op<value_type, false>::phase::write;
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 6. shm_scatter_to / shm_scatter_from
    template <typename T>
    hpx::future<T> shm_scatter_to(shm_communicator const& comm,
        std::vector<T>&& values, hpx::collectives::generation_arg generation)
    {
        detail::check_generation(generation, "shm_scatter_to");
        auto const& st = *comm.state();
        if (values.size() != st.num_sites)
        {
            throw std::invalid_argument(
                "shm_scatter_to: values.size() != num_sites");
        }
        if (st.all_single_site)
        {
            return lowlevel::scatter_to(st.full_comm, HPX_MOVE(values),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_scatter_op<T>>(
            comm.state(), generation);
        op_state->root_site = st.this_site;
        op_state->root_node = st.node;
        op_state->root_local = st.local_index;
        op_state->all_values = HPX_MOVE(values);
        if (st.local_index == 0)
        {
            op_state->start_from_root_leader();
        }
        else
        {
            op_state->at = detail::shm_scatter_op<T>::phase::root_write_up;
        }
        return detail::submit(HPX_MOVE(op_state));
    }

    template <typename T>
    hpx::future<T> shm_scatter_from(shm_communicator const& comm,
        hpx::collectives::root_site_arg root,
        hpx::collectives::generation_arg generation)
    {
        detail::check_generation(generation, "shm_scatter_from");
        auto const& st = *comm.state();
        std::uint32_t const rsite =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        if (st.all_single_site)
        {
            return lowlevel::scatter_from<T>(st.full_comm, root,
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_scatter_op<T>>(
            comm.state(), generation);
        op_state->root_site = rsite;
        op_state->root_node = st.site_to_node[rsite];
        op_state->root_local = st.site_to_local_index[rsite];
        if (st.local_index == 0)
        {
            if (st.node == op_state->root_node)
            {
                op_state->at =
                    detail::shm_scatter_op<T>::phase::leader_wait_root;
            }
            else
            {
                op_state->start_non_root_leader();
            }
        }
        else
        {
            op_state->at = detail::shm_scatter_op<T>::phase::wait_down;
        }
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 7. shm_all_to_all
    template <typename T>
    hpx::future<std::vector<T>> shm_all_to_all(shm_communicator const& comm,
        std::vector<T>&& values, hpx::collectives::generation_arg generation)
    {
        detail::check_generation(generation, "shm_all_to_all");
        auto const& st = *comm.state();
        if (values.size() != st.num_sites)
        {
            throw std::invalid_argument(
                "shm_all_to_all: values.size() != num_sites");
        }
        if (detail::needs_parcels(st, values))
        {
            return lowlevel::all_to_all(st.full_comm, HPX_MOVE(values),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_all_to_all_op<T>>(
            comm.state(), generation);
        op_state->values = HPX_MOVE(values);
        op_state->at = st.local_index == 0 ?
            detail::shm_all_to_all_op<T>::phase::gather :
            detail::shm_all_to_all_op<T>::phase::write;
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 8. shm_inclusive_scan
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> shm_inclusive_scan(
        shm_communicator const& comm, T&& value, F&& op,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_inclusive_scan");
        auto const& st = *comm.state();
        // the scans need the sites of a node next to each other
        if (!st.nodes_contiguous || detail::needs_parcels(st, value))
        {
            return lowlevel::inclusive_scan(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(F, op),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_scan_op<value_type, true>>(
            comm.state(), generation);
        op_state->value = HPX_FORWARD(T, value);
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_scan_op<value_type, true>::phase::gather :
            detail::shm_scan_op<value_type, true>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_left_op =
                detail::make_left_reducer<value_type>(op);
        }
        op_state->op = [op = HPX_FORWARD(F, op)](
                           value_type const& a, value_type const& b) {
            return HPX_INVOKE(op, a, b);
        };
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 9. shm_exclusive_scan (without and with init)
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> shm_exclusive_scan(
        shm_communicator const& comm, T&& value, F&& op,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_exclusive_scan");
        auto const& st = *comm.state();
        // the scans need the sites of a node next to each other
        if (!st.nodes_contiguous || detail::needs_parcels(st, value))
        {
            return lowlevel::exclusive_scan(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(F, op),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_scan_op<value_type, false>>(
            comm.state(), generation);
        op_state->value = HPX_FORWARD(T, value);
        op_state->has_init = false;
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_scan_op<value_type, false>::phase::gather :
            detail::shm_scan_op<value_type, false>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_left_op =
                detail::make_left_reducer<value_type>(op);
        }
        op_state->op = [op = HPX_FORWARD(F, op)](
                           value_type const& a, value_type const& b) {
            return HPX_INVOKE(op, a, b);
        };
        return detail::submit(HPX_MOVE(op_state));
    }

    template <typename T, typename Init, typename F>
    hpx::future<std::decay_t<T>> shm_exclusive_scan(
        shm_communicator const& comm, T&& value, Init&& init, F&& op,
        hpx::collectives::generation_arg generation)
    {
        using value_type = std::decay_t<T>;
        detail::check_generation(generation, "shm_exclusive_scan");
        auto const& st = *comm.state();
        // the scans need the sites of a node next to each other
        if (!st.nodes_contiguous || detail::needs_parcels(st, value))
        {
            return lowlevel::exclusive_scan(st.full_comm, HPX_FORWARD(T, value),
                HPX_FORWARD(Init, init), HPX_FORWARD(F, op),
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state = detail::make_op<detail::shm_scan_op<value_type, false>>(
            comm.state(), generation);
        op_state->value = HPX_FORWARD(T, value);
        op_state->has_init = true;
        op_state->init_val = value_type(HPX_FORWARD(Init, init));
        bool const leader = st.local_index == 0;
        op_state->at = leader ?
            detail::shm_scan_op<value_type, false>::phase::gather :
            detail::shm_scan_op<value_type, false>::phase::write;
        if (leader && st.nodes > 1)
        {
            op_state->leader_left_op =
                detail::make_left_reducer<value_type>(op);
        }
        op_state->op = [op = HPX_FORWARD(F, op)](
                           value_type const& a, value_type const& b) {
            return HPX_INVOKE(op, a, b);
        };
        return detail::submit(HPX_MOVE(op_state));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 10. shm_barrier
    inline hpx::future<void> shm_barrier(shm_communicator const& comm,
        hpx::collectives::generation_arg generation)
    {
        detail::check_generation(generation, "shm_barrier");
        auto const& st = *comm.state();
        if (st.all_single_site)
        {
            return lowlevel::barrier(st.full_comm,
                hpx::collectives::this_site_arg(st.this_site), generation);
        }

        auto op_state =
            detail::make_op<detail::shm_barrier_op>(comm.state(), generation);
        op_state->at = st.local_index == 0 ?
            detail::shm_barrier_op::phase::gather :
            detail::shm_barrier_op::phase::write;
        return detail::submit(HPX_MOVE(op_state));
    }
}    // namespace lowlevel
