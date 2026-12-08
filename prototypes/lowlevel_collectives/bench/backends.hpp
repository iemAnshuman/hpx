//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The four implementations the benchmark compares, behind one interface:
//   base_flat, base_hier  the existing HPX communicators
//   proto_rd2             the mailbox collectives over HPX parcels
//   shmp_*                shared memory in a node, parcels between nodes
//
// Each backend has the ten collectives as members. Rooted operations return
// an empty value on the other sites, so every member returns a future of a
// value and the timing loop handles all of them the same way.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/collectives.hpp>

#include <lowlevel/mailbox_collectives.hpp>
#include <lowlevel/shm_collectives.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace backends {

    using hpx::collectives::generation_arg;
    using hpx::collectives::root_site_arg;
    using hpx::collectives::this_site_arg;

    template <typename T>
    hpx::future<T> empty_when_done(hpx::future<void> done)
    {
        return done.then(hpx::launch::sync, [](hpx::future<void>&& f) {
            f.get();
            return T{};
        });
    }

    // The existing HPX communicators. Their root is fixed when they are
    // created, so the root argument of a member must match it.
    template <typename Communicator>
    class hpx_backend
    {
    public:
        hpx_backend(Communicator comm, std::size_t here, std::size_t root)
          : comm_(HPX_MOVE(comm))
          , here_(here)
          , root_(root)
        {
        }

        template <typename T, typename Op>
        hpx::future<T> all_reduce(T in, Op op, std::size_t gen)
        {
            return hpx::collectives::all_reduce(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> reduce(T in, Op op, std::size_t root, std::size_t gen)
        {
            HPX_ASSERT(root == root_);
            if (here_ == root)
            {
                return hpx::collectives::reduce_here(
                    comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
            }
            // the flat communicator takes no operation on the other sites
            if constexpr (std::is_same_v<Communicator,
                              hpx::collectives::communicator>)
            {
                return empty_when_done<T>(hpx::collectives::reduce_there(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen)));
            }
            else
            {
                return empty_when_done<T>(hpx::collectives::reduce_there(
                    comm_, HPX_MOVE(in), op, site(), generation_arg(gen)));
            }
        }

        template <typename T>
        hpx::future<T> broadcast(T in, std::size_t root, std::size_t gen)
        {
            HPX_ASSERT(root == root_);
            if (here_ == root)
            {
                return hpx::collectives::broadcast_to(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return hpx::collectives::broadcast_from<T>(
                comm_, site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_gather(T in, std::size_t gen)
        {
            return hpx::collectives::all_gather(
                comm_, HPX_MOVE(in), site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> gather(
            T in, std::size_t root, std::size_t gen)
        {
            HPX_ASSERT(root == root_);
            if (here_ == root)
            {
                return hpx::collectives::gather_here(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return empty_when_done<std::vector<T>>(
                hpx::collectives::gather_there(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen)));
        }

        template <typename T>
        hpx::future<T> scatter(
            std::vector<T> in, std::size_t root, std::size_t gen)
        {
            HPX_ASSERT(root == root_);
            if (here_ == root)
            {
                return hpx::collectives::scatter_to(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return hpx::collectives::scatter_from<T>(
                comm_, site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_to_all(
            std::vector<T> in, std::size_t gen)
        {
            return hpx::collectives::all_to_all(
                comm_, HPX_MOVE(in), site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> inclusive_scan(T in, Op op, std::size_t gen)
        {
            return hpx::collectives::inclusive_scan(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> exclusive_scan(T in, Op op, std::size_t gen)
        {
            return hpx::collectives::exclusive_scan(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        hpx::future<void> barrier(std::size_t gen)
        {
            return hpx::collectives::barrier(
                comm_, site(), generation_arg(gen));
        }

    private:
        this_site_arg site() const
        {
            return this_site_arg(here_);
        }

        Communicator comm_;
        std::size_t here_;
        std::size_t root_;
    };

    class proto_backend
    {
    public:
        proto_backend(lowlevel::communicator comm, std::size_t here)
          : comm_(HPX_MOVE(comm))
          , here_(here)
        {
        }

        template <typename T, typename Op>
        hpx::future<T> all_reduce(T in, Op op, std::size_t gen)
        {
            return lowlevel::all_reduce(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> reduce(T in, Op op, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::reduce_here(
                    comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
            }
            return empty_when_done<T>(lowlevel::reduce_there(comm_,
                HPX_MOVE(in), op, root_site_arg(root), site(),
                generation_arg(gen)));
        }

        template <typename T>
        hpx::future<T> broadcast(T in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::broadcast_to(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return lowlevel::broadcast_from<T>(
                comm_, root_site_arg(root), site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_gather(T in, std::size_t gen)
        {
            return lowlevel::all_gather(
                comm_, HPX_MOVE(in), site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> gather(
            T in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::gather_here(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return empty_when_done<std::vector<T>>(
                lowlevel::gather_there(comm_, HPX_MOVE(in),
                    root_site_arg(root), site(), generation_arg(gen)));
        }

        template <typename T>
        hpx::future<T> scatter(
            std::vector<T> in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::scatter_to(
                    comm_, HPX_MOVE(in), site(), generation_arg(gen));
            }
            return lowlevel::scatter_from<T>(
                comm_, root_site_arg(root), site(), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_to_all(
            std::vector<T> in, std::size_t gen)
        {
            return lowlevel::all_to_all(
                comm_, HPX_MOVE(in), site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> inclusive_scan(T in, Op op, std::size_t gen)
        {
            return lowlevel::inclusive_scan(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> exclusive_scan(T in, Op op, std::size_t gen)
        {
            return lowlevel::exclusive_scan(
                comm_, HPX_MOVE(in), op, site(), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> exclusive_scan(T in, T init, Op op, std::size_t gen)
        {
            return lowlevel::exclusive_scan(comm_, HPX_MOVE(in),
                HPX_MOVE(init), op, site(), generation_arg(gen));
        }

        hpx::future<void> barrier(std::size_t gen)
        {
            return lowlevel::barrier(comm_, site(), generation_arg(gen));
        }

    private:
        this_site_arg site() const
        {
            return this_site_arg(here_);
        }

        lowlevel::communicator comm_;
        std::size_t here_;
    };

    class shm_backend
    {
    public:
        shm_backend(lowlevel::shm_communicator comm, std::size_t here)
          : comm_(HPX_MOVE(comm))
          , here_(here)
        {
        }

        template <typename T, typename Op>
        hpx::future<T> all_reduce(T in, Op op, std::size_t gen)
        {
            return lowlevel::shm_all_reduce(
                comm_, HPX_MOVE(in), op, generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> reduce(T in, Op op, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::shm_reduce_here(
                    comm_, HPX_MOVE(in), op, generation_arg(gen));
            }
            return empty_when_done<T>(lowlevel::shm_reduce_there(comm_,
                HPX_MOVE(in), op, root_site_arg(root), generation_arg(gen)));
        }

        template <typename T>
        hpx::future<T> broadcast(T in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::shm_broadcast_to(
                    comm_, HPX_MOVE(in), generation_arg(gen));
            }
            return lowlevel::shm_broadcast_from<T>(
                comm_, root_site_arg(root), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_gather(T in, std::size_t gen)
        {
            return lowlevel::shm_all_gather(
                comm_, HPX_MOVE(in), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> gather(
            T in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::shm_gather_here(
                    comm_, HPX_MOVE(in), generation_arg(gen));
            }
            return empty_when_done<std::vector<T>>(lowlevel::shm_gather_there(
                comm_, HPX_MOVE(in), root_site_arg(root), generation_arg(gen)));
        }

        template <typename T>
        hpx::future<T> scatter(
            std::vector<T> in, std::size_t root, std::size_t gen)
        {
            if (here_ == root)
            {
                return lowlevel::shm_scatter_to(
                    comm_, HPX_MOVE(in), generation_arg(gen));
            }
            return lowlevel::shm_scatter_from<T>(
                comm_, root_site_arg(root), generation_arg(gen));
        }

        template <typename T>
        hpx::future<std::vector<T>> all_to_all(
            std::vector<T> in, std::size_t gen)
        {
            return lowlevel::shm_all_to_all(
                comm_, HPX_MOVE(in), generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> inclusive_scan(T in, Op op, std::size_t gen)
        {
            return lowlevel::shm_inclusive_scan(
                comm_, HPX_MOVE(in), op, generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> exclusive_scan(T in, Op op, std::size_t gen)
        {
            return lowlevel::shm_exclusive_scan(
                comm_, HPX_MOVE(in), op, generation_arg(gen));
        }

        template <typename T, typename Op>
        hpx::future<T> exclusive_scan(T in, T init, Op op, std::size_t gen)
        {
            return lowlevel::shm_exclusive_scan(comm_, HPX_MOVE(in),
                HPX_MOVE(init), op, generation_arg(gen));
        }

        hpx::future<void> barrier(std::size_t gen)
        {
            return lowlevel::shm_barrier(comm_, generation_arg(gen));
        }

    private:
        lowlevel::shm_communicator comm_;
        std::size_t here_;
    };
}    // namespace backends
