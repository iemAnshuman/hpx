//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file mailbox_collectives.hpp
///
/// Generalized server-less asynchronous collectives on a single schedule /
/// mailbox executor supporting all 10 communicator collectives:
///   all_reduce, reduce, broadcast, all_gather, gather, scatter, all_to_all,
///   inclusive_scan, exclusive_scan, barrier.
///
/// Three independent parts:
///  - transport: fire-and-forget direct action (\a deliver_action) on HPX
///    parcels.
///  - schedule: the algorithm is data. A \a schedule holds one \a program
///    (a list of \a step) per site.
///  - executor: \a op_state runs one program as a non-blocking state machine.
///    It never calls .get() or suspends an HPX thread.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/collectives.hpp>

#include <lowlevel/payload.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lowlevel {

    ///////////////////////////////////////////////////////////////////////////
    // Schedule: the algorithm as data

    /// What a site does with the messages a step receives.
    enum class combine : std::uint8_t
    {
        none,           ///< the step receives nothing
        barrier,        ///< receive sync message(s), ignore payload
        reduce,         ///< fold incoming into acc (commutative/associative)
        reduce_left,    ///< fold incoming on the left: acc = op(incoming, acc)
        replace,        ///< incoming becomes the accumulator
        place           ///< store incoming at parts_[sender]
    };

    /// One step of a site: send the accumulator (or per-peer send_parts_[peer]
    /// when \a send_per_peer is true) to \a send_to, then absorb one message
    /// from every site in \a recv_from. Messages carry \a round as a tag.
    /// At one site, no two receiving steps share a round.
    struct step
    {
        std::uint32_t round = 0;
        combine how = combine::none;
        std::vector<std::uint32_t> send_to;
        std::vector<std::uint32_t> recv_from;
        bool send_per_peer = false;
    };

    using program = std::vector<step>;
    using schedule = std::vector<program>;    // one program per site

    /// all_reduce by recursive multiplying.
    inline schedule recursive_multiplying(std::uint32_t n, std::uint32_t radix)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }

        radix = (std::max) (radix, std::uint32_t(2));
        bool const single_round = radix >= n;

        std::uint32_t core = 1;
        std::uint32_t digits = 0;
        if (single_round)
        {
            core = n;
            digits = 1;
        }
        else
        {
            while (core * radix <= n)
            {
                core *= radix;
                ++digits;
            }
        }

        std::uint32_t round = 0;
        if (core < n)
        {
            for (std::uint32_t e = core; e != n; ++e)
            {
                s[e].push_back(step{round, combine::none, {e % core}, {}});
            }
            for (std::uint32_t c = 0; c != core; ++c)
            {
                step st{round, combine::reduce, {}, {}};
                for (std::uint32_t e = core + c; e < n; e += core)
                {
                    st.recv_from.push_back(e);
                }
                if (!st.recv_from.empty())
                {
                    s[c].push_back(HPX_MOVE(st));
                }
            }
            ++round;
        }

        std::uint32_t stride = 1;
        std::uint32_t const group = single_round ? n : radix;
        for (std::uint32_t d = 0; d != digits; ++d)
        {
            for (std::uint32_t i = 0; i != core; ++i)
            {
                std::uint32_t const digit = (i / stride) % group;
                std::uint32_t const base = i - digit * stride;

                step st{round, combine::reduce, {}, {}};
                for (std::uint32_t v = 0; v != group; ++v)
                {
                    if (v != digit)
                    {
                        st.send_to.push_back(base + v * stride);
                        st.recv_from.push_back(base + v * stride);
                    }
                }
                s[i].push_back(HPX_MOVE(st));
            }
            stride *= group;
            ++round;
        }

        if (core < n)
        {
            for (std::uint32_t c = 0; c != core; ++c)
            {
                step st{round, combine::none, {}, {}};
                for (std::uint32_t e = core + c; e < n; e += core)
                {
                    st.send_to.push_back(e);
                }
                if (!st.send_to.empty())
                {
                    s[c].push_back(HPX_MOVE(st));
                }
            }
            for (std::uint32_t e = core; e != n; ++e)
            {
                s[e].push_back(step{round, combine::replace, {}, {e % core}});
            }
        }
        return s;
    }

    /// Parent array of a binomial tree rooted at \a root.
    inline std::vector<std::uint32_t> binomial_parents(
        std::uint32_t n, std::uint32_t root = 0)
    {
        std::vector<std::uint32_t> parents(n, root);
        for (std::uint32_t pos = 1; pos < n; ++pos)
        {
            parents[(pos + root) % n] = ((pos & (pos - 1)) + root) % n;
        }
        return parents;
    }

    namespace detail {

        inline std::vector<std::vector<std::uint32_t>> children_of(
            std::vector<std::uint32_t> const& parents)
        {
            auto const n = static_cast<std::uint32_t>(parents.size());
            std::vector<std::vector<std::uint32_t>> children(n);
            for (std::uint32_t i = 0; i != n; ++i)
            {
                if (parents[i] != i)
                {
                    children[parents[i]].push_back(i);
                }
            }
            for (std::uint32_t i = 0; i != n; ++i)
            {
                std::sort(children[i].begin(), children[i].end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                        return (a + n - i) % n > (b + n - i) % n;
                    });
            }
            return children;
        }
    }    // namespace detail

    /// all_reduce on a tree: reduce to the root, then send the result down.
    inline schedule tree_all_reduce(std::vector<std::uint32_t> const& parents)
    {
        auto const n = static_cast<std::uint32_t>(parents.size());
        auto const children = detail::children_of(parents);

        schedule s(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            if (!children[i].empty())
            {
                s[i].push_back(step{0, combine::reduce, {}, children[i]});
            }
            if (parents[i] != i)
            {
                s[i].push_back(step{0, combine::none, {parents[i]}, {}});
                s[i].push_back(step{1, combine::replace, {}, {parents[i]}});
            }
            if (!children[i].empty())
            {
                s[i].push_back(step{1, combine::none, children[i], {}});
            }
        }
        return s;
    }

    /// reduce on a tree: upward half only; leaves finish after sending.
    inline schedule tree_reduce(std::vector<std::uint32_t> const& parents)
    {
        auto const n = static_cast<std::uint32_t>(parents.size());
        auto const children = detail::children_of(parents);

        schedule s(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            if (!children[i].empty())
            {
                s[i].push_back(step{0, combine::reduce, {}, children[i]});
            }
            if (parents[i] != i)
            {
                s[i].push_back(step{0, combine::none, {parents[i]}, {}});
            }
        }
        return s;
    }

    /// broadcast on a tree, from its root.
    inline schedule tree_broadcast(std::vector<std::uint32_t> const& parents)
    {
        auto const n = static_cast<std::uint32_t>(parents.size());
        auto const children = detail::children_of(parents);

        schedule s(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            if (parents[i] != i)
            {
                s[i].push_back(step{0, combine::replace, {}, {parents[i]}});
            }
            if (!children[i].empty())
            {
                s[i].push_back(step{0, combine::none, children[i], {}});
            }
        }
        return s;
    }

    /// all_gather in one round: every site sends its value to every other site.
    inline schedule all_pairs_gather(std::uint32_t n)
    {
        schedule s(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            step st{0, combine::place, {}, {}};
            for (std::uint32_t j = 0; j != n; ++j)
            {
                if (j != i)
                {
                    st.send_to.push_back(j);
                    st.recv_from.push_back(j);
                }
            }
            if (!st.send_to.empty())
            {
                s[i].push_back(HPX_MOVE(st));
            }
        }
        return s;
    }

    /// gather in one round: every non-root sends directly to \a root.
    inline schedule star_gather(std::uint32_t n, std::uint32_t root = 0)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }
        step root_st{0, combine::place, {}, {}};
        for (std::uint32_t i = 0; i != n; ++i)
        {
            if (i != root)
            {
                s[i].push_back(step{0, combine::none, {root}, {}});
                root_st.recv_from.push_back(i);
            }
        }
        s[root].push_back(HPX_MOVE(root_st));
        return s;
    }

    /// scatter in one round: \a root sends send_parts_[peer] to each peer.
    inline schedule star_scatter(std::uint32_t n, std::uint32_t root = 0)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }
        step root_st{0, combine::none, {}, {}, /*send_per_peer=*/true};
        for (std::uint32_t i = 0; i != n; ++i)
        {
            if (i != root)
            {
                root_st.send_to.push_back(i);
                s[i].push_back(step{0, combine::replace, {}, {root}});
            }
        }
        s[root].push_back(HPX_MOVE(root_st));
        return s;
    }

    /// all_to_all in one round: every site sends send_parts_[j] to site j and
    /// places the message received from j at parts_[j].
    inline schedule all_pairs_all_to_all(std::uint32_t n)
    {
        schedule s(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            step st{0, combine::place, {}, {}, /*send_per_peer=*/true};
            for (std::uint32_t j = 0; j != n; ++j)
            {
                if (j != i)
                {
                    st.send_to.push_back(j);
                    st.recv_from.push_back(j);
                }
            }
            if (!st.send_to.empty())
            {
                s[i].push_back(HPX_MOVE(st));
            }
        }
        return s;
    }

    /// Kogge-Stone inclusive_scan in ceil(log2 n) rounds. Strictly preserves
    /// left-to-right associativity (non-commutative operations are safe).
    inline schedule kogge_stone_inclusive_scan(std::uint32_t n)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }
        std::uint32_t round = 0;
        for (std::uint32_t stride = 1; stride < n; stride *= 2, ++round)
        {
            for (std::uint32_t i = 0; i != n; ++i)
            {
                step st{round, combine::none, {}, {}};
                if (i + stride < n)
                {
                    st.send_to.push_back(i + stride);
                }
                if (i >= stride)
                {
                    st.how = combine::reduce_left;
                    st.recv_from.push_back(i - stride);
                }
                if (!st.send_to.empty() || !st.recv_from.empty())
                {
                    s[i].push_back(HPX_MOVE(st));
                }
            }
        }
        return s;
    }

    /// Exclusive scan: round 0 shifts i -> i+1 (site 0 finishes immediately),
    /// followed by Kogge-Stone inclusive scan on sites 1..n-1.
    inline schedule kogge_stone_exclusive_scan(std::uint32_t n)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }
        // Round 0: shift right by 1.
        for (std::uint32_t i = 0; i != n; ++i)
        {
            step st{0, combine::none, {}, {}};
            if (i + 1 < n)
            {
                st.send_to.push_back(i + 1);
            }
            if (i > 0)
            {
                st.how = combine::replace;
                st.recv_from.push_back(i - 1);
            }
            s[i].push_back(HPX_MOVE(st));
        }
        // Rounds 1..: Kogge-Stone on sites 1..n-1.
        std::uint32_t round = 1;
        for (std::uint32_t stride = 1; stride < n - 1; stride *= 2, ++round)
        {
            for (std::uint32_t i = 1; i != n; ++i)
            {
                std::uint32_t const pos = i - 1;
                step st{round, combine::none, {}, {}};
                if (i + stride < n)
                {
                    st.send_to.push_back(i + stride);
                }
                if (pos >= stride)
                {
                    st.how = combine::reduce_left;
                    st.recv_from.push_back(i - stride);
                }
                if (!st.send_to.empty() || !st.recv_from.empty())
                {
                    s[i].push_back(HPX_MOVE(st));
                }
            }
        }
        return s;
    }

    /// Hensgen-Finkel-Manber dissemination barrier: ceil(log2 n) rounds for
    /// any n >= 1, with no fold rounds.
    inline schedule dissemination_barrier(std::uint32_t n)
    {
        schedule s(n);
        if (n < 2)
        {
            return s;
        }
        std::uint32_t round = 0;
        for (std::uint32_t stride = 1; stride < n; stride *= 2, ++round)
        {
            for (std::uint32_t i = 0; i != n; ++i)
            {
                s[i].push_back(step{round, combine::barrier,
                    {(i + stride) % n}, {(i + n - stride) % n}});
            }
        }
        return s;
    }

    ///////////////////////////////////////////////////////////////////////////
    // Mailbox

    struct op_key
    {
        std::uint64_t comm;
        std::uint64_t generation;
        std::uint32_t site;

        friend bool operator==(op_key const& a, op_key const& b) noexcept
        {
            return a.comm == b.comm && a.generation == b.generation &&
                a.site == b.site;
        }
    };

    struct op_key_hash
    {
        std::size_t operator()(op_key const& k) const noexcept
        {
            std::uint64_t h = k.comm ^ (k.generation * 0x9E3779B97F4A7C15ull) ^
                (static_cast<std::uint64_t>(k.site) << 32);
            h ^= h >> 29;
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= h >> 32;
            return static_cast<std::size_t>(h);
        }
    };

    struct op_state_base
    {
        virtual ~op_state_base() = default;
    };

    /// All operations in flight on this locality.
    class registry
    {
        static constexpr std::size_t num_shards = 64;

        struct alignas(64) shard
        {
            hpx::spinlock mtx;
            std::unordered_map<op_key, std::shared_ptr<op_state_base>,
                op_key_hash>
                ops;
        };

    public:
        template <typename State>
        std::shared_ptr<State> acquire(op_key const& key)
        {
            shard& sh = shards_[op_key_hash()(key) % num_shards];
            std::lock_guard l(sh.mtx);
            auto& entry = sh.ops[key];
            if (!entry)
            {
                entry = std::make_shared<State>();
            }
            return std::static_pointer_cast<State>(entry);
        }

        void release(op_key const& key)
        {
            shard& sh = shards_[op_key_hash()(key) % num_shards];
            std::lock_guard l(sh.mtx);
            sh.ops.erase(key);
        }

        std::atomic<std::uint64_t> sent{0};
        std::atomic<std::uint64_t> received{0};

    private:
        std::array<shard, num_shards> shards_;
    };

    inline registry& get_registry()
    {
        static registry r;
        return r;
    }

    ///////////////////////////////////////////////////////////////////////////
    // Executor

    template <typename T>
    struct deliver_action
      : hpx::actions::make_direct_action<void (*)(
                                             msg_header, shared_payload<T>),
            &deliver<T>, deliver_action<T>>::type
    {
    };

    /// One operation at one site. At most one thread runs the program at a
    /// time (the runner). No thread ever blocks or calls .get().
    template <typename T>
    class op_state : public op_state_base
    {
    public:
        using reducer_type = hpx::move_only_function<void(
            shared_payload<T>&, shared_payload<T>&&)>;
        using completion_type =
            hpx::move_only_function<void(op_state&, std::exception_ptr)>;

        struct arrival
        {
            std::uint32_t round;
            std::uint32_t sender;
            shared_payload<T> payload;
        };

        void start(op_key const& key, std::shared_ptr<void const> keep_alive,
            program const* prog, std::vector<hpx::id_type> const* where,
            shared_payload<T> value, reducer_type reducer,
            completion_type completion, bool gather,
            std::vector<shared_payload<T>> send_parts = {})
        {
            key_ = key;
            keep_alive_ = HPX_MOVE(keep_alive);
            prog_ = prog;
            where_ = where;
            acc_ = HPX_MOVE(value);
            send_parts_ = HPX_MOVE(send_parts);
            reducer_ = HPX_MOVE(reducer);
            completion_ = HPX_MOVE(completion);
            if (gather)
            {
                parts_.resize(where_->size());
                parts_[key_.site] = acc_;
            }

            {
                std::lock_guard l(mtx_);
                started_ = true;
                if (running_)
                {
                    return;
                }
                running_ = true;
            }
            run();
        }

        void post(arrival&& a)
        {
            {
                std::lock_guard l(mtx_);
                inbox_.push_back(HPX_MOVE(a));
                if (running_ || !started_)
                {
                    return;
                }
                running_ = true;
            }
            run();
        }

        T take_value()
        {
            return acc_.take();
        }

        std::vector<T> take_parts()
        {
            std::vector<T> result;
            result.reserve(parts_.size());
            acc_ = shared_payload<T>();
            send_parts_.clear();
            for (auto& part : parts_)
            {
                result.push_back(part.take());
            }
            return result;
        }

    private:
        void run() noexcept
        {
            std::vector<arrival> batch;
            for (;;)
            {
                try
                {
                    if (!done_)
                    {
                        advance();
                    }
                }
                catch (...)
                {
                    finish(std::current_exception());
                }

                {
                    std::lock_guard l(mtx_);
                    if (inbox_.empty())
                    {
                        running_ = false;
                        return;
                    }
                    batch.swap(inbox_);
                }

                try
                {
                    for (auto& a : batch)
                    {
                        if (done_)
                        {
                            break;
                        }
                        accept(HPX_MOVE(a));
                    }
                }
                catch (...)
                {
                    finish(std::current_exception());
                }
                batch.clear();
            }
        }

        void advance()
        {
            while (pc_ < prog_->size())
            {
                step const& s = (*prog_)[pc_];
                if (!sent_)
                {
                    for (std::uint32_t const peer : s.send_to)
                    {
                        send(s.round, peer, s.send_per_peer);
                    }
                    sent_ = true;
                    missing_ = s.recv_from.size();
                    if (missing_ != 0 && !held_.empty())
                    {
                        absorb_held(s);
                    }
                }
                if (missing_ != 0)
                {
                    return;
                }
                ++pc_;
                sent_ = false;
            }
            finish(nullptr);
        }

        void accept(arrival&& a)
        {
            step const& s = (*prog_)[pc_];
            if (sent_ && a.round == s.round && s.how != combine::none)
            {
                absorb(s.how, HPX_MOVE(a));
                --missing_;
            }
            else
            {
                held_.push_back(HPX_MOVE(a));
            }
        }

        void absorb_held(step const& s)
        {
            std::size_t keep = 0;
            for (std::size_t i = 0; i != held_.size(); ++i)
            {
                if (held_[i].round == s.round)
                {
                    absorb(s.how, HPX_MOVE(held_[i]));
                    --missing_;
                }
                else
                {
                    if (keep != i)
                    {
                        held_[keep] = HPX_MOVE(held_[i]);
                    }
                    ++keep;
                }
            }
            held_.resize(keep);
        }

        void absorb(combine how, arrival&& a)
        {
            switch (how)
            {
            case combine::reduce:
            case combine::reduce_left:
                if (acc_)
                {
                    reducer_(acc_, HPX_MOVE(a.payload));
                }
                else
                {
                    acc_ = HPX_MOVE(a.payload);
                }
                break;

            case combine::replace:
                acc_ = HPX_MOVE(a.payload);
                break;

            case combine::place:
                parts_[a.sender] = HPX_MOVE(a.payload);
                break;

            case combine::barrier:
            case combine::none:
                break;
            }
        }

        void send(std::uint32_t round, std::uint32_t peer, bool per_peer)
        {
            get_registry().sent.fetch_add(1, std::memory_order_relaxed);
            msg_header const header{
                key_.comm, key_.generation, round, key_.site, peer, 0};
            shared_payload<T> const& payload =
                per_peer ? send_parts_[peer] : acc_;
            hpx::post(deliver_action<T>(), (*where_)[peer], header, payload);
        }

        void finish(std::exception_ptr e)
        {
            if (done_)
            {
                return;
            }
            done_ = true;
            get_registry().release(key_);
            completion_(*this, HPX_MOVE(e));
        }

        hpx::spinlock mtx_;
        std::vector<arrival> inbox_;    // protected by mtx_
        bool running_ = false;          // protected by mtx_
        bool started_ = false;          // protected by mtx_

        op_key key_{};
        std::shared_ptr<void const> keep_alive_;
        program const* prog_ = nullptr;
        std::vector<hpx::id_type> const* where_ = nullptr;
        std::size_t pc_ = 0;
        std::size_t missing_ = 0;
        bool sent_ = false;
        bool done_ = false;
        std::vector<arrival> held_;
        shared_payload<T> acc_;
        std::vector<shared_payload<T>> send_parts_;
        std::vector<shared_payload<T>> parts_;
        reducer_type reducer_;
        completion_type completion_;
    };

    template <typename T>
    void deliver(msg_header header, shared_payload<T> payload)
    {
        registry& r = get_registry();
        r.received.fetch_add(1, std::memory_order_relaxed);

        auto state = r.acquire<op_state<T>>(
            op_key{header.comm, header.generation, header.dest});
        state->post(typename op_state<T>::arrival{
            header.round, header.sender, HPX_MOVE(payload)});
    }

    ///////////////////////////////////////////////////////////////////////////
    // Communicator: sites, their localities and the schedules

    enum class reduce_algorithm : std::uint8_t
    {
        recursive_multiplying,    ///< parameter: radix (0 means one round)
        binomial_tree
    };

    struct schedules
    {
        schedule all_reduce;
        schedule all_gather;
        schedule all_to_all;
        schedule inclusive_scan;
        schedule exclusive_scan;
        schedule barrier;

        // Root-0 schedules precomputed (zero-lock hot path); arbitrary roots
        // are generated on demand and cached in communicator::data.
        schedule broadcast_root0;
        schedule reduce_root0;
        schedule gather_root0;
        schedule scatter_root0;
    };

    inline schedules make_schedules(std::uint32_t n,
        reduce_algorithm reduce = reduce_algorithm::recursive_multiplying,
        std::uint32_t parameter = 2)
    {
        schedules result;
        result.all_reduce = reduce == reduce_algorithm::binomial_tree ?
            tree_all_reduce(binomial_parents(n)) :
            recursive_multiplying(n, parameter == 0 ? n : parameter);

        result.all_gather = all_pairs_gather(n);
        result.all_to_all = all_pairs_all_to_all(n);
        result.inclusive_scan = kogge_stone_inclusive_scan(n);
        result.exclusive_scan = kogge_stone_exclusive_scan(n);
        result.barrier = dissemination_barrier(n);

        result.broadcast_root0 = tree_broadcast(binomial_parents(n, 0));
        result.reduce_root0 = tree_reduce(binomial_parents(n, 0));

        result.gather_root0 = star_gather(n, 0);
        result.scatter_root0 = star_scatter(n, 0);
        return result;
    }

    class communicator
    {
        struct data
        {
            std::uint64_t id = 0;
            std::string basename;
            std::uint32_t this_site = 0;
            std::vector<hpx::id_type> where;    // locality of every site
            schedules algorithms;
            std::atomic<std::uint64_t> next_generation{1};

            // Lazy caches for non-zero root schedules (kept alive by data).
            mutable hpx::spinlock root_mtx;
            mutable std::unordered_map<std::uint32_t, std::unique_ptr<schedule>>
                bcast_roots;
            mutable std::unordered_map<std::uint32_t, std::unique_ptr<schedule>>
                reduce_roots;
            mutable std::unordered_map<std::uint32_t, std::unique_ptr<schedule>>
                gather_roots;
            mutable std::unordered_map<std::uint32_t, std::unique_ptr<schedule>>
                scatter_roots;
            mutable std::unordered_map<std::uint64_t, std::unique_ptr<schedule>>
                p2p_cache;
        };

    public:
        communicator() = default;

        communicator(std::string_view basename,
            hpx::collectives::num_sites_arg num_sites,
            hpx::collectives::this_site_arg this_site, schedules algorithms)
          : data_(std::make_shared<data>())
        {
            std::uint64_t h = 0xCBF29CE484222325ull;
            for (char const c : basename)
            {
                h = (h ^ static_cast<unsigned char>(c)) * 0x100000001B3ull;
            }
            data_->id = h;
            data_->basename = std::string(basename);

            std::uint32_t const here = hpx::get_locality_id();
            auto const localities = hpx::get_num_localities(hpx::launch::sync);
            auto const n = num_sites.is_default() ?
                static_cast<std::uint32_t>(localities) :
                static_cast<std::uint32_t>(num_sites.argument_);

            data_->this_site = this_site.is_default() ?
                here :
                static_cast<std::uint32_t>(this_site.argument_);
            data_->where.reserve(n);
            for (std::uint32_t i = 0; i != n; ++i)
            {
                data_->where.push_back(hpx::naming::get_id_from_locality_id(
                    n == localities ? i : here));
            }
            data_->algorithms = HPX_MOVE(algorithms);
        }

        communicator(std::string_view basename,
            hpx::collectives::this_site_arg this_site,
            std::vector<std::uint32_t> const& locality_of, schedules algorithms)
          : communicator(basename,
                hpx::collectives::num_sites_arg(locality_of.size()), this_site,
                HPX_MOVE(algorithms))
        {
            for (std::size_t i = 0; i != locality_of.size(); ++i)
            {
                data_->where[i] =
                    hpx::naming::get_id_from_locality_id(locality_of[i]);
            }
        }

        [[nodiscard]] std::uint32_t num_sites() const noexcept
        {
            return static_cast<std::uint32_t>(data_->where.size());
        }

        [[nodiscard]] std::uint32_t site(
            hpx::collectives::this_site_arg this_site) const noexcept
        {
            return this_site.is_default() ?
                data_->this_site :
                static_cast<std::uint32_t>(this_site.argument_);
        }

        [[nodiscard]] std::uint64_t generation(
            hpx::collectives::generation_arg generation) const noexcept
        {
            return generation.is_default() ?
                data_->next_generation.fetch_add(1) :
                static_cast<std::uint64_t>(generation.argument_);
        }

        [[nodiscard]] std::uint64_t id(std::uint64_t kind) const noexcept
        {
            return data_->id ^ (kind * 0xD6E8FEB86659FD93ull);
        }

        [[nodiscard]] schedules const& algorithms() const noexcept
        {
            return data_->algorithms;
        }

        [[nodiscard]] schedule const& broadcast_schedule(
            std::uint32_t root) const
        {
            if (root == 0)
            {
                return data_->algorithms.broadcast_root0;
            }
            std::lock_guard l(data_->root_mtx);
            auto& entry = data_->bcast_roots[root];
            if (!entry)
            {
                entry = std::make_unique<schedule>(
                    tree_broadcast(binomial_parents(num_sites(), root)));
            }
            return *entry;
        }

        [[nodiscard]] schedule const& reduce_schedule(std::uint32_t root) const
        {
            if (root == 0)
            {
                return data_->algorithms.reduce_root0;
            }
            std::lock_guard l(data_->root_mtx);
            auto& entry = data_->reduce_roots[root];
            if (!entry)
            {
                entry = std::make_unique<schedule>(
                    tree_reduce(binomial_parents(num_sites(), root)));
            }
            return *entry;
        }

        [[nodiscard]] schedule const& gather_schedule(std::uint32_t root) const
        {
            if (root == 0)
            {
                return data_->algorithms.gather_root0;
            }
            std::lock_guard l(data_->root_mtx);
            auto& entry = data_->gather_roots[root];
            if (!entry)
            {
                entry =
                    std::make_unique<schedule>(star_gather(num_sites(), root));
            }
            return *entry;
        }

        [[nodiscard]] schedule const& scatter_schedule(std::uint32_t root) const
        {
            if (root == 0)
            {
                return data_->algorithms.scatter_root0;
            }
            std::lock_guard l(data_->root_mtx);
            auto& entry = data_->scatter_roots[root];
            if (!entry)
            {
                entry =
                    std::make_unique<schedule>(star_scatter(num_sites(), root));
            }
            return *entry;
        }

        /// One-way point-to-point schedule: \a src sends its accumulator to
        /// \a dst (round 0, combine::replace).
        [[nodiscard]] schedule const& p2p_schedule(
            std::uint32_t src, std::uint32_t dst) const
        {
            std::uint64_t const key =
                (static_cast<std::uint64_t>(src) << 32) | dst;
            std::lock_guard l(data_->root_mtx);
            auto& entry = data_->p2p_cache[key];
            if (!entry)
            {
                auto s = std::make_unique<schedule>(num_sites());
                if (src != dst)
                {
                    (*s)[src].push_back(step{0, combine::none, {dst}, {}});
                    (*s)[dst].push_back(step{0, combine::replace, {}, {src}});
                }
                entry = HPX_MOVE(s);
            }
            return *entry;
        }

        [[nodiscard]] std::vector<hpx::id_type> const& where() const noexcept
        {
            return data_->where;
        }

        [[nodiscard]] std::shared_ptr<void const> keep_alive() const
        {
            return data_;
        }

    private:
        std::shared_ptr<data> data_;
    };

    ///////////////////////////////////////////////////////////////////////////
    namespace detail {

        // Commutative reducer (may pass unique incoming as first arg).
        template <typename T, typename F>
        typename op_state<T>::reducer_type make_reducer(F&& op)
        {
            return [op = HPX_FORWARD(F, op)](
                       shared_payload<T>& acc, shared_payload<T>&& in) mutable {
                if (in.unique() && acc.unique())
                {
                    in.get_mutable() =
                        HPX_INVOKE(op, HPX_MOVE(in.get_mutable()),
                            HPX_MOVE(acc.get_mutable()));
                    acc = HPX_MOVE(in);
                }
                else if (in.unique())
                {
                    in.get_mutable() =
                        HPX_INVOKE(op, HPX_MOVE(in.get_mutable()), acc.get());
                    acc = HPX_MOVE(in);
                }
                else if (acc.unique())
                {
                    acc.get_mutable() =
                        HPX_INVOKE(op, HPX_MOVE(acc.get_mutable()), in.get());
                }
                else
                {
                    acc =
                        shared_payload<T>(HPX_INVOKE(op, acc.get(), in.get()));
                }
            };
        }

        // Strict left-to-right reducer: acc = op(in, acc). Never reorders
        // operands, safe for non-commutative associative operations.
        template <typename T, typename F>
        typename op_state<T>::reducer_type make_left_reducer(F&& op)
        {
            return [op = HPX_FORWARD(F, op)](
                       shared_payload<T>& acc, shared_payload<T>&& in) mutable {
                if (in.unique() && acc.unique())
                {
                    in.get_mutable() =
                        HPX_INVOKE(op, HPX_MOVE(in.get_mutable()),
                            HPX_MOVE(acc.get_mutable()));
                    acc = HPX_MOVE(in);
                }
                else if (in.unique())
                {
                    in.get_mutable() =
                        HPX_INVOKE(op, HPX_MOVE(in.get_mutable()), acc.get());
                    acc = HPX_MOVE(in);
                }
                else
                {
                    acc =
                        shared_payload<T>(HPX_INVOKE(op, in.get(), acc.get()));
                }
            };
        }

        template <typename T>
        hpx::future<T> execute(communicator const& comm, std::uint64_t kind,
            schedule const& sched, shared_payload<T> value,
            typename op_state<T>::reducer_type reducer, std::uint32_t site,
            std::uint64_t generation,
            std::vector<shared_payload<T>> send_parts = {})
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);

            hpx::promise<T> p;
            hpx::future<T> f = p.get_future();
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value),
                HPX_MOVE(reducer),
                [p = HPX_MOVE(p)](
                    op_state<T>& s, std::exception_ptr e) mutable {
                    if (e)
                    {
                        p.set_exception(HPX_MOVE(e));
                    }
                    else
                    {
                        p.set_value(s.take_value());
                    }
                },
                false, HPX_MOVE(send_parts));
            return f;
        }

        template <typename T>
        hpx::future<void> execute_void(communicator const& comm,
            std::uint64_t kind, schedule const& sched, shared_payload<T> value,
            typename op_state<T>::reducer_type reducer, std::uint32_t site,
            std::uint64_t generation)
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);

            hpx::promise<void> p;
            hpx::future<void> f = p.get_future();
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value),
                HPX_MOVE(reducer),
                [p = HPX_MOVE(p)](op_state<T>&, std::exception_ptr e) mutable {
                    if (e)
                    {
                        p.set_exception(HPX_MOVE(e));
                    }
                    else
                    {
                        p.set_value();
                    }
                },
                false);
            return f;
        }

        template <typename T>
        hpx::future<std::vector<T>> execute_parts(communicator const& comm,
            std::uint64_t kind, schedule const& sched, shared_payload<T> value,
            std::uint32_t site, std::uint64_t generation,
            std::vector<shared_payload<T>> send_parts = {})
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);

            hpx::promise<std::vector<T>> p;
            hpx::future<std::vector<T>> f = p.get_future();
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value), {},
                [p = HPX_MOVE(p)](
                    op_state<T>& s, std::exception_ptr e) mutable {
                    if (e)
                    {
                        p.set_exception(HPX_MOVE(e));
                    }
                    else
                    {
                        p.set_value(s.take_parts());
                    }
                },
                true, HPX_MOVE(send_parts));
            return f;
        }

        template <typename T, typename F>
        void start_with(communicator const& comm, std::uint64_t kind,
            schedule const& sched, shared_payload<T> value,
            typename op_state<T>::reducer_type reducer, std::uint32_t site,
            std::uint64_t generation, F&& done,
            std::vector<shared_payload<T>> send_parts = {})
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value),
                HPX_MOVE(reducer),
                [done = HPX_FORWARD(F, done)](
                    op_state<T>& s, std::exception_ptr e) mutable {
                    if (e)
                    {
                        std::rethrow_exception(e);
                    }
                    done(s.take_value());
                },
                false, HPX_MOVE(send_parts));
        }

        template <typename T, typename F>
        void start_with_parts(communicator const& comm, std::uint64_t kind,
            schedule const& sched, shared_payload<T> value, std::uint32_t site,
            std::uint64_t generation, F&& done,
            std::vector<shared_payload<T>> send_parts = {})
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value), {},
                [done = HPX_FORWARD(F, done)](
                    op_state<T>& s, std::exception_ptr e) mutable {
                    if (e)
                    {
                        std::rethrow_exception(e);
                    }
                    done(s.take_parts());
                },
                true, HPX_MOVE(send_parts));
        }

        template <typename T, typename F>
        void start_with_void(communicator const& comm, std::uint64_t kind,
            schedule const& sched, shared_payload<T> value,
            typename op_state<T>::reducer_type reducer, std::uint32_t site,
            std::uint64_t generation, F&& done)
        {
            op_key const key{comm.id(kind), generation, site};
            auto state = get_registry().acquire<op_state<T>>(key);
            state->start(
                key, comm.keep_alive(), &sched[site], &comm.where(),
                HPX_MOVE(value),
                HPX_MOVE(reducer),
                [done = HPX_FORWARD(F, done)](
                    op_state<T>&, std::exception_ptr e) mutable {
                    if (e)
                    {
                        std::rethrow_exception(e);
                    }
                    done();
                },
                false);
        }

        template <typename T>
        struct part
        {
            std::uint32_t site = 0;
            T value;

            template <typename Archive>
            void serialize(Archive& ar, unsigned)
            {
                // clang-format off
                ar & site & value;
                // clang-format on
            }
        };

        struct merge_parts
        {
            template <typename T>
            std::vector<part<T>> operator()(
                std::vector<part<T>>&& a, std::vector<part<T>>&& b) const
            {
                a.reserve(a.size() + b.size());
                for (auto& p : b)
                {
                    a.push_back(HPX_MOVE(p));
                }
                return HPX_MOVE(a);
            }

            template <typename T>
            std::vector<part<T>> operator()(
                std::vector<part<T>>&& a, std::vector<part<T>> const& b) const
            {
                a.insert(a.end(), b.begin(), b.end());
                return HPX_MOVE(a);
            }

            template <typename T>
            std::vector<part<T>> operator()(std::vector<part<T>> const& a,
                std::vector<part<T>> const& b) const
            {
                std::vector<part<T>> result;
                result.reserve(a.size() + b.size());
                result.insert(result.end(), a.begin(), a.end());
                result.insert(result.end(), b.begin(), b.end());
                return result;
            }
        };
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    // 1. all_reduce
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> all_reduce(communicator const& comm, T&& value,
        F&& op,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        return detail::execute<value_type>(comm, 1,
            comm.algorithms().all_reduce,
            shared_payload<value_type>(HPX_FORWARD(T, value)),
            detail::make_reducer<value_type>(HPX_FORWARD(F, op)),
            comm.site(this_site), comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 2. reduce_here / reduce_there
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> reduce_here(communicator const& comm,
        T&& value, F&& op,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const site = comm.site(this_site);
        return detail::execute<value_type>(comm, 5, comm.reduce_schedule(site),
            shared_payload<value_type>(HPX_FORWARD(T, value)),
            detail::make_reducer<value_type>(HPX_FORWARD(F, op)), site,
            comm.generation(generation));
    }

    template <typename T, typename F>
    hpx::future<void> reduce_there(communicator const& comm, T&& value, F&& op,
        hpx::collectives::root_site_arg root =
            hpx::collectives::root_site_arg(),
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const root_site =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        return detail::execute_void<value_type>(comm, 5,
            comm.reduce_schedule(root_site),
            shared_payload<value_type>(HPX_FORWARD(T, value)),
            detail::make_reducer<value_type>(HPX_FORWARD(F, op)),
            comm.site(this_site), comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 3. broadcast_to / broadcast_from
    template <typename T>
    hpx::future<std::decay_t<T>> broadcast_to(communicator const& comm,
        T&& value,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const site = comm.site(this_site);
        return detail::execute<value_type>(comm, 3,
            comm.broadcast_schedule(site),
            shared_payload<value_type>(HPX_FORWARD(T, value)), {}, site,
            comm.generation(generation));
    }

    template <typename T>
    hpx::future<T> broadcast_from(communicator const& comm,
        hpx::collectives::root_site_arg root =
            hpx::collectives::root_site_arg(),
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::uint32_t const root_site =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        return detail::execute<T>(comm, 3, comm.broadcast_schedule(root_site),
            shared_payload<T>(), {}, comm.site(this_site),
            comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 4. all_gather: an all_reduce over the set of (site, value) parts
    template <typename T>
    hpx::future<std::vector<std::decay_t<T>>> all_gather(
        communicator const& comm, T&& value,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        using set_type = std::vector<detail::part<value_type>>;

        std::uint32_t const site = comm.site(this_site);
        set_type mine;
        mine.push_back(detail::part<value_type>{site, HPX_FORWARD(T, value)});

        return detail::execute<set_type>(comm, 4, comm.algorithms().all_reduce,
            shared_payload<set_type>(HPX_MOVE(mine)),
            detail::make_reducer<set_type>(detail::merge_parts{}), site,
            comm.generation(generation))
            .then(hpx::launch::sync,
                [n = comm.num_sites()](hpx::future<set_type>&& f) {
                    set_type parts = f.get();
                    std::vector<value_type> result(n);
                    for (auto& p : parts)
                    {
                        result[p.site] = HPX_MOVE(p.value);
                    }
                    return result;
                });
    }

    ///////////////////////////////////////////////////////////////////////////
    // 5. gather_here / gather_there (one round, star)
    template <typename T>
    hpx::future<std::vector<std::decay_t<T>>> gather_here(
        communicator const& comm, T&& value,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const site = comm.site(this_site);
        return detail::execute_parts<value_type>(comm, 6,
            comm.gather_schedule(site),
            shared_payload<value_type>(HPX_FORWARD(T, value)), site,
            comm.generation(generation));
    }

    template <typename T>
    hpx::future<void> gather_there(communicator const& comm, T&& value,
        hpx::collectives::root_site_arg root =
            hpx::collectives::root_site_arg(),
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const root_site =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        return detail::execute_void<value_type>(comm, 6,
            comm.gather_schedule(root_site),
            shared_payload<value_type>(HPX_FORWARD(T, value)), {},
            comm.site(this_site), comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 6. scatter_to / scatter_from
    template <typename T>
    hpx::future<T> scatter_to(communicator const& comm,
        std::vector<T>&& values,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::uint32_t const site = comm.site(this_site);
        std::uint32_t const n = comm.num_sites();
        if (values.size() != n)
        {
            throw std::invalid_argument(
                "lowlevel::scatter_to: values.size() != num_sites");
        }
        std::vector<shared_payload<T>> send_parts(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            send_parts[i] = shared_payload<T>(HPX_MOVE(values[i]));
        }
        shared_payload<T> mine = HPX_MOVE(send_parts[site]);
        return detail::execute<T>(comm, 8, comm.scatter_schedule(site),
            HPX_MOVE(mine), {}, site, comm.generation(generation),
            HPX_MOVE(send_parts));
    }

    template <typename T>
    hpx::future<T> scatter_to(communicator const& comm,
        std::vector<T> const& values,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::vector<T> copy(values);
        return scatter_to(comm, HPX_MOVE(copy), this_site, generation);
    }

    template <typename T>
    hpx::future<T> scatter_from(communicator const& comm,
        hpx::collectives::root_site_arg root =
            hpx::collectives::root_site_arg(),
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::uint32_t const root_site =
            root.is_default() ? 0 : static_cast<std::uint32_t>(root.argument_);
        return detail::execute<T>(comm, 8, comm.scatter_schedule(root_site),
            shared_payload<T>(), {}, comm.site(this_site),
            comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 7. all_to_all
    template <typename T>
    hpx::future<std::vector<T>> all_to_all(communicator const& comm,
        std::vector<T>&& values,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::uint32_t const site = comm.site(this_site);
        std::uint32_t const n = comm.num_sites();
        if (values.size() != n)
        {
            throw std::invalid_argument(
                "lowlevel::all_to_all: values.size() != num_sites");
        }
        std::vector<shared_payload<T>> send_parts(n);
        for (std::uint32_t i = 0; i != n; ++i)
        {
            send_parts[i] = shared_payload<T>(HPX_MOVE(values[i]));
        }
        shared_payload<T> mine = HPX_MOVE(send_parts[site]);
        return detail::execute_parts<T>(comm, 10, comm.algorithms().all_to_all,
            HPX_MOVE(mine), site, comm.generation(generation),
            HPX_MOVE(send_parts));
    }

    template <typename T>
    hpx::future<std::vector<T>> all_to_all(communicator const& comm,
        std::vector<T> const& values,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        std::vector<T> copy(values);
        return all_to_all(comm, HPX_MOVE(copy), this_site, generation);
    }

    ///////////////////////////////////////////////////////////////////////////
    // 8. inclusive_scan (Kogge-Stone, associative-only)
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> inclusive_scan(communicator const& comm,
        T&& value, F&& op,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        return detail::execute<value_type>(comm, 12,
            comm.algorithms().inclusive_scan,
            shared_payload<value_type>(HPX_FORWARD(T, value)),
            detail::make_left_reducer<value_type>(HPX_FORWARD(F, op)),
            comm.site(this_site), comm.generation(generation));
    }

    ///////////////////////////////////////////////////////////////////////////
    // 9. exclusive_scan (shift + Kogge-Stone, associative-only)
    template <typename T, typename F>
    hpx::future<std::decay_t<T>> exclusive_scan(communicator const& comm,
        T&& value, F&& op,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const site = comm.site(this_site);
        auto f = detail::execute<value_type>(comm, 13,
            comm.algorithms().exclusive_scan,
            shared_payload<value_type>(HPX_FORWARD(T, value)),
            detail::make_left_reducer<value_type>(HPX_FORWARD(F, op)), site,
            comm.generation(generation));
        if (site == 0)
        {
            return f.then(hpx::launch::sync, [](hpx::future<value_type>&& prev) {
                (void) prev.get();
                return value_type{};
            });
        }
        return f;
    }

    template <typename T, typename Init, typename F>
    hpx::future<std::decay_t<T>> exclusive_scan(communicator const& comm,
        T&& value, Init&& init, F&& op,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        using value_type = std::decay_t<T>;
        std::uint32_t const site = comm.site(this_site);
        value_type init_val(HPX_FORWARD(Init, init));
        value_type start_val = site == 0 ?
            HPX_INVOKE(op, init_val, HPX_FORWARD(T, value)) :
            value_type(HPX_FORWARD(T, value));
        auto f = detail::execute<value_type>(comm, 13,
            comm.algorithms().exclusive_scan,
            shared_payload<value_type>(HPX_MOVE(start_val)),
            detail::make_left_reducer<value_type>(HPX_FORWARD(F, op)), site,
            comm.generation(generation));
        if (site == 0)
        {
            return f.then(hpx::launch::sync,
                [init_val = HPX_MOVE(init_val)](
                    hpx::future<value_type>&& prev) mutable {
                    (void) prev.get();
                    return HPX_MOVE(init_val);
                });
        }
        return f;
    }

    ///////////////////////////////////////////////////////////////////////////
    // 10. barrier (dissemination)
    inline hpx::future<void> barrier(communicator const& comm,
        hpx::collectives::this_site_arg this_site =
            hpx::collectives::this_site_arg(),
        hpx::collectives::generation_arg generation =
            hpx::collectives::generation_arg())
    {
        return detail::execute_void<empty_payload>(comm, 14,
            comm.algorithms().barrier, shared_payload<empty_payload>(empty_payload{}),
            {}, comm.site(this_site), comm.generation(generation));
    }
}    // namespace lowlevel
