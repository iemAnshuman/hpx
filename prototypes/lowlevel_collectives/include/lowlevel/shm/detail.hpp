//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file detail.hpp
///
/// Shared memory slots of one node, their encoding and the progress engine
/// that runs every shared memory operation of this locality.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/collectives.hpp>
#include <hpx/modules/serialization.hpp>

#include <lowlevel/mailbox_collectives.hpp>
#include <lowlevel/progress.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace lowlevel { namespace detail {

    inline constexpr std::size_t shm_depth = 32;
    inline constexpr std::size_t shm_capacity = 65536;    // 64 KiB per slot

    inline constexpr std::uint32_t shm_flag_inline = 0;
    inline constexpr std::uint32_t shm_flag_fallback = 1;

    struct alignas(128) shm_slot
    {
        std::atomic<std::uint64_t> seq{0};        // non-zero tag of value
        std::atomic<std::uint64_t> ack{0};        // 1-to-1 consumer read it
        std::atomic<std::uint32_t> readers{0};    // 1-to-many readers done
        std::uint32_t expected_readers = 0;
        std::uint32_t bytes = 0;
        std::uint32_t flags = 0;
        char data[shm_capacity];
    };

    static_assert(std::atomic<std::uint64_t>::is_always_lock_free &&
        std::atomic<std::uint32_t>::is_always_lock_free);

    inline constexpr std::uint64_t make_shm_tag(
        std::uint64_t generation, std::uint64_t kind) noexcept
    {
        return (generation << 4) | (kind & 0xFULL);
    }

    inline constexpr std::size_t shm_slot_index(
        std::uint64_t generation, std::uint64_t kind) noexcept
    {
        return static_cast<std::size_t>(
            (generation * 11ull + kind) % shm_depth);
    }

    // Type-generic SHM codec: direct memcpy for trivially copyable types
    // and std::vector<POD>, HPX binary archive for arbitrary types.
    // A std::vector of a trivially copyable type: copied with one memcpy.
    template <typename T>
    struct is_trivial_vector : std::false_type
    {
    };

    template <typename E, typename A>
    struct is_trivial_vector<std::vector<E, A>> : std::is_trivially_copyable<E>
    {
    };

    template <typename T>
    struct shm_codec
    {
        static std::size_t encoded_size_hint(T const& val)
        {
            if constexpr (is_trivial_vector<T>::value)
            {
                return val.size() * sizeof(typename T::value_type);
            }
            else if constexpr (std::is_trivially_copyable_v<T>)
            {
                return sizeof(T);
            }
            else
            {
                std::vector<char> buf;
                hpx::serialization::output_archive ar(buf);
                ar << val;
                return buf.size();
            }
        }

        static bool try_encode(T const& val, shm_slot& slot)
        {
            if constexpr (is_trivial_vector<T>::value)
            {
                std::size_t const n =
                    val.size() * sizeof(typename T::value_type);
                if (n > shm_capacity)
                {
                    return false;
                }
                slot.bytes = static_cast<std::uint32_t>(n);
                slot.flags = shm_flag_inline;
                if (n != 0)
                {
                    std::memcpy(slot.data, val.data(), n);
                }
                return true;
            }
            else if constexpr (std::is_trivially_copyable_v<T>)
            {
                if constexpr (sizeof(T) > shm_capacity)
                {
                    return false;
                }
                else
                {
                    slot.bytes = static_cast<std::uint32_t>(sizeof(T));
                    slot.flags = shm_flag_inline;
                    std::memcpy(slot.data, &val, sizeof(T));
                    return true;
                }
            }
            else
            {
                std::vector<char> buf;
                hpx::serialization::output_archive ar(buf);
                ar << val;
                if (buf.size() > shm_capacity)
                {
                    return false;
                }
                slot.bytes = static_cast<std::uint32_t>(buf.size());
                slot.flags = shm_flag_inline;
                if (!buf.empty())
                {
                    std::memcpy(slot.data, buf.data(), buf.size());
                }
                return true;
            }
        }

        static T decode(shm_slot const& slot)
        {
            if constexpr (is_trivial_vector<T>::value)
            {
                using elem = typename T::value_type;
                T out(slot.bytes / sizeof(elem));
                if (slot.bytes != 0)
                {
                    std::memcpy(out.data(), slot.data, slot.bytes);
                }
                return out;
            }
            else if constexpr (std::is_trivially_copyable_v<T>)
            {
                T out{};
                std::memcpy(&out, slot.data, sizeof(T));
                return out;
            }
            else
            {
                std::vector<char> buf(slot.data, slot.data + slot.bytes);
                hpx::serialization::input_archive ar(buf, buf.size());
                T out{};
                ar >> out;
                return out;
            }
        }
    };

    // One mapping of a POSIX shared memory object.
    class shm_mapping
    {
    public:
        shm_mapping(std::string const& name, std::size_t bytes, bool create)
          : bytes_(bytes)
        {
            int const flags = create ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR;
            int const fd = ::shm_open(name.c_str(), flags, 0600);
            if (fd < 0)
            {
                throw std::system_error(
                    errno, std::generic_category(), "shm_open " + name);
            }
            if (create && ::ftruncate(fd, static_cast<off_t>(bytes)) != 0)
            {
                int const e = errno;
                ::close(fd);
                throw std::system_error(
                    e, std::generic_category(), "ftruncate " + name);
            }
            void* const p = ::mmap(
                nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            int const e = errno;
            ::close(fd);
            if (p == MAP_FAILED)
            {
                throw std::system_error(
                    e, std::generic_category(), "mmap " + name);
            }
            data_ = p;
        }

        shm_mapping(shm_mapping const&) = delete;
        shm_mapping& operator=(shm_mapping const&) = delete;

        ~shm_mapping()
        {
            if (data_ != nullptr)
            {
                ::munmap(data_, bytes_);
            }
        }

        [[nodiscard]] void* data() const noexcept
        {
            return data_;
        }

    private:
        void* data_ = nullptr;
        std::size_t bytes_ = 0;
    };

    // Untyped state shared by all operations on one shm_communicator.
    struct shm_state
    {
        std::uint32_t num_sites = 1;
        std::uint32_t this_site = 0;
        std::uint32_t local_index = 0;    // 0 is the node leader
        std::uint32_t local_count = 1;
        std::uint32_t node = 0;
        std::uint32_t nodes = 1;
        bool nodes_contiguous = true;
        bool all_single_site = false;

        std::vector<std::uint32_t> local_sites;
        std::vector<std::uint32_t> site_to_node;
        std::vector<std::uint32_t> site_to_local_index;
        std::vector<std::vector<std::uint32_t>> node_sites;

        std::shared_ptr<shm_mapping> mapping;
        shm_slot* up_slots = nullptr;       // [local_count][shm_depth]
        shm_slot* down_slots = nullptr;     // [local_count][shm_depth]
        shm_slot* bcast_slots = nullptr;    // [shm_depth]

        communicator leaders;       // inter-node leaders (if nodes > 1)
        communicator local_comm;    // intra-node fallback (if local_count > 1)
        communicator full_comm;     // full-site parcel fallback

        [[nodiscard]] shm_slot& up_slot(std::uint32_t li,
            std::uint64_t generation, std::uint64_t kind) const noexcept
        {
            return up_slots[li * shm_depth + shm_slot_index(generation, kind)];
        }

        [[nodiscard]] shm_slot& down_slot(std::uint32_t li,
            std::uint64_t generation, std::uint64_t kind) const noexcept
        {
            return down_slots[li * shm_depth +
                shm_slot_index(generation, kind)];
        }

        [[nodiscard]] shm_slot& bcast_slot(
            std::uint64_t generation, std::uint64_t kind) const noexcept
        {
            return bcast_slots[shm_slot_index(generation, kind)];
        }

        static bool is_bcast_free(shm_slot const& r) noexcept
        {
            std::uint64_t const prev = r.seq.load(std::memory_order_relaxed);
            return prev == 0 ||
                r.readers.load(std::memory_order_acquire) == r.expected_readers;
        }

        static bool is_1to1_free(shm_slot const& s) noexcept
        {
            std::uint64_t const prev = s.seq.load(std::memory_order_relaxed);
            return prev == 0 || s.ack.load(std::memory_order_acquire) == prev;
        }
    };

    // Type-erased non-blocking operation interface.
    // advance() runs under engine lock and MUST NOT invoke promise.set_value().
    // complete() runs AFTER the engine lock is released.
    struct shm_op_base
    {
        virtual ~shm_op_base() = default;
        virtual bool advance() = 0;
        virtual void complete() = 0;
    };

    // Single type-erased progress engine per locality.
    class shm_engine
    {
    public:
        static shm_engine& get()
        {
            static shm_engine engine;
            return engine;
        }

        void add(std::unique_ptr<shm_op_base> op)
        {
            bool done = false;
            {
                std::lock_guard l(mtx_);
                done = op->advance();
                if (!done)
                {
                    ops_.push_back(HPX_MOVE(op));
                    count_.fetch_add(1, std::memory_order_seq_cst);
                }
            }
            if (done)
            {
                op->complete();
                return;
            }
            start_poller();
        }

    private:
        shm_engine()
        {
            progress_hooks().push_back(&shm_engine::progress_hook);
        }

        static bool progress_hook()
        {
            return get().pass();
        }

        bool pass()
        {
            if (count_.load(std::memory_order_seq_cst) == 0)
            {
                return false;
            }
            std::vector<std::unique_ptr<shm_op_base>> completed;
            {
                std::unique_lock l(mtx_, std::try_to_lock);
                if (!l.owns_lock())
                {
                    return false;
                }
                for (std::size_t i = 0; i != ops_.size();)
                {
                    if (ops_[i]->advance())
                    {
                        completed.push_back(HPX_MOVE(ops_[i]));
                        ops_[i] = HPX_MOVE(ops_.back());
                        ops_.pop_back();
                        count_.fetch_sub(1, std::memory_order_seq_cst);
                    }
                    else
                    {
                        ++i;
                    }
                }
            }
            for (auto& op : completed)
            {
                op->complete();
            }
            return !completed.empty();
        }

        void start_poller()
        {
            if (poller_running_.exchange(true, std::memory_order_seq_cst))
            {
                return;
            }
            hpx::post([this] {
                for (;;)
                {
                    while (count_.load(std::memory_order_seq_cst) > 0)
                    {
                        pass();
                        parcel_progress();
                        hpx::this_thread::yield();
                    }
                    poller_running_.store(false, std::memory_order_seq_cst);
                    if (count_.load(std::memory_order_seq_cst) == 0 ||
                        poller_running_.exchange(
                            true, std::memory_order_seq_cst))
                    {
                        break;
                    }
                }
            });
        }

        hpx::spinlock mtx_;
        std::vector<std::unique_ptr<shm_op_base>> ops_;
        std::atomic<std::size_t> count_{0};
        std::atomic<bool> poller_running_{false};
    };

    inline std::string shm_host_info()
    {
        char host[256] = {};
        ::gethostname(host, sizeof(host) - 1);
        return std::string(host) + '\n' + std::to_string(::getpid()) + '\n' +
            std::to_string(hpx::get_locality_id());
    }
}}    // namespace lowlevel::detail
