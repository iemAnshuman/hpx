//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file payload.hpp
/// The message header and the shared value that all transports carry.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>

#include <atomic>
#include <cstdint>
#include <memory>

namespace lowlevel {

    ///////////////////////////////////////////////////////////////////////////
    /// Routing data of one message. Bitwise serializable.
    struct msg_header
    {
        std::uint64_t comm;
        std::uint64_t generation;
        std::uint32_t round;
        std::uint32_t sender;
        std::uint32_t dest;
        std::uint32_t reserved;
    };

    /// Minimal bitwise-serializable payload for synchronization-only
    /// collectives such as barrier.
    struct empty_payload
    {
        std::uint8_t dummy = 0;
    };
}    // namespace lowlevel

HPX_IS_BITWISE_SERIALIZABLE(lowlevel::msg_header)
HPX_IS_BITWISE_SERIALIZABLE(lowlevel::empty_payload)

namespace lowlevel {

    ///////////////////////////////////////////////////////////////////////////
    /// A value with shared ownership. A copy costs one reference count, so
    /// one value can go to many peers and stay in the local state without a
    /// deep copy. The pointee does not change while it is shared, which
    /// lets the parcel layer send large arrays without a copy.
    template <typename T>
    class shared_payload
    {
    public:
        shared_payload() = default;

        explicit shared_payload(T&& value)
          : data_(std::make_shared<T>(HPX_MOVE(value)))
        {
        }

        explicit shared_payload(T const& value)
          : data_(std::make_shared<T>(value))
        {
        }

        explicit operator bool() const noexcept
        {
            return static_cast<bool>(data_);
        }

        T const& get() const noexcept
        {
            return *data_;
        }

        // Only valid if unique() returned true.
        T& get_mutable() noexcept
        {
            return *data_;
        }

        // True if no other owner exists. Nobody else can become an owner
        // then, so the value can be changed or moved from.
        [[nodiscard]] bool unique() const noexcept
        {
            if (data_.use_count() == 1)
            {
                std::atomic_thread_fence(std::memory_order_acquire);
                return true;
            }
            return false;
        }

        // An empty payload gives a default value (a site without a part
        // in the operation).
        T take()
        {
            if (!data_)
            {
                return T();
            }
            return unique() ? HPX_MOVE(*data_) : T(*data_);
        }

    private:
        friend class hpx::serialization::access;

        template <typename Archive>
        void save(Archive& ar, unsigned) const
        {
            ar << *data_;
        }

        template <typename Archive>
        void load(Archive& ar, unsigned)
        {
            data_ = std::make_shared<T>();
            ar >> *data_;
        }

        HPX_SERIALIZATION_SPLIT_MEMBER();

        std::shared_ptr<T> data_;
    };

    /// Hand a received message to the operation it belongs to. Every
    /// transport ends here.
    template <typename T>
    void deliver(msg_header header, shared_payload<T> payload);
}    // namespace lowlevel
