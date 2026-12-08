//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file progress.hpp
///
/// Lets a thread that polls for a result drive the work that produces it.

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/modules/parcelset.hpp>

#include <vector>

namespace lowlevel {

    namespace detail {

        // Engines that must run in a polling thread (the shared memory
        // engine). They register while the communicators are set up, before
        // any operation runs.
        inline std::vector<bool (*)()>& progress_hooks()
        {
            static std::vector<bool (*)()> hooks;
            return hooks;
        }
    }    // namespace detail

    /// Run the background work of the parcelports (send and receive of
    /// parcels) in the calling thread. A thread that polls keeps its worker
    /// busy, and a busy worker runs this work only after many passes of the
    /// scheduling loop: a parcel then waits for milliseconds.
    inline bool parcel_progress()
    {
        return hpx::parcelset::do_background_work(hpx::get_worker_thread_num(),
            hpx::parcelset::parcelport_background_mode::all);
    }

    /// Make progress on all registered engines and on the parcelports in the
    /// calling thread. Returns false if no engine is registered, then the
    /// caller must let the scheduler run.
    inline bool progress()
    {
        auto const& hooks = detail::progress_hooks();
        for (auto* hook : hooks)
        {
            hook();
        }
        parcel_progress();
        return !hooks.empty();
    }
}    // namespace lowlevel
