//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file communicator.hpp
///
/// shm_communicator: groups the sites by node and sets up the shared memory
/// of each node and the communicators between the node leaders.

#pragma once

#include <lowlevel/mailbox_collectives.hpp>
#include <lowlevel/shm/detail.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lowlevel {

    ///////////////////////////////////////////////////////////////////////////
    /// Untyped two-level communicator: POSIX shared memory inside a node +
    /// HPX parcels between node leaders. One communicator instance serves all
    /// 10 collectives and arbitrary value types.
    class shm_communicator
    {
    public:
        shm_communicator() = default;

        shm_communicator(std::string const& basename,
            hpx::collectives::num_sites_arg num_sites,
            hpx::collectives::this_site_arg this_site,
            reduce_algorithm leader_algorithm =
                reduce_algorithm::recursive_multiplying,
            std::uint32_t parameter = 2)
          : state_(std::make_shared<detail::shm_state>())
        {
            using hpx::collectives::all_gather;
            using hpx::collectives::generation_arg;
            auto const n = static_cast<std::uint32_t>(num_sites.argument_);
            auto const site = static_cast<std::uint32_t>(this_site.argument_);

            auto const setup = hpx::collectives::create_communicator(
                (basename + "shm_setup/").c_str(), num_sites, this_site);
            std::vector<std::string> const info = all_gather(
                setup, detail::shm_host_info(), this_site, generation_arg(1))
                                                      .get();

            // Test only: LOWLEVEL_SHM_GROUP=k splits one host into groups of
            // k sites so multi-node leader paths can be verified on one host.
            char const* const group_env = std::getenv("LOWLEVEL_SHM_GROUP");
            std::uint32_t const group = group_env ?
                static_cast<std::uint32_t>(std::stoul(group_env)) :
                0;
            auto host = [&](std::uint32_t s) {
                std::string h = info[s].substr(0, info[s].find('\n'));
                return group == 0 ? h : h + '#' + std::to_string(s / group);
            };
            auto field = [&](std::uint32_t s, int which) {
                std::size_t const a = info[s].find('\n');
                std::size_t const b = info[s].find('\n', a + 1);
                return which == 1 ? info[s].substr(a + 1, b - a - 1) :
                                    info[s].substr(b + 1);
            };

            detail::shm_state& st = *state_;
            st.num_sites = n;
            st.this_site = site;
            st.site_to_node.resize(n);
            st.site_to_local_index.resize(n);

            std::vector<std::string> node_hosts;
            std::vector<std::uint32_t> leaders;
            for (std::uint32_t s = 0; s != n; ++s)
            {
                std::string h = host(s);
                std::uint32_t nd = 0;
                for (; nd != node_hosts.size(); ++nd)
                {
                    if (node_hosts[nd] == h)
                    {
                        break;
                    }
                }
                if (nd == node_hosts.size())
                {
                    node_hosts.push_back(HPX_MOVE(h));
                    leaders.push_back(s);
                    st.node_sites.emplace_back();
                }
                st.site_to_node[s] = nd;
                st.site_to_local_index[s] =
                    static_cast<std::uint32_t>(st.node_sites[nd].size());
                st.node_sites[nd].push_back(s);
            }

            st.nodes = static_cast<std::uint32_t>(leaders.size());
            st.node = st.site_to_node[site];
            st.local_sites = st.node_sites[st.node];
            st.local_count = static_cast<std::uint32_t>(st.local_sites.size());
            st.local_index = st.site_to_local_index[site];

            // Check whether global site order matches (node, local_index),
            // and whether every node has only a single site.
            st.nodes_contiguous = true;
            st.all_single_site = true;
            std::uint32_t expected_site = 0;
            for (std::uint32_t nd = 0; nd != st.nodes; ++nd)
            {
                if (st.node_sites[nd].size() > 1)
                {
                    st.all_single_site = false;
                }
                for (std::uint32_t s : st.node_sites[nd])
                {
                    if (s != expected_site++)
                    {
                        st.nodes_contiguous = false;
                    }
                }
            }

            // Full-site HPX parcel fallback communicator.
            std::vector<std::uint32_t> all_localities(n);
            for (std::uint32_t s = 0; s != n; ++s)
            {
                all_localities[s] =
                    static_cast<std::uint32_t>(std::stoul(field(s, 2)));
            }
            st.full_comm = communicator(basename + "shm_full/", this_site,
                all_localities,
                make_schedules(n, leader_algorithm, parameter));

            if (st.local_count > 1)
            {
                std::uint32_t h = 2166136261u;
                for (char const ch : basename)
                {
                    h = (h ^ static_cast<unsigned char>(ch)) * 16777619u;
                }
                std::string const name = "/llg" + std::to_string(h) + "_" +
                    field(st.local_sites[0], 1) + "_" + std::to_string(st.node);
                std::size_t const slot_count =
                    (2 * static_cast<std::size_t>(st.local_count) + 1) *
                    detail::shm_depth;
                std::size_t const bytes = slot_count * sizeof(detail::shm_slot);

                bool const leader = st.local_index == 0;
                if (leader)
                {
                    st.mapping = std::make_shared<detail::shm_mapping>(
                        name, bytes, true);
                    auto* const p =
                        static_cast<detail::shm_slot*>(st.mapping->data());
                    for (std::size_t i = 0; i != slot_count; ++i)
                    {
                        new (p + i) detail::shm_slot();
                    }
                }
                all_gather(setup, 0, this_site, generation_arg(2)).get();
                if (!leader)
                {
                    st.mapping = std::make_shared<detail::shm_mapping>(
                        name, bytes, false);
                }
                all_gather(setup, 0, this_site, generation_arg(3)).get();
                if (leader)
                {
                    ::shm_unlink(name.c_str());
                }

                st.up_slots =
                    static_cast<detail::shm_slot*>(st.mapping->data());
                st.down_slots = st.up_slots +
                    static_cast<std::size_t>(st.local_count) *
                        detail::shm_depth;
                st.bcast_slots = st.down_slots +
                    static_cast<std::size_t>(st.local_count) *
                        detail::shm_depth;

                std::vector<std::uint32_t> local_localities;
                local_localities.reserve(st.local_count);
                for (std::uint32_t s : st.local_sites)
                {
                    local_localities.push_back(all_localities[s]);
                }
                st.local_comm = communicator(
                    basename + "shm_local_" + std::to_string(st.node) + "/",
                    hpx::collectives::this_site_arg(st.local_index),
                    local_localities,
                    make_schedules(st.local_count, leader_algorithm, parameter));
            }
            else
            {
                all_gather(setup, 0, this_site, generation_arg(2)).get();
                all_gather(setup, 0, this_site, generation_arg(3)).get();
            }

            if (st.local_index == 0 && st.nodes > 1)
            {
                std::vector<std::uint32_t> leader_localities;
                leader_localities.reserve(st.nodes);
                for (std::uint32_t s : leaders)
                {
                    leader_localities.push_back(all_localities[s]);
                }
                st.leaders = communicator(basename + "shm_leaders/",
                    hpx::collectives::this_site_arg(st.node), leader_localities,
                    make_schedules(st.nodes, leader_algorithm, parameter));
            }
        }

        [[nodiscard]] std::shared_ptr<detail::shm_state const> state()
            const noexcept
        {
            return state_;
        }

    private:
        std::shared_ptr<detail::shm_state> state_;
    };
}    // namespace lowlevel
