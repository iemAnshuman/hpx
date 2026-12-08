//  Copyright (c) 2026 Anshuman Agrawal
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Inputs, reduction operations and result checks of the benchmark. Every
// value depends only on (site, generation, element), so each site can check
// its result without talking to the others.

#pragma once

#include <hpx/config.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using data_type = std::vector<int>;

struct vector_adder
{
    data_type operator()(data_type const& a, data_type const& b) const
    {
        if (a.empty())
            return b;
        if (b.empty())
            return a;
        data_type result(a.size());
        for (std::size_t i = 0; i != a.size(); ++i)
        {
            result[i] = a[i] + b[i];
        }
        return result;
    }

    template <typename Archive>
    void serialize(Archive&, unsigned)
    {
    }
};

// Adds into the left operand when the collective hands it over by value.
struct vector_adder_in_place
{
    data_type operator()(data_type const& a, data_type const& b) const
    {
        return vector_adder{}(a, b);
    }

    data_type operator()(data_type&& a, data_type const& b) const
    {
        if (a.empty())
            return b;
        if (b.empty())
            return HPX_MOVE(a);
        for (std::size_t i = 0; i != a.size(); ++i)
        {
            a[i] += b[i];
        }
        return HPX_MOVE(a);
    }

    template <typename Archive>
    void serialize(Archive&, unsigned)
    {
    }
};

// x -> mul * x + add, modulo a prime. Composition is associative but not
// commutative, so a scan that combines in the wrong order gives a wrong
// result.
struct affine_pair
{
    std::int32_t mul = 1;
    std::int32_t add = 0;

    friend bool operator==(affine_pair const&, affine_pair const&) = default;

    template <typename Archive>
    void serialize(Archive& ar, unsigned)
    {
        ar & mul & add;
    }
};

struct affine_compose
{
    affine_pair operator()(affine_pair const& a, affine_pair const& b) const
    {
        constexpr std::int32_t prime = 10007;
        return affine_pair{
            static_cast<std::int32_t>((a.mul * b.mul) % prime),
            static_cast<std::int32_t>((a.mul * b.add + a.add) % prime)};
    }

    template <typename Archive>
    void serialize(Archive&, unsigned)
    {
    }
};

struct vector_double_max
{
    std::vector<double> operator()(
        std::vector<double> const& a, std::vector<double> const& b) const
    {
        std::vector<double> result(a.size());
        for (std::size_t i = 0; i != a.size(); ++i)
        {
            result[i] = (std::max) (a[i], b[i]);
        }
        return result;
    }
};

inline int element(std::size_t site, std::size_t gen, std::size_t j)
{
    return static_cast<int>((site + 1) * (j % 7 + 1) + gen % 1000);
}

inline data_type make_input(std::size_t site, std::size_t gen, std::size_t count)
{
    data_type v(count);
    for (std::size_t j = 0; j != count; ++j)
    {
        v[j] = element(site, gen, j);
    }
    return v;
}

// Sum of the inputs of sites 0 .. n-1.
inline bool check_sum(
    data_type const& v, std::size_t n, std::size_t gen, std::size_t count)
{
    if (v.size() != count)
    {
        return false;
    }
    for (std::size_t j = 0; j != count; ++j)
    {
        auto const expected =
            static_cast<int>(n * (n + 1) / 2 * (j % 7 + 1) + n * (gen % 1000));
        if (v[j] != expected)
        {
            return false;
        }
    }
    return true;
}

// An exclusive scan at site 0 has no terms: any all-zero value is fine.
inline bool check_prefix_sum(data_type const& v, std::size_t num_terms,
    std::size_t gen, std::size_t count)
{
    if (num_terms == 0)
    {
        return std::all_of(v.begin(), v.end(), [](int x) { return x == 0; });
    }
    return check_sum(v, num_terms, gen, count);
}

inline bool check_site(
    data_type const& v, std::size_t site, std::size_t gen, std::size_t count)
{
    if (v.size() != count)
    {
        return false;
    }
    for (std::size_t j = 0; j != count; ++j)
    {
        if (v[j] != element(site, gen, j))
        {
            return false;
        }
    }
    return true;
}

inline bool check_all(std::vector<data_type> const& v, std::size_t n,
    std::size_t gen, std::size_t count)
{
    if (v.size() != n)
    {
        return false;
    }
    for (std::size_t s = 0; s != n; ++s)
    {
        if (!check_site(v[s], s, gen, count))
        {
            return false;
        }
    }
    return true;
}

inline std::vector<data_type> make_scatter_input(
    std::size_t n, std::size_t gen, std::size_t count)
{
    std::vector<data_type> vals;
    vals.reserve(n);
    for (std::size_t s = 0; s != n; ++s)
    {
        vals.push_back(make_input(s, gen, count));
    }
    return vals;
}

// The part for site dst looks like the input of a virtual site site * n + dst.
inline std::vector<data_type> make_a2a_input(
    std::size_t site, std::size_t n, std::size_t gen, std::size_t count)
{
    std::vector<data_type> vals;
    vals.reserve(n);
    for (std::size_t dst = 0; dst != n; ++dst)
    {
        vals.push_back(make_input(site * n + dst, gen, count));
    }
    return vals;
}

inline bool check_a2a(std::vector<data_type> const& v, std::size_t site,
    std::size_t n, std::size_t gen, std::size_t count)
{
    if (v.size() != n)
    {
        return false;
    }
    for (std::size_t src = 0; src != n; ++src)
    {
        if (!check_site(v[src], src * n + site, gen, count))
        {
            return false;
        }
    }
    return true;
}
