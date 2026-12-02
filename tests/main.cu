// cuNSearch test suite: compares the GPU neighborhood search with a brute-force search.
//
// Usage: cuNSearchTests [test name substring ...]
//   Without arguments all tests are run. Returns the number of failed tests.

#include "cuNSearch.h"
#include "BruteForceCheck.h"

#include <array>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <string>
#include <vector>

using namespace cuNSearch;
using Real3 = std::array<Real, 3>;

namespace
{
	// ---------------------------------------------------------------------------------------------
	// Test data generators
	// ---------------------------------------------------------------------------------------------

	std::vector<Real3> random_box(std::size_t n, Real3 const& lo, Real3 const& hi, unsigned int seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<double> u(0.0, 1.0);
		std::vector<Real3> pts(n);
		for (auto& p : pts)
			for (int k = 0; k < 3; k++)
				p[k] = static_cast<Real>(lo[k] + (hi[k] - lo[k]) * u(rng));
		return pts;
	}

	// Lattice points inside a sphere (the CompactNSearch demo setup), randomly shuffled.
	// Many pairs lie exactly on the search radius, which exercises the boundary handling.
	std::vector<Real3> lattice_sphere(std::size_t N, Real r_omega, unsigned int seed)
	{
		std::vector<Real3> pts;
		for (unsigned int i = 0; i < N; ++i)
			for (unsigned int j = 0; j < N; ++j)
				for (unsigned int k = 0; k < N; ++k)
				{
					Real3 x = { {
						r_omega * static_cast<Real>(2.0 * i / double(N - 1) - 1.0),
						r_omega * static_cast<Real>(2.0 * j / double(N - 1) - 1.0),
						r_omega * static_cast<Real>(2.0 * k / double(N - 1) - 1.0) } };
					if (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < r_omega * r_omega)
					{
						for (auto& c : x) c += static_cast<Real>(0.35);
						pts.push_back(x);
					}
				}
		std::shuffle(pts.begin(), pts.end(), std::mt19937(seed));
		return pts;
	}

	// Radius that gives approximately `targetNeighbors` neighbors for n uniformly distributed
	// points in a box of the given volume.
	Real radius_for(std::size_t n, double volume, double targetNeighbors)
	{
		const double pi = 3.14159265358979323846;
		double density = n / volume;
		return static_cast<Real>(std::cbrt(3.0 * targetNeighbors / (4.0 * pi * density)));
	}

	void jitter(std::vector<Real3>& pts, Real amount, unsigned int seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<double> u(-1.0, 1.0);
		for (auto& p : pts)
			for (auto& c : p)
				c += static_cast<Real>(amount * u(rng));
	}

	bool check(NeighborhoodSearch const& nsearch, std::vector<std::vector<Real3>*> const& sets, std::string const& label)
	{
		std::vector<Real3 const*> ptrs;
		for (auto* s : sets) ptrs.push_back(s->data());
		return BruteForce::compare_all_with_bruteforce_search(nsearch, ptrs, label);
	}

	bool expect(bool condition, std::string const& message)
	{
		std::cout << (condition ? "[ OK ] " : "[FAIL] ") << message << std::endl;
		return condition;
	}

	double average_index_distance(NeighborhoodSearch const& nsearch, unsigned int setId)
	{
		auto const& d = nsearch.point_set(setId);
		double sum = 0.0;
		std::size_t count = 0;
		for (unsigned int i = 0; i < d.n_points(); ++i)
			for (unsigned int j = 0; j < d.n_neighbors(setId, i); ++j)
			{
				sum += std::abs(double(i) - double(d.neighbor(setId, i, j)));
				count++;
			}
		return count ? sum / count : 0.0;
	}

	// ---------------------------------------------------------------------------------------------
	// Tests
	// ---------------------------------------------------------------------------------------------

	bool test_single_set_random()
	{
		const std::size_t n = 20000;
		auto pts = random_box(n, { 0, 0, 0 }, { 1, 1, 1 }, 1);
		NeighborhoodSearch nsearch(radius_for(n, 1.0, 30.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check(nsearch, { &pts }, "single set, uniform random");
	}

	bool test_single_set_lattice_sphere()
	{
		const std::size_t N = 30;
		const Real r_omega = static_cast<Real>(0.15);
		auto pts = lattice_sphere(N, r_omega, 2);
		NeighborhoodSearch nsearch(static_cast<Real>(2.0) * (static_cast<Real>(2.0) * r_omega / static_cast<Real>(N - 1)));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check(nsearch, { &pts }, "single set, lattice sphere");
	}

	bool test_negative_and_offset_coordinates()
	{
		const std::size_t n = 15000;
		auto pts = random_box(n, { -105, -3, 47 }, { -103, -1, 49 }, 3);
		NeighborhoodSearch nsearch(radius_for(n, 8.0, 25.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check(nsearch, { &pts }, "negative / offset coordinates");
	}

	bool test_planar_points()
	{
		// All points share the same z coordinate (degenerate bounding box in z).
		const std::size_t n = 10000;
		auto pts = random_box(n, { 0, 0, 0.5 }, { 1, 1, 0.5 }, 4);
		const double pi = 3.14159265358979323846;
		NeighborhoodSearch nsearch(static_cast<Real>(std::sqrt(20.0 / (pi * n))));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check(nsearch, { &pts }, "planar points");
	}

	bool test_two_identical_sets()
	{
		auto a = random_box(10000, { 0, 0, 0 }, { 1, 1, 1 }, 5);
		auto b = a;
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size());
		nsearch.find_neighbors();
		return check(nsearch, { &a, &b }, "two identical sets");
	}

	bool test_two_different_sets()
	{
		// Partially overlapping boxes with different sizes and densities.
		auto a = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 6);
		auto b = random_box(12000, { 0.5, 0.25, -0.2 }, { 1.7, 1.1, 0.8 }, 7);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size());
		nsearch.find_neighbors();
		return check(nsearch, { &a, &b }, "two different sets");
	}

	bool test_activation_table()
	{
		auto a = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 8);
		auto b = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 9);
		auto c = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 10);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size(), true, true, true);
		nsearch.add_point_set(b.front().data(), b.size(), true, false, true);  // b searches nobody
		nsearch.add_point_set(c.front().data(), c.size(), true, true, false);  // c is found by nobody
		bool ok = true;
		ok &= expect(nsearch.is_active(0, 1) && !nsearch.is_active(1, 0) && !nsearch.is_active(0, 2) && nsearch.is_active(2, 0),
			"activation table from add_point_set flags");
		nsearch.set_active(0u, 0u, false);
		ok &= expect(!nsearch.is_active(0, 0), "set_active(i, j, false)");
		nsearch.find_neighbors();
		ok &= check(nsearch, { &a, &b, &c }, "activation table");
		return ok;
	}

	bool test_z_sort()
	{
		const std::size_t n = 20000;
		auto pts = random_box(n, { 0, 0, 0 }, { 1, 1, 1 }, 11);
		const auto original = pts;
		std::vector<unsigned int> ids(n);
		std::iota(ids.begin(), ids.end(), 0u);

		NeighborhoodSearch nsearch(radius_for(n, 1.0, 30.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		double before = average_index_distance(nsearch, 0);

		// cuNSearch builds the sort table in find_neighbors(); z_sort() itself is a no-op.
		nsearch.z_sort();
		nsearch.point_set(0).sort_field(pts.data());
		nsearch.point_set(0).sort_field(ids.data());

		bool ok = true;
		bool consistent = true, permutation = true;
		std::vector<char> seen(n, 0);
		for (std::size_t k = 0; k < n; k++)
		{
			if (ids[k] >= n || seen[ids[k]]) { permutation = false; break; }
			seen[ids[k]] = 1;
			consistent &= pts[k] == original[ids[k]];
		}
		ok &= expect(permutation, "sort_field produces a permutation");
		ok &= expect(permutation && consistent, "sort_field reorders different fields consistently");

		nsearch.find_neighbors();
		double after = average_index_distance(nsearch, 0);
		ok &= expect(after < before, "z-sort reduces average index distance (" + std::to_string(before) + " -> " + std::to_string(after) + ")");
		ok &= check(nsearch, { &pts }, "after z-sort");
		return ok;
	}

	bool test_moving_points()
	{
		const std::size_t n = 15000;
		auto a = random_box(n, { 0, 0, 0 }, { 1, 1, 1 }, 12);
		auto b = random_box(n / 2, { 0, 0, 0 }, { 1, 1, 1 }, 13);
		NeighborhoodSearch nsearch(radius_for(n, 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size());
		bool ok = true;
		for (int step = 0; step < 10; step++)
		{
			nsearch.find_neighbors();
			ok &= check(nsearch, { &a, &b }, "moving points, step " + std::to_string(step));
			// Large displacements, so that the bounding box and grid change between steps.
			jitter(a, static_cast<Real>(0.02 * (step + 1)), 100 + step);
			jitter(b, static_cast<Real>(0.02 * (step + 1)), 200 + step);
		}
		return ok;
	}

	bool test_static_point_set()
	{
		// Set 1 is a static "boundary" set, set 0 moves through it.
		auto fluid = random_box(8000, { 0.2, 0.2, 0.2 }, { 0.6, 0.6, 0.6 }, 14);
		auto boundary = random_box(12000, { 0, 0, 0 }, { 1, 1, 0.1 }, 15);
		NeighborhoodSearch nsearch(static_cast<Real>(0.03));
		nsearch.add_point_set(fluid.front().data(), fluid.size(), true);
		nsearch.add_point_set(boundary.front().data(), boundary.size(), false);
		bool ok = true;
		for (int step = 0; step < 6; step++)
		{
			nsearch.find_neighbors();
			ok &= check(nsearch, { &fluid, &boundary }, "static point set, step " + std::to_string(step));
			for (auto& p : fluid) p[2] -= static_cast<Real>(0.06);  // fall onto the boundary
		}
		return ok;
	}

	bool test_set_radius()
	{
		const std::size_t n = 15000;
		auto pts = random_box(n, { 0, 0, 0 }, { 1, 1, 1 }, 16);
		NeighborhoodSearch nsearch(radius_for(n, 1.0, 10.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		bool ok = check(nsearch, { &pts }, "set_radius, initial radius");
		nsearch.set_radius(radius_for(n, 1.0, 40.0));
		nsearch.find_neighbors();
		ok &= check(nsearch, { &pts }, "set_radius, larger radius");
		nsearch.set_radius(radius_for(n, 1.0, 5.0));
		nsearch.find_neighbors();
		ok &= check(nsearch, { &pts }, "set_radius, smaller radius");
		return ok;
	}

	bool test_resize_point_set()
	{
		auto pts = random_box(10000, { 0, 0, 0 }, { 1, 1, 1 }, 17);
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 25.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		bool ok = check(nsearch, { &pts }, "resize, before");

		// Append new points (existing points keep their positions).
		auto extra = random_box(5000, { 0, 0, 0 }, { 1.2, 1.2, 1.2 }, 18);
		pts.insert(pts.end(), extra.begin(), extra.end());
		nsearch.resize_point_set(0, pts.front().data(), pts.size());
		nsearch.find_neighbors();
		ok &= expect(nsearch.point_set(0).n_points() == pts.size(), "resize_point_set updates n_points");
		ok &= check(nsearch, { &pts }, "resize, after growing");

		// Shrink again.
		pts.resize(7000);
		nsearch.resize_point_set(0, pts.front().data(), pts.size());
		nsearch.find_neighbors();
		ok &= check(nsearch, { &pts }, "resize, after shrinking");
		return ok;
	}

	bool test_resize_static_point_set()
	{
		// Static point sets are only updated once; after resize_point_set() they must be rebuilt.
		auto fluid = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 21);
		auto boundary = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 22);
		NeighborhoodSearch nsearch(radius_for(fluid.size(), 1.0, 25.0));
		nsearch.add_point_set(fluid.front().data(), fluid.size(), true);
		nsearch.add_point_set(boundary.front().data(), boundary.size(), false);
		nsearch.find_neighbors();
		bool ok = check(nsearch, { &fluid, &boundary }, "static set, before resize");

		auto extra = random_box(4000, { 0, 0, 0 }, { 1, 1, 1 }, 23);
		boundary.insert(boundary.end(), extra.begin(), extra.end());
		nsearch.resize_point_set(1, boundary.front().data(), boundary.size());
		nsearch.find_neighbors();
		ok &= check(nsearch, { &fluid, &boundary }, "static set, after growing");

		boundary.resize(3000);
		nsearch.resize_point_set(1, boundary.front().data(), boundary.size());
		nsearch.find_neighbors();
		ok &= check(nsearch, { &fluid, &boundary }, "static set, after shrinking");
		return ok;
	}

	bool test_coincident_points()
	{
		// Duplicate positions: cuNSearch excludes pairs with distance 0 (0 < d^2 < r^2).
		auto pts = random_box(5000, { 0, 0, 0 }, { 1, 1, 1 }, 19);
		pts.insert(pts.end(), pts.begin(), pts.begin() + 1000);
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 20.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check(nsearch, { &pts }, "coincident points");
	}

	bool test_find_neighbors_points_unchanged()
	{
		auto pts = random_box(10000, { 0, 0, 0 }, { 1, 1, 1 }, 20);
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 25.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		bool ok = check(nsearch, { &pts }, "find_neighbors(true)");
		nsearch.find_neighbors(false);
		ok &= check(nsearch, { &pts }, "find_neighbors(false) without position change");
		return ok;
	}

	// ---------------------------------------------------------------------------------------------
	// Single point queries
	// ---------------------------------------------------------------------------------------------

	bool check_single(NeighborhoodSearch& nsearch, std::vector<std::vector<Real3>*> const& sets, std::string const& label,
		bool compareWithBatch = true, std::size_t stride = 1)
	{
		std::vector<Real3 const*> ptrs;
		for (auto* s : sets) ptrs.push_back(s->data());
		return BruteForce::compare_single_query_with_bruteforce_search(nsearch, ptrs, label, std::cout, true, compareWithBatch, stride);
	}

	bool test_single_query()
	{
		auto a = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 30);
		auto b = random_box(12000, { 0.5, 0.25, -0.2 }, { 1.7, 1.1, 0.8 }, 31);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size());
		nsearch.find_neighbors();
		return check_single(nsearch, { &a, &b }, "single query, two sets");
	}

	bool test_single_query_lattice()
	{
		// Many pairs exactly at the search radius: the single query must agree with find_neighbors().
		const std::size_t N = 30;
		const Real r_omega = static_cast<Real>(0.15);
		auto pts = lattice_sphere(N, r_omega, 32);
		NeighborhoodSearch nsearch(static_cast<Real>(2.0) * (static_cast<Real>(2.0) * r_omega / static_cast<Real>(N - 1)));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		return check_single(nsearch, { &pts }, "single query, lattice sphere");
	}

	bool test_single_query_activation_table()
	{
		auto a = random_box(4000, { 0, 0, 0 }, { 1, 1, 1 }, 33);
		auto b = random_box(4000, { 0, 0, 0 }, { 1, 1, 1 }, 34);
		auto c = random_box(4000, { 0, 0, 0 }, { 1, 1, 1 }, 35);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size(), true, true, true);
		nsearch.add_point_set(b.front().data(), b.size(), true, false, true);  // b searches nobody
		nsearch.add_point_set(c.front().data(), c.size(), true, true, false);  // c is found by nobody
		nsearch.set_active(0u, 0u, false);
		nsearch.find_neighbors();
		// check_single verifies that the lists of inactive pairs are empty.
		return check_single(nsearch, { &a, &b, &c }, "single query, activation table");
	}

	bool test_single_query_before_find_neighbors()
	{
		// No find_neighbors() call: the query has to build the search grids itself.
		auto pts = random_box(6000, { 0, 0, 0 }, { 1, 1, 1 }, 36);
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 25.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		bool ok = check_single(nsearch, { &pts }, "single query without find_neighbors()", false);

		// After set_radius() the grids must be rebuilt for the new radius.
		nsearch.set_radius(radius_for(pts.size(), 1.0, 50.0));
		ok &= check_single(nsearch, { &pts }, "single query after set_radius()", false);
		return ok;
	}

	bool test_single_query_moving_points()
	{
		// Documented usage: after changing positions, call update_point_sets() before querying.
		auto a = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 37);
		auto b = random_box(4000, { 0, 0, 0 }, { 1, 1, 1 }, 38);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size());
		nsearch.find_neighbors();
		bool ok = true;
		for (int step = 0; step < 3; step++)
		{
			jitter(a, static_cast<Real>(0.05), 300 + step);
			jitter(b, static_cast<Real>(0.05), 400 + step);
			nsearch.update_point_sets();
			ok &= check_single(nsearch, { &a, &b }, "single query after update_point_sets(), step " + std::to_string(step), false, 3);
		}
		return ok;
	}

	bool test_single_query_many_neighbors()
	{
		// ~150 neighbors per point: both find_neighbors() (formerly truncated at 70 neighbors) and the
		// single query must return the complete lists (check_single also compares them).
		auto pts = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 39);
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 150.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.find_neighbors();
		std::vector<std::vector<unsigned int>> neighbors;
		std::size_t maxCount = 0;
		for (unsigned int i = 0; i < 1000; i++)
		{
			nsearch.find_neighbors(0, i, neighbors);
			maxCount = std::max(maxCount, neighbors[0].size());
		}
		std::size_t maxBatch = 0;
		for (unsigned int i = 0; i < nsearch.point_set(0).n_points(); i++)
			maxBatch = std::max(maxBatch, nsearch.point_set(0).n_neighbors(0, i));
		bool ok = expect(maxCount > BruteForce::FormerMaxNeighbors && maxBatch > BruteForce::FormerMaxNeighbors,
			"lists longer than " + std::to_string(BruteForce::FormerMaxNeighbors) + " neighbors (max " + std::to_string(maxBatch) + ")");
		ok &= check(nsearch, { &pts }, "find_neighbors(), ~150 neighbors");
		ok &= check_single(nsearch, { &pts }, "single query, ~150 neighbors", true, 4);
		return ok;
	}

	bool test_single_query_position()
	{
		// find_neighbors(x, neighbors) for arbitrary positions, inside and outside of the point clouds.
		auto a = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 40);
		auto b = random_box(6000, { 0.5, 0.5, 0.5 }, { 1.5, 1.5, 1.5 }, 41);
		NeighborhoodSearch nsearch(radius_for(a.size(), 1.0, 25.0));
		nsearch.add_point_set(a.front().data(), a.size());
		nsearch.add_point_set(b.front().data(), b.size(), true, false, false);  // activation is ignored for positions
		nsearch.find_neighbors();

		// Query positions: random (partly outside of both boxes), far away, and existing points.
		auto queries = random_box(2000, { -0.2, -0.2, -0.2 }, { 1.7, 1.7, 1.7 }, 42);
		queries.push_back({ { static_cast<Real>(1e6), static_cast<Real>(-1e6), static_cast<Real>(1e6) } });
		queries.push_back({ { static_cast<Real>(-1e30), static_cast<Real>(0), static_cast<Real>(0) } });
		queries.insert(queries.end(), a.begin(), a.begin() + 200);

		std::vector<std::vector<std::vector<unsigned int>>> lists(2, std::vector<std::vector<unsigned int>>(queries.size()));
		std::vector<std::vector<unsigned int>> neighbors;
		bool structureOk = true;
		for (std::size_t q = 0; q < queries.size(); q++)
		{
			nsearch.find_neighbors(queries[q].data(), neighbors);
			structureOk &= neighbors.size() == 2;
			if (neighbors.size() == 2)
			{
				lists[0][q] = neighbors[0];
				lists[1][q] = neighbors[1];
			}
		}
		bool ok = expect(structureOk, "position query returns one list per point set");
		ok &= expect(lists[0][2000].empty() && lists[1][2000].empty() && lists[0][2001].empty() && lists[1][2001].empty(),
			"far away positions have no neighbors");

		std::vector<Real3>* sets[2] = { &a, &b };
		for (int j = 0; j < 2; j++)
		{
			auto r = BruteForce::compare_lists(queries.data(), queries.size(), sets[j]->data(), sets[j]->size(), nsearch.radius(),
				[&](std::size_t q, std::vector<unsigned int>& list) { list = lists[j][q]; },
				static_cast<std::size_t>(-1),
				[](std::size_t, std::vector<unsigned int>&) { return false; });
			r.print(std::cout, "position query (set " + std::to_string(j) + ")");
			ok &= r.ok();
		}
		return ok;
	}

	bool test_single_query_invalid_arguments()
	{
		auto pts = random_box(100, { 0, 0, 0 }, { 1, 1, 1 }, 43);
		NeighborhoodSearch nsearch(static_cast<Real>(0.1));
		nsearch.add_point_set(pts.front().data(), pts.size());
		std::vector<std::vector<unsigned int>> neighbors;
		bool ok = true;
		auto throws = [&](unsigned int set, unsigned int index)
		{
			try { nsearch.find_neighbors(set, index, neighbors); }
			catch (std::out_of_range const&) { return true; }
			return false;
		};
		ok &= expect(throws(1, 0), "invalid point set index throws std::out_of_range");
		ok &= expect(throws(0, 100), "invalid point index throws std::out_of_range");
		ok &= expect(!throws(0, 99), "last valid point index does not throw");
		return ok;
	}

	bool test_single_query_empty_point_set()
	{
		auto pts = random_box(3000, { 0, 0, 0 }, { 1, 1, 1 }, 44);
		std::vector<Real3> empty(1);  // valid pointer, zero points
		NeighborhoodSearch nsearch(radius_for(pts.size(), 1.0, 25.0));
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.add_point_set(empty.front().data(), 0);
		nsearch.find_neighbors();
		std::vector<std::vector<unsigned int>> neighbors;
		nsearch.find_neighbors(0, 0, neighbors);
		bool ok = expect(neighbors.size() == 2 && neighbors[1].empty(), "query into an empty point set returns an empty list");
		ok &= check_single(nsearch, { &pts, &empty }, "single query with an empty point set");
		return ok;
	}

	// ---------------------------------------------------------------------------------------------
	// Sparse grid: far away points and aliased cells
	// ---------------------------------------------------------------------------------------------

	bool test_far_away_points()
	{
		// With the former dense grid, a single point far away from the others made the grid (and
		// the GPU memory) grow with the volume of the bounding box, up to an overflow of the 32 bit
		// cell count and a crash. The sparse grid must handle such points with correct results.
		auto pts = random_box(8000, { 0, 0, 0 }, { 0.4, 0.4, 0.4 }, 50);
		const auto original = pts;
		const Real nan = std::numeric_limits<Real>::quiet_NaN();
		NeighborhoodSearch nsearch(static_cast<Real>(0.04));
		nsearch.add_point_set(pts.front().data(), pts.size());

		struct Case { const char* label; Real3 a; Real3 b; };
		const Case cases[] = {
			{ "outlier at 81.6 m (formerly 2^33 cells -> crash)", { { 81.6f, 81.6f, 81.6f } }, original[7998] },
			{ "outlier at 100 km", { { 1e5f, -1e5f, 1e5f } }, original[7998] },
			{ "two close outliers at 1 km", { { 1000.0f, 1000.0f, 1000.0f } }, { { 1000.01f, 1000.0f, 1000.0f } } },
			{ "outliers at +-1e30", { { 1e30f, 0, 0 } }, { { -1e30f, 1e30f, 0 } } },
			{ "NaN position", { { nan, 0, 0 } }, original[7998] },
		};

		bool ok = true;
		for (auto const& c : cases)
		{
			pts = original;
			pts[7999] = c.a;
			pts[7998] = c.b;
			nsearch.find_neighbors();
			ok &= check(nsearch, { &pts }, c.label);
		}
		ok &= check_single(nsearch, { &pts }, "single query with NaN position", true, 7);

		pts = original;
		nsearch.find_neighbors();
		ok &= check(nsearch, { &pts }, "after removing the outliers");
		return ok;
	}

	bool test_aliased_cells()
	{
		// Two clusters exactly 2^21 cells apart along x. Cell coordinates are taken modulo 2^21 for
		// the cell keys, so the cells of both clusters share their keys and the grid returns the
		// particles of both clusters as candidates. The distance test must reject the wrong ones.
		const Real radius = static_cast<Real>(0.04);
		const Real offset = static_cast<Real>(2097152.0 * 0.04);
		auto pts = random_box(5000, { 0, 0, 0 }, { 0.4, 0.4, 0.4 }, 51);
		auto far = random_box(5000, { offset, 0, 0 }, { static_cast<Real>(offset + 0.4), 0.4f, 0.4f }, 52);
		pts.insert(pts.end(), far.begin(), far.end());

		auto other = random_box(3000, { 0, 0, 0 }, { 0.4, 0.4, 0.4 }, 53);   // second set at the first cluster

		NeighborhoodSearch nsearch(radius);
		nsearch.add_point_set(pts.front().data(), pts.size());
		nsearch.add_point_set(other.front().data(), other.size());
		nsearch.find_neighbors();
		bool ok = check(nsearch, { &pts, &other }, "clusters 2^21 cells apart");
		ok &= check_single(nsearch, { &pts, &other }, "single query, clusters 2^21 cells apart", true, 5);
		return ok;
	}

	// ---------------------------------------------------------------------------------------------
	// CompactNSearch compatible host interface
	// ---------------------------------------------------------------------------------------------

	/** The calls of SPlisHSPlasH's NeighborhoodSearchWrapper (USE_CompactNSearch branch). Written as
	*   a template so that exactly the same code would compile with CompactNSearch. */
	template <typename NS>
	unsigned long long splishsplash_style_usage(NS& ns, std::vector<Real3>& fluid, std::vector<Real3>& boundary)
	{
		ns.set_radius(ns.radius());
		const unsigned int f = ns.add_point_set(&fluid[0][0], fluid.size(), true, true, true);
		const unsigned int b = ns.add_point_set(&boundary[0][0], boundary.size(), false, false, true);
		ns.set_active(true);
		ns.set_active(b, false, true);
		ns.set_active(f, f, true);
		ns.find_neighbors();
		ns.z_sort();
		ns.point_set(f).sort_field(&fluid[0]);
		ns.point_set(b).sort_field(&boundary[0]);
		ns.update_point_sets();
		ns.find_neighbors();

		unsigned long long sum = 0;
		for (unsigned int i = 0; i < static_cast<unsigned int>(ns.point_set(f).n_points()); i++)
		{
			for (unsigned int j = 0; j < ns.n_point_sets(); j++)
			{
				const unsigned int n = static_cast<unsigned int>(ns.point_set(f).n_neighbors(j, i));
				const unsigned int* list = ns.point_set(f).neighbor_list(j, i).data();
				for (unsigned int k = 0; k < n; k++)
					sum += (list[k] == ns.point_set(f).neighbor(j, i, k)) ? 1 : 1000000;
			}
		}
		ns.reset();
		ns.resize_point_set(f, &fluid[0][0], fluid.size());
		ns.find_neighbors();
		return sum;
	}

	bool test_compactnsearch_interface()
	{
		auto fluid = random_box(6000, { 0, 0, 0.1 }, { 1, 1, 0.6 }, 60);
		auto boundary = random_box(6000, { 0, 0, 0 }, { 1, 1, 0.12 }, 61);
		NeighborhoodSearch ns(radius_for(fluid.size(), 0.5, 30.0), false);   // CompactNSearch constructor
		const unsigned long long sum = splishsplash_style_usage(ns, fluid, boundary);
		bool ok = expect(sum > 0 && sum < 1000000, "neighbor(), neighbor_list().data() and n_neighbors() are consistent");

		// neighbor_list(): std::vector-like view and implicit pointer conversion (old cuNSearch interface)
		auto const& ps = ns.point_set(0);
		bool viewOk = true;
		for (unsigned int i = 0; i < ps.n_points(); i++)
		{
			NeighborList l = ps.neighbor_list(0, i);
			const unsigned int* p = ps.neighbor_list(0, i);
			unsigned int k = 0;
			for (unsigned int j : l) viewOk &= (j == ps.neighbor(0, i, k++));
			viewOk &= l.size() == ps.n_neighbors(0, i) && p == l.data() && (l.empty() == (l.size() == 0));
		}
		ok &= expect(viewOk, "NeighborList view (size, iterators, implicit pointer)");

		// Inactive pair (boundary does not search): n_neighbors() returns 0 as in CompactNSearch.
		bool zero = true;
		for (unsigned int i = 0; i < ns.point_set(1).n_points(); i++)
			zero &= ns.point_set(1).n_neighbors(0, i) == 0 && ns.point_set(1).n_neighbors(1, i) == 0;
		ok &= expect(zero, "inactive point set pairs have 0 neighbors");

		ok &= check(ns, { &fluid, &boundary }, "after SPlisHSPlasH-style usage");
		return ok;
	}

	bool test_z_sort_current_positions()
	{
		// CompactNSearch semantics: z_sort() uses the current positions, also if they changed after
		// the last find_neighbors().
		auto pts = random_box(20000, { 0, 0, 0 }, { 1, 1, 1 }, 62);
		NeighborhoodSearch ns(radius_for(pts.size(), 1.0, 30.0));
		ns.add_point_set(pts.front().data(), pts.size());
		ns.find_neighbors();
		std::shuffle(pts.begin(), pts.end(), std::mt19937(63));   // "moved" without a new search

		ns.z_sort();
		ns.point_set(0).sort_field(pts.data());
		ns.find_neighbors();
		const double d = average_index_distance(ns, 0);
		bool ok = expect(d < 2000.0, "z_sort() sorts the current positions (average index distance " + std::to_string(d) + ")");
		ok &= check(ns, { &pts }, "search after z_sort() of moved points");
		return ok;
	}

	// ---------------------------------------------------------------------------------------------
	// Device interface
	// ---------------------------------------------------------------------------------------------

	struct HostCSR
	{
		std::vector<unsigned int> counts, offsets, neighbors;
	};

	HostCSR download(DeviceNeighborList const& l)
	{
		HostCSR h;
		h.counts.resize(l.n_points);
		h.offsets.resize(l.n_points + 1);
		h.neighbors.resize(l.n_total);
		if (l.n_points > 0)
			cudaMemcpy(h.counts.data(), l.counts, sizeof(unsigned int) * l.n_points, cudaMemcpyDeviceToHost);
		if (l.offsets)
			cudaMemcpy(h.offsets.data(), l.offsets, sizeof(unsigned int) * (l.n_points + 1), cudaMemcpyDeviceToHost);
		if (l.n_total > 0)
			cudaMemcpy(h.neighbors.data(), l.neighbors, sizeof(unsigned int) * l.n_total, cudaMemcpyDeviceToHost);
		return h;
	}

	std::vector<Real3> download_points(PointSet const& ps)
	{
		std::vector<Real3> x(ps.n_points());
		if (!x.empty())
			cudaMemcpy(x.data(), ps.device_points(), sizeof(Real3) * x.size(), cudaMemcpyDeviceToHost);
		return x;
	}

	double average_index_distance_device(NeighborhoodSearch const& ns)
	{
		const HostCSR h = download(ns.point_set(0).device_neighbor_list(0));
		double sum = 0;
		for (unsigned int i = 0; i < h.counts.size(); i++)
			for (unsigned int k = 0; k < h.counts[i]; k++)
				sum += std::abs(double(i) - double(h.neighbors[h.offsets[i] + k]));
		return h.neighbors.empty() ? 0.0 : sum / h.neighbors.size();
	}

	/** Compares the device lists of all point set pairs with a brute-force search on `positions`. */
	bool check_device(NeighborhoodSearch const& ns, std::vector<std::vector<Real3>> const& positions, std::string const& label)
	{
		bool ok = true;
		for (unsigned int i = 0; i < ns.n_point_sets(); i++)
		{
			for (unsigned int j = 0; j < ns.n_point_sets(); j++)
			{
				const DeviceNeighborList l = ns.point_set(i).device_neighbor_list(j);
				const HostCSR h = download(l);
				bool csrOk = l.n_points == ns.point_set(i).n_points() && h.offsets[0] == 0 && h.offsets[l.n_points] == l.n_total;
				for (unsigned int k = 0; k < l.n_points && csrOk; k++)
					csrOk = h.offsets[k + 1] - h.offsets[k] == h.counts[k];
				if (!csrOk)
				{
					std::cout << "[FAIL] " << label << " (" << i << " -> " << j << "): inconsistent CSR lists" << std::endl;
					ok = false;
					continue;
				}
				if (!ns.is_active(i, j))
				{
					ok &= expect(l.n_total == 0, label + " (" + std::to_string(i) + " -> " + std::to_string(j) + "): inactive pair is empty");
					continue;
				}
				auto r = BruteForce::compare_lists(positions[i].data(), positions[i].size(), positions[j].data(), positions[j].size(), ns.radius(),
					[&](std::size_t q, std::vector<unsigned int>& list)
					{
						list.assign(h.neighbors.begin() + h.offsets[q], h.neighbors.begin() + h.offsets[q] + h.counts[q]);
					},
					BruteForce::NoTruncation,
					[](std::size_t, std::vector<unsigned int>&) { return false; });
				r.print(std::cout, label + " (" + std::to_string(i) + " -> " + std::to_string(j) + ")");
				ok &= r.ok();
			}
		}
		return ok;
	}

	bool test_device_lists_match_host()
	{
		auto a = random_box(8000, { 0, 0, 0 }, { 1, 1, 1 }, 64);
		auto b = random_box(5000, { 0.5, 0, 0 }, { 1.5, 1, 1 }, 65);
		NeighborhoodSearch ns(radius_for(a.size(), 1.0, 30.0));
		ns.add_point_set(a.front().data(), a.size());
		ns.add_point_set(b.front().data(), b.size(), true, false, true);   // b searches nobody
		ns.find_neighbors();

		bool same = true;
		for (unsigned int i = 0; i < 2; i++)
			for (unsigned int j = 0; j < 2; j++)
			{
				const HostCSR h = download(ns.point_set(i).device_neighbor_list(j));
				auto const& ps = ns.point_set(i);
				for (unsigned int k = 0; k < ps.n_points(); k++)
				{
					same &= h.counts[k] == ps.n_neighbors(j, k);
					for (unsigned int m = 0; m < h.counts[k]; m++)
						same &= h.neighbors[h.offsets[k] + m] == ps.neighbor(j, k, m);
				}
			}
		bool ok = expect(same, "device lists are identical to the host lists");
		ok &= check_device(ns, { a, b }, "device lists");
		return ok;
	}

	// Example of a solver kernel: SPH density with the cubic spline kernel, using the device neighbor
	// lists of the fluid in the fluid and in the boundary. Template for a CUDA DFSPH implementation.
	__device__ __host__ inline Real cubic_kernel(Real r, Real h)
	{
		const Real pi = static_cast<Real>(3.14159265358979323846);
		const Real k = static_cast<Real>(8.0) / (pi * h * h * h);
		const Real q = r / h;
		if (q > static_cast<Real>(1.0)) return 0;
		if (q <= static_cast<Real>(0.5)) return k * (static_cast<Real>(6.0) * q * q * q - static_cast<Real>(6.0) * q * q + 1);
		const Real f = 1 - q;
		return k * static_cast<Real>(2.0) * f * f * f;
	}

	__global__ void kDensity(
		DeviceNeighborList fluidNeighbors, DeviceNeighborList boundaryNeighbors,
		const Real* xFluid, const Real* xBoundary, Real h, Real mass, Real* density)
	{
		const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= fluidNeighbors.n_points) return;
		const Real xi = xFluid[3 * i], yi = xFluid[3 * i + 1], zi = xFluid[3 * i + 2];
		Real rho = mass * cubic_kernel(0, h);
		for (unsigned int k = 0; k < fluidNeighbors.n_neighbors(i); k++)
		{
			const unsigned int j = fluidNeighbors.neighbor(i, k);
			const Real dx = xi - xFluid[3 * j], dy = yi - xFluid[3 * j + 1], dz = zi - xFluid[3 * j + 2];
			rho += mass * cubic_kernel(sqrt(dx * dx + dy * dy + dz * dz), h);
		}
		const unsigned int* bl = boundaryNeighbors.neighbor_list(i);
		for (unsigned int k = 0; k < boundaryNeighbors.n_neighbors(i); k++)
		{
			const unsigned int j = bl[k];
			const Real dx = xi - xBoundary[3 * j], dy = yi - xBoundary[3 * j + 1], dz = zi - xBoundary[3 * j + 2];
			rho += mass * cubic_kernel(sqrt(dx * dx + dy * dy + dz * dz), h);
		}
		density[i] = rho;
	}

	bool test_device_density_kernel()
	{
		auto fluid = random_box(20000, { 0, 0, 0.1 }, { 1, 1, 0.6 }, 66);
		auto boundary = random_box(10000, { 0, 0, 0 }, { 1, 1, 0.12 }, 67);
		const Real h = radius_for(fluid.size(), 0.5, 30.0);
		NeighborhoodSearch ns(h);
		ns.add_point_set(fluid.front().data(), fluid.size(), true, true, true);
		ns.add_point_set(boundary.front().data(), boundary.size(), false, false, true);
		ns.find_neighbors();

		const unsigned int n = static_cast<unsigned int>(fluid.size());
		Real* d_density = nullptr;
		cudaMalloc(&d_density, sizeof(Real) * n);
		kDensity << <(n + 127) / 128, 128 >> > (
			ns.point_set(0).device_neighbor_list(0), ns.point_set(0).device_neighbor_list(1),
			ns.point_set(0).device_points(), ns.point_set(1).device_points(), h, static_cast<Real>(1.0), d_density);
		std::vector<Real> density(n);
		cudaMemcpy(density.data(), d_density, sizeof(Real) * n, cudaMemcpyDeviceToHost);
		cudaFree(d_density);
		bool ok = expect(cudaGetLastError() == cudaSuccess, "density kernel ran");

		// CPU reference with the host lists
		double maxRelErr = 0;
		auto const& ps = ns.point_set(0);
		for (unsigned int i = 0; i < n; i++)
		{
			double rho = cubic_kernel(0, h);
			for (unsigned int s = 0; s < 2; s++)
			{
				auto const& xs = s == 0 ? fluid : boundary;
				for (unsigned int k = 0; k < ps.n_neighbors(s, i); k++)
				{
					const unsigned int j = ps.neighbor(s, i, k);
					const double r = std::sqrt(BruteForce::squared_distance(fluid[i], xs[j]));
					rho += cubic_kernel(static_cast<Real>(r), h);
				}
			}
			maxRelErr = std::max(maxRelErr, std::abs(rho - density[i]) / rho);
		}
		ok &= expect(maxRelErr < (sizeof(Real) == 8 ? 1e-10 : 1e-4), "GPU density matches CPU density (max rel. error " + std::to_string(maxRelErr) + ")");
		return ok;
	}

	// Moves the points on the GPU (like the position update of a CUDA solver).
	__global__ void kMovePoints(Real* x, unsigned int n, Real amplitude, Real phase)
	{
		const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= n) return;
		const Real px = x[3 * i], py = x[3 * i + 1], pz = x[3 * i + 2];
		x[3 * i] = px + amplitude * sin(13 * py + phase);
		x[3 * i + 1] = py + amplitude * sin(17 * pz + phase);
		x[3 * i + 2] = pz + amplitude * sin(11 * px + phase);
	}

	bool test_find_neighbors_device()
	{
		// GPU-only workflow: positions are updated on the GPU, no neighbor lists on the host.
		auto fluid = random_box(15000, { 0, 0, 0.1 }, { 1, 1, 0.6 }, 68);
		auto boundary = random_box(8000, { 0, 0, 0 }, { 1, 1, 0.12 }, 69);
		const auto hostFluid = fluid;
		NeighborhoodSearch ns(radius_for(fluid.size(), 0.5, 30.0));
		ns.set_host_neighbor_lists(false);
		ns.add_point_set(fluid.front().data(), fluid.size(), true, true, true);
		ns.add_point_set(boundary.front().data(), boundary.size(), false, false, true);

		bool ok = true;
		const unsigned int n = static_cast<unsigned int>(fluid.size());
		for (int step = 0; step < 5; step++)
		{
			kMovePoints << <(n + 127) / 128, 128 >> > (ns.point_set(0).device_points(), n, static_cast<Real>(0.01), static_cast<Real>(step));
			ns.find_neighbors_device();
			ok &= check_device(ns, { download_points(ns.point_set(0)), boundary }, "find_neighbors_device(), step " + std::to_string(step));
		}
		ok &= expect(fluid == hostFluid, "host positions were not touched");

		// Single point query uses the GPU position after find_neighbors_device().
		std::vector<std::vector<unsigned int>> neighbors;
		ns.find_neighbors(0, 5, neighbors);
		const HostCSR h = download(ns.point_set(0).device_neighbor_list(0));
		std::vector<unsigned int> batch(h.neighbors.begin() + h.offsets[5], h.neighbors.begin() + h.offsets[6]);
		std::sort(batch.begin(), batch.end());
		ok &= expect(neighbors[0] == batch, "single point query uses the GPU positions");

		// copy_points_to_host() writes the GPU positions to the host array.
		const auto gpu = download_points(ns.point_set(0));
		ns.point_set(0).copy_points_to_host();
		ok &= expect(fluid == gpu, "copy_points_to_host()");
		return ok;
	}

	bool test_z_sort_device()
	{
		auto pts = random_box(20000, { 0, 0, 0 }, { 1, 1, 1 }, 70);
		NeighborhoodSearch ns(radius_for(pts.size(), 1.0, 30.0));
		ns.set_host_neighbor_lists(false);
		ns.add_point_set(pts.front().data(), pts.size());
		const unsigned int n = static_cast<unsigned int>(pts.size());
		kMovePoints << <(n + 127) / 128, 128 >> > (ns.point_set(0).device_points(), n, static_cast<Real>(0.02), static_cast<Real>(1));
		ns.find_neighbors_device();

		// Per-particle data on the GPU: an id per particle.
		std::vector<unsigned int> ids(n);
		std::iota(ids.begin(), ids.end(), 0u);
		unsigned int* d_ids = nullptr;
		cudaMalloc(&d_ids, sizeof(unsigned int) * n);
		cudaMemcpy(d_ids, ids.data(), sizeof(unsigned int) * n, cudaMemcpyHostToDevice);
		const auto before = download_points(ns.point_set(0));

		ns.z_sort_device();
		ns.point_set(0).sort_field_device(reinterpret_cast<Real3*>(ns.point_set(0).device_points()));
		ns.point_set(0).sort_field_device(d_ids);
		ns.point_set(0).sort_field(ids.data());   // host arrays can be sorted with the same table

		std::vector<unsigned int> gpuIds(n);
		cudaMemcpy(gpuIds.data(), d_ids, sizeof(unsigned int) * n, cudaMemcpyDeviceToHost);
		cudaFree(d_ids);
		const auto after = download_points(ns.point_set(0));

		bool consistent = gpuIds == ids;
		std::vector<char> seen(n, 0);
		for (unsigned int k = 0; k < n && consistent; k++)
		{
			consistent = gpuIds[k] < n && !seen[gpuIds[k]] && after[k] == before[gpuIds[k]];
			if (consistent) seen[gpuIds[k]] = 1;
		}
		bool ok = expect(consistent, "sort_field_device reorders GPU arrays consistently (and like sort_field)");

		ns.find_neighbors_device();
		const double d = average_index_distance_device(ns);
		ok &= expect(d < 2000.0, "z_sort_device() sorts by the GPU positions (average index distance " + std::to_string(d) + ")");
		ok &= check_device(ns, { after }, "after z_sort_device()");
		return ok;
	}

	struct Test
	{
		const char* name;
		std::function<bool()> run;
	};
}

int main(int argc, char* argv[])
{
	std::cout << "cuNSearch tests (Real = " << (sizeof(Real) == 8 ? "double" : "float") << ")" << std::endl;

	const std::vector<Test> tests = {
		{ "single_set_random", test_single_set_random },
		{ "single_set_lattice_sphere", test_single_set_lattice_sphere },
		{ "negative_and_offset_coordinates", test_negative_and_offset_coordinates },
		{ "planar_points", test_planar_points },
		{ "two_identical_sets", test_two_identical_sets },
		{ "two_different_sets", test_two_different_sets },
		{ "activation_table", test_activation_table },
		{ "z_sort", test_z_sort },
		{ "moving_points", test_moving_points },
		{ "static_point_set", test_static_point_set },
		{ "set_radius", test_set_radius },
		{ "resize_point_set", test_resize_point_set },
		{ "resize_static_point_set", test_resize_static_point_set },
		{ "coincident_points", test_coincident_points },
		{ "find_neighbors_points_unchanged", test_find_neighbors_points_unchanged },
		{ "single_query", test_single_query },
		{ "single_query_lattice", test_single_query_lattice },
		{ "single_query_activation_table", test_single_query_activation_table },
		{ "single_query_before_find_neighbors", test_single_query_before_find_neighbors },
		{ "single_query_moving_points", test_single_query_moving_points },
		{ "single_query_many_neighbors", test_single_query_many_neighbors },
		{ "single_query_position", test_single_query_position },
		{ "single_query_invalid_arguments", test_single_query_invalid_arguments },
		{ "single_query_empty_point_set", test_single_query_empty_point_set },
		{ "far_away_points", test_far_away_points },
		{ "aliased_cells", test_aliased_cells },
		{ "compactnsearch_interface", test_compactnsearch_interface },
		{ "z_sort_current_positions", test_z_sort_current_positions },
		{ "device_lists_match_host", test_device_lists_match_host },
		{ "device_density_kernel", test_device_density_kernel },
		{ "find_neighbors_device", test_find_neighbors_device },
		{ "z_sort_device", test_z_sort_device },
	};

	int failed = 0, run = 0;
	for (auto const& t : tests)
	{
		if (argc > 1)
		{
			bool selected = false;
			for (int i = 1; i < argc; i++)
				selected |= std::string(t.name).find(argv[i]) != std::string::npos;
			if (!selected) continue;
		}
		run++;
		std::cout << "=== " << t.name << " ===" << std::endl;
		bool ok = false;
		try
		{
			ok = t.run();
		}
		catch (std::exception const& e)
		{
			std::cout << "[FAIL] exception: " << e.what() << std::endl;
		}
		catch (...)
		{
			std::cout << "[FAIL] unknown exception" << std::endl;
		}
		if (!ok) failed++;
		std::cout << "=== " << t.name << (ok ? ": PASSED" : ": FAILED") << " ===" << std::endl << std::endl;
	}

	std::cout << (run - failed) << " of " << run << " tests passed." << std::endl;
	return failed;
}
