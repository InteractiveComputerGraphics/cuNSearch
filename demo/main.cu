// cuNSearch port of the CompactNSearch demo.
//
// Usage: Demo [--no-validate]
//   By default the initial search, the search after the z-sort and every 10th Enright step
//   are compared with a brute-force search.
//   The program returns a non-zero exit code if any comparison fails.
//
// Differences to the CompactNSearch demo:
// - compare_single_query_with_bruteforce_search() additionally checks that the single point
//   query returns exactly the lists of find_neighbors().
// - z_sort() is a no-op in cuNSearch; the sort table is created by find_neighbors(). Therefore
//   z_sort() + sort_field() must be called after a search on the current positions.
// - Each point set gets its own copy of the positions, so that each can be reordered by its own
//   sort table.
// - The z component of the Enright advection uses v[2] (the CompactNSearch demo uses v[1]).

#include "cuNSearch.h"
#include "BruteForceCheck.h"

#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <chrono>
#include <random>
#include <algorithm>

using namespace cuNSearch;
using Real3 = std::array<Real, 3>;

// One position array per point set (both contain the same points).
std::vector<Real3> positions[2];

std::size_t const N = 30;
Real const r_omega = static_cast<Real>(0.15);
Real const r_omega2 = r_omega * r_omega;
Real const radius = static_cast<Real>(2.0) * (static_cast<Real>(2.0) * r_omega / static_cast<Real>(N - 1));

std::size_t const N_enright_steps = 50;
std::size_t const N_validation_interval = 10;  // brute force check in every 10th Enright step
constexpr double PI = 3.14159265358979323846;

Real
compute_average_number_of_neighbors(NeighborhoodSearch const& nsearch)
{
	unsigned long long res = 0;
	auto const& d = nsearch.point_set(0);
	for (unsigned int i = 0; i < d.n_points(); ++i)
	{
		res += static_cast<unsigned long long>(d.n_neighbors(0, i));
	}
	return static_cast<Real>(res) / static_cast<Real>(d.n_points());
}

Real
compute_average_distance(NeighborhoodSearch const& nsearch)
{
	unsigned long long res = 0;
	auto const& d = nsearch.point_set(0);
	unsigned long long count = 0;
	for (unsigned int i = 0; i < d.n_points(); ++i)
	{
		std::size_t nn = d.n_neighbors(0, i);
		for (unsigned int j = 0; j < nn; ++j)
		{
			unsigned int k = d.neighbor(0, i, j);
			res += static_cast<unsigned long long>(std::abs(static_cast<long long>(i) - static_cast<long long>(k)));
			count++;
		}
	}
	return static_cast<Real>(res) / static_cast<Real>(count);
}

bool
compare_with_bruteforce_search(NeighborhoodSearch const& nsearch, std::string const& label, bool verbose)
{
	return BruteForce::compare_all_with_bruteforce_search(nsearch,
		{ positions[0].data(), positions[1].data() }, label, std::cout, verbose);
}

bool
compare_single_query_with_bruteforce_search(NeighborhoodSearch& nsearch, std::string const& label, bool verbose)
{
	return BruteForce::compare_single_query_with_bruteforce_search(nsearch,
		{ positions[0].data(), positions[1].data() }, label, std::cout, verbose);
}

Real3
enright_velocity_field(Real3 const& x)
{
	Real sin_pi_x_2 = std::sin(static_cast<Real>(PI) * x[0]);
	Real sin_pi_y_2 = std::sin(static_cast<Real>(PI) * x[1]);
	Real sin_pi_z_2 = std::sin(static_cast<Real>(PI) * x[2]);
	sin_pi_x_2 *= sin_pi_x_2;
	sin_pi_y_2 *= sin_pi_y_2;
	sin_pi_z_2 *= sin_pi_z_2;

	Real sin_2_pi_x = std::sin(static_cast<Real>(2.0 * PI) * x[0]);
	Real sin_2_pi_y = std::sin(static_cast<Real>(2.0 * PI) * x[1]);
	Real sin_2_pi_z = std::sin(static_cast<Real>(2.0 * PI) * x[2]);
	return { {
			static_cast<Real>(2.0) * sin_pi_x_2 * sin_2_pi_y * sin_2_pi_z,
			-sin_2_pi_x * sin_pi_y_2 * sin_2_pi_z,
			-sin_2_pi_x * sin_2_pi_y * sin_pi_z_2 } };
}

void
advect(std::vector<Real3>& pos)
{
	BruteForce::parallel_for(pos.size(), [&](std::size_t i)
	{
		Real3& x = pos[i];
		Real3 v = enright_velocity_field(x);
		x[0] += static_cast<Real>(0.005) * v[0];
		x[1] += static_cast<Real>(0.005) * v[1];
		x[2] += static_cast<Real>(0.005) * v[2];
	});
}

int main(int argc, char* argv[])
{
	bool validate = true;
	for (int i = 1; i < argc; i++)
	{
		if (std::strcmp(argv[i], "--no-validate") == 0)
			validate = false;
	}

	Real min_x = std::numeric_limits<Real>::max();
	Real max_x = std::numeric_limits<Real>::lowest();
	positions[0].reserve(N * N * N);
	for (unsigned int i = 0; i < N; ++i)
	{
		for (unsigned int j = 0; j < N; ++j)
		{
			for (unsigned int k = 0; k < N; ++k)
			{
				Real3 x = { {
						r_omega * (static_cast<Real>(2.0) * static_cast<Real>(i) / static_cast<Real>(N - 1) - static_cast<Real>(1.0)),
						r_omega * (static_cast<Real>(2.0) * static_cast<Real>(j) / static_cast<Real>(N - 1) - static_cast<Real>(1.0)),
						r_omega * (static_cast<Real>(2.0) * static_cast<Real>(k) / static_cast<Real>(N - 1) - static_cast<Real>(1.0)) } };

				Real l2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
				if (l2 < r_omega2)
				{
					x[0] += static_cast<Real>(0.35);
					x[1] += static_cast<Real>(0.35);
					x[2] += static_cast<Real>(0.35);
					positions[0].push_back(x);
					min_x = std::min(min_x, x[0]);
					max_x = std::max(max_x, x[0]);
				}
			}
		}
	}
	std::shuffle(positions[0].begin(), positions[0].end(), std::mt19937{ 42 });
	positions[1] = positions[0];

	bool ok = true;

	NeighborhoodSearch nsearch(radius);
	nsearch.add_point_set(positions[0].front().data(), positions[0].size(), true, true);
	nsearch.add_point_set(positions[1].front().data(), positions[1].size(), true, true);
	nsearch.find_neighbors();

	// Single point queries (neighbors of point 1 of set 0 and of point 2 of set 1).
	nsearch.update_point_sets();
	std::vector<std::vector<unsigned int>> neighbors2;
	nsearch.find_neighbors(0, 1, neighbors2);
	std::vector<std::vector<unsigned int>> neighbors3;
	nsearch.find_neighbors(1, 2, neighbors3);

	std::cout << "#Points                               = " << positions[0].size() << std::endl;
	std::cout << "Search radius                          = " << radius << std::endl;
	std::cout << "Min x                                  = " << min_x << std::endl;
	std::cout << "Max x                                  = " << max_x << std::endl;
	std::cout << "Average number of neighbors            = " << compute_average_number_of_neighbors(nsearch) << std::endl;
	std::cout << "Average index distance prior to z-sort = " << compute_average_distance(nsearch) << std::endl;

	std::cout << "Single query: point 1 of set 0 has   " << neighbors2[0].size() << " / " << neighbors2[1].size()
		<< " neighbors in set 0 / 1" << std::endl;
	std::cout << "Single query: point 2 of set 1 has   " << neighbors3[0].size() << " / " << neighbors3[1].size()
		<< " neighbors in set 0 / 1" << std::endl;

	if (validate)
	{
		ok &= compare_with_bruteforce_search(nsearch, "Initial search", true);
		ok &= compare_single_query_with_bruteforce_search(nsearch, "Initial search, single queries", true);
	}

	// The sort table is generated by the last find_neighbors() call.
	nsearch.z_sort();
	for (auto i = 0u; i < nsearch.n_point_sets(); ++i)
	{
		auto const& d = nsearch.point_set(i);
		d.sort_field(positions[i].data());
	}
	nsearch.find_neighbors();

	std::cout << "Average index distance after z-sort    = " << compute_average_distance(nsearch) << std::endl;
	if (validate)
	{
		ok &= compare_with_bruteforce_search(nsearch, "After z-sort", true);
		ok &= compare_single_query_with_bruteforce_search(nsearch, "After z-sort, single queries", true);
	}

	std::cout << "Moving points:" << std::endl;
	for (std::size_t i = 0; i < N_enright_steps; ++i)
	{
		std::cout << "Enright step " << i << ". ";
		advect(positions[0]);
		advect(positions[1]);
		auto t0 = std::chrono::high_resolution_clock::now();
		nsearch.find_neighbors();
		auto t1 = std::chrono::high_resolution_clock::now();
		std::cout << "Neighborhood search took "
			<< std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0 << "ms";
		if (validate && (i + 1) % N_validation_interval == 0)
		{
			bool stepOk = compare_with_bruteforce_search(nsearch, "Enright step " + std::to_string(i), false);
			std::cout << (stepOk ? " - brute force check passed" : "") << std::endl;
			ok &= stepOk;
		}
		else
		{
			std::cout << std::endl;
		}
	}

	if (validate)
		std::cout << (ok ? "All brute force comparisons passed." : "ERROR: brute force comparison failed.") << std::endl;
	return ok ? 0 : 1;
}
