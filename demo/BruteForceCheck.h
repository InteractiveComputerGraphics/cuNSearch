#pragma once
// Brute-force reference neighborhood search and comparison helpers for cuNSearch.
// Shared by the demo and the test suite.
//
// Neighbor criterion used by cuNSearch (see src/cuNSearchKernels.cu):
//     0 < |x_i - x_j|^2 < r^2
// i.e. the query point itself and exactly coincident points are NOT neighbors (also across
// different point sets). The squared distance is evaluated in single precision on the GPU,
// even if Real = double. Pairs whose squared distance lies within a small relative band around
// r^2 are therefore treated as "ambiguous" and accepted either way.

#include "cuNSearch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace BruteForce
{
	using cuNSearch::Real;
	using Real3 = std::array<Real, 3>;

	// Former limit of the neighbor list length in cuNSearch (CUDA_MAX_NEIGHBORS). The lists are not
	// truncated anymore; the tests use it to check that longer lists are complete.
	constexpr std::size_t FormerMaxNeighbors = 70;

	constexpr std::size_t NoTruncation = static_cast<std::size_t>(-1);

	// Relative tolerance on r^2 for boundary pairs (float evaluation on the GPU).
	constexpr double RelativeTolerance = 1e-5;

	template <typename F>
	void parallel_for(std::size_t n, F f)
	{
		unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
		std::atomic<std::size_t> next{ 0 };
		const std::size_t chunk = 64;
		std::vector<std::thread> threads;
		for (unsigned int t = 0; t < nThreads; t++)
		{
			threads.emplace_back([&]()
			{
				for (;;)
				{
					std::size_t begin = next.fetch_add(chunk);
					if (begin >= n) break;
					std::size_t end = std::min(n, begin + chunk);
					for (std::size_t i = begin; i < end; i++) f(i);
				}
			});
		}
		for (auto& t : threads) t.join();
	}

	inline double squared_distance(Real3 const& a, Real3 const& b)
	{
		double dx = static_cast<double>(a[0]) - static_cast<double>(b[0]);
		double dy = static_cast<double>(a[1]) - static_cast<double>(b[1]);
		double dz = static_cast<double>(a[2]) - static_cast<double>(b[2]);
		return dx * dx + dy * dy + dz * dz;
	}

	/** Brute-force neighbor lists of all points of `query` in `points` (definite neighbors only,
	*   pairs in the ambiguous boundary band are excluded). */
	inline std::vector<std::vector<unsigned int>>
	brute_force_search(Real3 const* query, std::size_t nQuery, Real3 const* points, std::size_t nPoints, Real radius)
	{
		const double r2 = static_cast<double>(radius) * static_cast<double>(radius);
		const double inner = r2 * (1.0 - RelativeTolerance);
		std::vector<std::vector<unsigned int>> result(nQuery);
		parallel_for(nQuery, [&](std::size_t i)
		{
			for (std::size_t j = 0; j < nPoints; j++)
			{
				double d2 = squared_distance(query[i], points[j]);
				if (d2 > 0.0 && d2 < inner)
					result[i].push_back(static_cast<unsigned int>(j));
			}
		});
		return result;
	}

	struct CheckResult
	{
		std::size_t queries = 0;           // number of query points checked
		std::size_t neighbors = 0;         // total neighbors reported by cuNSearch
		std::size_t missing = 0;           // definite neighbors not reported by cuNSearch
		std::size_t wrong = 0;             // reported neighbors that are definitely no neighbors
		std::size_t duplicates = 0;        // neighbors reported more than once
		std::size_t outOfRange = 0;        // neighbor index >= number of points
		std::size_t ambiguous = 0;         // boundary pairs (accepted either way)
		std::size_t truncated = 0;         // query points whose list hit the truncation limit
		std::size_t referenceMismatch = 0; // single query: list differs from the find_neighbors() list
		std::vector<std::string> messages;

		bool ok() const
		{
			return missing == 0 && wrong == 0 && duplicates == 0 && outOfRange == 0 && truncated == 0 && referenceMismatch == 0;
		}

		void print(std::ostream& os, std::string const& label) const
		{
			os << (ok() ? "[ OK ] " : "[FAIL] ") << label
				<< ": queries=" << queries << " neighbors=" << neighbors
				<< " missing=" << missing << " wrong=" << wrong
				<< " duplicates=" << duplicates << " outOfRange=" << outOfRange
				<< " truncated=" << truncated << " ambiguous=" << ambiguous;
			if (referenceMismatch > 0)
				os << " batchMismatch=" << referenceMismatch;
			os << std::endl;
			for (auto const& m : messages)
				os << "       " << m << std::endl;
		}
	};

	/** Core comparison. For each query point i, getList(i, list) must fill the neighbor list to
	*   be checked. Lists with length >= truncationLimit are considered truncated (they are only
	*   checked for wrong entries). If getReference(i, ref) returns true, the list must contain
	*   exactly the indices of ref. */
	template <typename GetList, typename GetReference>
	CheckResult
	compare_lists(Real3 const* query, std::size_t nQuery, Real3 const* points, std::size_t nPoints, Real radius,
		GetList getList, std::size_t truncationLimit, GetReference getReference)
	{
		const double r2 = static_cast<double>(radius) * static_cast<double>(radius);
		const double inner = r2 * (1.0 - RelativeTolerance);
		const double outer = r2 * (1.0 + RelativeTolerance);
		const std::size_t maxMessages = 10;

		CheckResult res;
		res.queries = nQuery;
		std::mutex mutex;

		parallel_for(nQuery, [&](std::size_t i)
		{
			CheckResult local;
			std::vector<std::string> msgs;
			auto report = [&](std::string const& s) { if (msgs.size() < maxMessages) msgs.push_back(s); };

			std::vector<unsigned int> found;
			getList(i, found);
			const std::size_t count = found.size();
			local.neighbors += count;
			std::sort(found.begin(), found.end());

			std::vector<unsigned int> reference;
			if (getReference(i, reference))
			{
				std::sort(reference.begin(), reference.end());
				if (reference != found)
				{
					local.referenceMismatch++;
					report("point " + std::to_string(i) + ": single query returned " + std::to_string(count) +
						" neighbors, find_neighbors() returned " + std::to_string(reference.size()));
				}
			}

			for (std::size_t k = 0; k < count; k++)
			{
				unsigned int j = found[k];
				if (k > 0 && found[k - 1] == j)
				{
					local.duplicates++;
					report("point " + std::to_string(i) + ": neighbor " + std::to_string(j) + " reported twice");
					continue;
				}
				if (j >= nPoints)
				{
					local.outOfRange++;
					report("point " + std::to_string(i) + ": neighbor index " + std::to_string(j) + " out of range");
					continue;
				}
				double d2 = squared_distance(query[i], points[j]);
				if (!(d2 > 0.0 && d2 < outer))   // also NaN
				{
					local.wrong++;
					std::ostringstream os;
					os << "point " << i << ": " << j << " reported as neighbor, but distance^2 = " << d2 << ", r^2 = " << r2;
					report(os.str());
				}
			}

			bool isTruncated = count >= truncationLimit;
			std::size_t definite = 0;
			for (std::size_t j = 0; j < nPoints; j++)
			{
				double d2 = squared_distance(query[i], points[j]);
				if (!(d2 > 0.0 && d2 < outer))   // also NaN
					continue;
				if (d2 >= inner)
				{
					local.ambiguous++;
					continue;
				}
				definite++;
				if (!isTruncated && !std::binary_search(found.begin(), found.end(), static_cast<unsigned int>(j)))
				{
					local.missing++;
					std::ostringstream os;
					os << "point " << i << ": neighbor " << j << " (distance^2 = " << d2 << ") not found by cuNSearch";
					report(os.str());
				}
			}
			if (isTruncated && definite > count)
			{
				local.truncated++;
				report("point " + std::to_string(i) + ": " + std::to_string(definite) +
					" neighbors, but cuNSearch list is truncated at " + std::to_string(truncationLimit));
			}

			std::lock_guard<std::mutex> lock(mutex);
			res.neighbors += local.neighbors;
			res.missing += local.missing;
			res.wrong += local.wrong;
			res.duplicates += local.duplicates;
			res.outOfRange += local.outOfRange;
			res.ambiguous += local.ambiguous;
			res.truncated += local.truncated;
			res.referenceMismatch += local.referenceMismatch;
			for (auto& m : msgs)
				if (res.messages.size() < maxMessages) res.messages.push_back(std::move(m));
		});
		return res;
	}

	/** Neighbor list of point i of point set queryId in point set pointsId as computed by the
	*   last NeighborhoodSearch::find_neighbors() call. */
	inline void
	batch_list(cuNSearch::NeighborhoodSearch const& nsearch, unsigned int queryId, unsigned int pointsId,
		std::size_t i, std::vector<unsigned int>& list)
	{
		auto const& qs = nsearch.point_set(queryId);
		const unsigned int ii = static_cast<unsigned int>(i);
		const std::size_t count = qs.n_neighbors(pointsId, ii);
		list.resize(count);
		for (std::size_t k = 0; k < count; k++)
			list[k] = qs.neighbor(pointsId, ii, static_cast<unsigned int>(k));
	}

	/** Compares the neighbors of point set `queryId` found in point set `pointsId` by
	*   find_neighbors() with a brute-force search. `query`/`points` must be the position arrays
	*   registered for the two point sets. */
	inline CheckResult
	compare_with_bruteforce_search(cuNSearch::NeighborhoodSearch const& nsearch,
		unsigned int queryId, Real3 const* query,
		unsigned int pointsId, Real3 const* points)
	{
		return compare_lists(query, nsearch.point_set(queryId).n_points(),
			points, nsearch.point_set(pointsId).n_points(), nsearch.radius(),
			[&](std::size_t i, std::vector<unsigned int>& list) { batch_list(nsearch, queryId, pointsId, i, list); },
			NoTruncation,
			[](std::size_t, std::vector<unsigned int>&) { return false; });
	}

	/** Compares all active point set pairs. `positions[i]` is the position array of point set i. */
	inline bool
	compare_all_with_bruteforce_search(cuNSearch::NeighborhoodSearch const& nsearch,
		std::vector<Real3 const*> const& positions, std::string const& label, std::ostream& os = std::cout,
		bool verbose = true)
	{
		bool ok = true;
		for (unsigned int i = 0; i < nsearch.n_point_sets(); i++)
		{
			for (unsigned int j = 0; j < nsearch.n_point_sets(); j++)
			{
				if (!nsearch.is_active(i, j))
					continue;
				CheckResult r = compare_with_bruteforce_search(nsearch, i, positions[i], j, positions[j]);
				if (verbose || !r.ok())
					r.print(os, label + " (" + std::to_string(i) + " -> " + std::to_string(j) + ")");
				ok = ok && r.ok();
			}
		}
		return ok;
	}

	/** Checks the single point query find_neighbors(i, k, neighbors) for every point k (or every
	*   `stride`-th point) of every point set i:
	*   - one list per point set, empty lists for inactive point set pairs,
	*   - comparison with a brute-force search (single query lists are never truncated),
	*   - if `compareWithBatch`: equality with the lists of the last find_neighbors() call
	*     (requires that the positions did not change since then). */
	inline bool
	compare_single_query_with_bruteforce_search(cuNSearch::NeighborhoodSearch& nsearch,
		std::vector<Real3 const*> const& positions, std::string const& label, std::ostream& os = std::cout,
		bool verbose = true, bool compareWithBatch = true, std::size_t stride = 1)
	{
		const unsigned int nSets = static_cast<unsigned int>(nsearch.n_point_sets());
		bool ok = true;
		for (unsigned int q = 0; q < nSets; q++)
		{
			const std::size_t nQuery = nsearch.point_set(q).n_points();
			const std::size_t nSampled = (nQuery + stride - 1) / stride;

			// The GPU queries are issued sequentially; the checks run in parallel afterwards.
			// lists[j][s] = neighbors in point set j of query point s * stride.
			std::vector<std::vector<std::vector<unsigned int>>> lists(nSets, std::vector<std::vector<unsigned int>>(nSampled));
			std::size_t badStructure = 0;
			std::vector<std::vector<unsigned int>> neighbors;
			for (std::size_t s = 0; s < nSampled; s++)
			{
				nsearch.find_neighbors(q, static_cast<unsigned int>(s * stride), neighbors);
				if (neighbors.size() != nSets) { badStructure++; continue; }
				for (unsigned int j = 0; j < nSets; j++)
				{
					if (!nsearch.is_active(q, j) && !neighbors[j].empty())
						badStructure++;
					lists[j][s] = std::move(neighbors[j]);
				}
			}
			if (badStructure > 0)
			{
				os << "[FAIL] " << label << " (" << q << "): " << badStructure
					<< " single queries returned a wrong number of lists or non-empty lists for inactive point sets" << std::endl;
				ok = false;
			}

			// Positions of the sampled query points.
			std::vector<Real3> sampled(nSampled);
			for (std::size_t s = 0; s < nSampled; s++)
				sampled[s] = positions[q][s * stride];

			for (unsigned int j = 0; j < nSets; j++)
			{
				if (!nsearch.is_active(q, j))
					continue;
				CheckResult r = compare_lists(sampled.data(), nSampled, positions[j], nsearch.point_set(j).n_points(), nsearch.radius(),
					[&](std::size_t s, std::vector<unsigned int>& list) { list = lists[j][s]; },
					static_cast<std::size_t>(-1),
					[&](std::size_t s, std::vector<unsigned int>& ref)
					{
						if (!compareWithBatch) return false;
						batch_list(nsearch, q, j, s * stride, ref);
						return true;
					});
				if (verbose || !r.ok())
					r.print(os, label + " (" + std::to_string(q) + " -> " + std::to_string(j) + ")");
				ok = ok && r.ok();
			}
		}
		return ok;
	}
}
