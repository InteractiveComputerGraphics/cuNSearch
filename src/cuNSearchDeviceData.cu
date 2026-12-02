#include "cuNSearchDeviceData.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>

#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/fill.h>
#include <thrust/scan.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>

#ifdef DEBUG
#define PRINT_STATS true
#define USE_TIMING(x) x;
#else
#define PRINT_STATS false
#define USE_TIMING(x)
#endif
#include "Timing.h"

#include "PointSetImplementation.h"
#include "GridInfo.h"
#include "cuda_helper.h"
#include "cuNSearchKernels.cuh"

namespace cuNSearch
{
	void cuNSearchDeviceData::computeMinMax(PointSet &pointSet)
	{
		if (pointSet.n_points() == 0)
			return;
			
		auto pointSetImpl = pointSet.impl.get();

		Int3 data[2];
		data[0] = Int3(std::numeric_limits<int>().max(), std::numeric_limits<int>().max(), std::numeric_limits<int>().max());
		data[1] = Int3(std::numeric_limits<int>().min(), std::numeric_limits<int>().min(), std::numeric_limits<int>().min());
		d_MinMax.resize(2);
		CudaHelper::MemcpyHostToDevice(data, CudaHelper::GetPointer(d_MinMax), 2);

		kComputeMinMax << <pointSetImpl->BlockStartsForParticles, pointSetImpl->ThreadsPerBlock >> > (
			(Real3*)CudaHelper::GetPointer(pointSetImpl->d_Particles),
			static_cast<unsigned int>(pointSet.n_points()),
			m_SearchRadius,
			CudaHelper::GetPointer(d_MinMax), 
			CudaHelper::GetPointer(d_MinMax) + 1
			);
		CudaHelper::CheckLastError();
		CudaHelper::DeviceSynchronize();

		CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(d_MinMax), data, 2);
		Int3 minCell = data[0];
		Int3 maxCell = data[1];

		pointSetImpl->Min.x = minCell.x * m_SearchRadius;
		pointSetImpl->Min.y = minCell.y * m_SearchRadius;
		pointSetImpl->Min.z = minCell.z * m_SearchRadius;

		pointSetImpl->Max.x = maxCell.x * m_SearchRadius;
		pointSetImpl->Max.y = maxCell.y * m_SearchRadius;
		pointSetImpl->Max.z = maxCell.z * m_SearchRadius;

		//CPU implementation of min max computation
		//Real3 cpuMin, cpuMax;
		//cpuMin = make_Real3(std::numeric_limits<Real>().max());
		//cpuMax = make_Real3(std::numeric_limits<Real>().min());

		//Real3 *points = (Real3 *)pointSet.m_x;
		//for (size_t i = 0; i < pointSet.n_points(); i++)
		//{
		//	cpuMin.x = std::min(cpuMin.x, points[i].x);
		//	cpuMin.y = std::min(cpuMin.y, points[i].y);
		//	cpuMin.z = std::min(cpuMin.z, points[i].z);

		//	cpuMax.x = std::max(cpuMax.x, points[i].x);
		//	cpuMax.y = std::max(cpuMax.y, points[i].y);
		//	cpuMax.z = std::max(cpuMax.z, points[i].z);
		//}
	}

	namespace
	{
		/** Runs a CUB device algorithm with temporary storage taken from (and grown in) tempStorage. */
		template <typename F>
		void RunCub(thrust::device_vector<unsigned char> &tempStorage, F f)
		{
			size_t bytes = 0;
			CudaHelper::CheckError(f(nullptr, bytes));
			if (tempStorage.size() < bytes)
				tempStorage.resize(bytes);
			CudaHelper::CheckError(f(static_cast<void*>(CudaHelper::GetPointer(tempStorage)), bytes));
		}

		uint NextPowerOfTwo(uint x)
		{
			uint p = 1;
			while (p < x) p <<= 1;
			return p;
		}
	}

	void cuNSearchDeviceData::computeCellInformation(PointSet &pointSet)
	{
		if (pointSet.n_points() == 0)
			return;

		auto pointSetImpl = pointSet.impl.get();
		const uint particleCount = static_cast<uint>(pointSet.n_points());
		const Real cellSize = m_SearchRadius;

		// Bounding box in cells (computeMinMax stores Min/Max = cell * cellSize). Only used to choose
		// the origin of the cell coordinates and the number of key bits per axis; the memory does
		// not depend on it.
		const Real3 sceneMin = pointSetImpl->Min;
		const Real3 sceneMax = pointSetImpl->Max;
		double extent = std::max({
			(static_cast<double>(sceneMax.x) - sceneMin.x) / cellSize,
			(static_cast<double>(sceneMax.y) - sceneMin.y) / cellSize,
			(static_cast<double>(sceneMax.z) - sceneMin.z) / cellSize }) + 3.0;   // + padding cell + rounding
		int coordBits = 2;
		while (coordBits < CUDA_MAX_COORD_BITS && static_cast<double>(1ull << coordBits) < extent)
			coordBits++;

		GridInfo gridInfo;
		gridInfo.ParticleCount = particleCount;
		gridInfo.SquaredSearchRadius = static_cast<float>(m_SearchRadius * m_SearchRadius);
		gridInfo.GridMin = sceneMin;
		gridInfo.GridMin -= Real3(cellSize, cellSize, cellSize);   // one cell padding: coordinates >= 0
		gridInfo.InvCellSize = static_cast<Real>(1.0) / cellSize;
		gridInfo.CoordMask = (1ull << coordBits) - 1ull;

		const uint blocks = pointSetImpl->BlockStartsForParticles;
		const int threads = pointSetImpl->ThreadsPerBlock;

		// 1. Cell key of each particle
		USE_TIMING(Timing::startTiming("computeCellInformation - cell keys"));
		d_CellKeys.resize(particleCount);
		d_SortedCellKeys.resize(particleCount);
		d_TempIndices.resize(particleCount);
		pointSetImpl->d_SortIndices.resize(particleCount);

		kComputeCellKeys << <blocks, threads >> > (
			gridInfo,
			(Real3*)CudaHelper::GetPointer(pointSetImpl->d_Particles),
			CudaHelper::GetPointer(d_CellKeys),
			CudaHelper::GetPointer(d_TempIndices));
		CudaHelper::CheckLastError();
		USE_TIMING(Timing::stopTiming(PRINT_STATS));

		// 2. Sort the particles by cell key (z-order). Only the used key bits are sorted; the radix
		//    sort is stable, so particles within a cell keep their index order.
		USE_TIMING(Timing::startTiming("computeCellInformation - radix sort"));
		{
			const unsigned long long *keysIn = CudaHelper::GetPointer(d_CellKeys);
			unsigned long long *keysOut = CudaHelper::GetPointer(d_SortedCellKeys);
			const uint *valuesIn = CudaHelper::GetPointer(d_TempIndices);
			uint *valuesOut = CudaHelper::GetPointer(pointSetImpl->d_SortIndices);
			const int endBit = 3 * coordBits;
			RunCub(d_TempStorage, [&](void *temp, size_t &bytes)
			{
				return cub::DeviceRadixSort::SortPairs(temp, bytes, keysIn, keysOut, valuesIn, valuesOut,
					static_cast<int>(particleCount), 0, endBit);
			});
		}
		USE_TIMING(Timing::stopTiming(PRINT_STATS));

		// 3. Positions in sorted order (coalesced reads in the queries)
		pointSetImpl->d_SortedParticles.resize(particleCount);
		kGatherParticles << <blocks, threads >> > (
			particleCount,
			CudaHelper::GetPointer(pointSetImpl->d_SortIndices),
			(Real3*)CudaHelper::GetPointer(pointSetImpl->d_Particles),
			(PaddedPoint*)CudaHelper::GetPointer(pointSetImpl->d_SortedParticles));
		CudaHelper::CheckLastError();

		// 4. Occupied cells: run-length encoding of the sorted keys
		USE_TIMING(Timing::startTiming("computeCellInformation - occupied cells"));
		d_UniqueCellKeys.resize(particleCount);
		d_CellParticleCounts.resize(particleCount);
		d_CellStarts.resize(particleCount);
		d_CellCount.resize(1);
		{
			const unsigned long long *keys = CudaHelper::GetPointer(d_SortedCellKeys);
			unsigned long long *uniqueKeys = CudaHelper::GetPointer(d_UniqueCellKeys);
			uint *counts = CudaHelper::GetPointer(d_CellParticleCounts);
			uint *numCells = CudaHelper::GetPointer(d_CellCount);
			RunCub(d_TempStorage, [&](void *temp, size_t &bytes)
			{
				return cub::DeviceRunLengthEncode::Encode(temp, bytes, keys, uniqueKeys, counts, numCells,
					static_cast<int>(particleCount));
			});
		}
		uint cellCount = 0;
		CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(d_CellCount), &cellCount, 1);
		{
			const uint *counts = CudaHelper::GetPointer(d_CellParticleCounts);
			uint *starts = CudaHelper::GetPointer(d_CellStarts);
			RunCub(d_TempStorage, [&](void *temp, size_t &bytes)
			{
				return cub::DeviceScan::ExclusiveSum(temp, bytes, counts, starts, static_cast<int>(cellCount));
			});
		}
		USE_TIMING(Timing::stopTiming(PRINT_STATS));

		// 5. Hash table of the occupied cells (load factor <= 0.5)
		USE_TIMING(Timing::startTiming("computeCellInformation - hash table"));
		const uint tableSize = NextPowerOfTwo(std::max(2u * cellCount, 32u));
		gridInfo.HashMask = tableSize - 1;
		CellHashEntry emptyEntry;
		emptyEntry.Key = CUDA_EMPTY_CELL_KEY;
		emptyEntry.Start = 0;
		emptyEntry.Count = 0;
		pointSetImpl->d_CellHashTable.resize(tableSize);
		thrust::fill(pointSetImpl->d_CellHashTable.begin(), pointSetImpl->d_CellHashTable.end(), emptyEntry);

		const uint cellThreads = 256;
		kInsertCells << <(cellCount + cellThreads - 1) / cellThreads, cellThreads >> > (
			CudaHelper::GetPointer(d_CellCount),
			CudaHelper::GetPointer(d_UniqueCellKeys),
			CudaHelper::GetPointer(d_CellStarts),
			CudaHelper::GetPointer(d_CellParticleCounts),
			gridInfo.HashMask,
			CudaHelper::GetPointer(pointSetImpl->d_CellHashTable));
		CudaHelper::CheckLastError();
		CudaHelper::DeviceSynchronize();
		USE_TIMING(Timing::stopTiming(PRINT_STATS));

		pointSetImpl->gridInfo = gridInfo;
	}

	void cuNSearchDeviceData::computeZSortTable(PointSet &pointSet)
	{
		auto pointSetImpl = pointSet.impl.get();
		const size_t n = pointSet.n_points();
		if (n == 0 || !pointSetImpl->hasGrid() || pointSetImpl->d_SortIndices.size() != n)
		{
			pointSetImpl->d_ZSortTable.clear();
			pointSet.sortIndices.clear();
			return;
		}
		pointSetImpl->d_ZSortTable = pointSetImpl->d_SortIndices;
		pointSet.sortIndices.resize(n);
		CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(pointSetImpl->d_SortIndices), pointSet.sortIndices.data(), n);
	}

	void cuNSearchDeviceData::clearNeighborhood(PointSet &queryPointSet, uint neighborListEntry, bool copyToHost)
	{
		NeighborData &result = queryPointSet.impl->m_Neighbors[neighborListEntry];
		const uint particleCount = static_cast<uint>(queryPointSet.n_points());

		// Already empty lists of the right size?
		const bool deviceDone = result.PointCount == particleCount && result.TotalCount == 0 &&
			result.d_Offsets.size() == particleCount + 1 && result.IsCleared;
		if (deviceDone && (result.HostValid || !copyToHost))
			return;

		result.PointCount = particleCount;
		result.TotalCount = 0;
		result.d_Counts.resize(particleCount);
		result.d_Offsets.resize(particleCount + 1);
		thrust::fill(result.d_Counts.begin(), result.d_Counts.end(), 0u);
		thrust::fill(result.d_Offsets.begin(), result.d_Offsets.end(), 0u);
		result.d_Neighbors.clear();
		result.IsCleared = true;

		result.HostValid = false;
		if (copyToHost)
		{
			result.h_Counts.reserve(particleCount);
			result.h_Offsets.reserve(particleCount + 1);
			result.h_Neighbors.reserve(1);
			std::fill(result.h_Counts.data(), result.h_Counts.data() + particleCount, 0u);
			std::fill(result.h_Offsets.data(), result.h_Offsets.data() + particleCount + 1, 0u);
			result.HostValid = true;
		}
		queryPointSet.updateHostViews();
	}

	void cuNSearchDeviceData::computeNeighborhood(PointSet &queryPointSet, PointSet &pointSet, uint neighborListEntry, bool copyToHost)
	{
		auto queryPointSetImpl = queryPointSet.impl.get();
		auto pointSetImpl = pointSet.impl.get();
		NeighborData &result = queryPointSetImpl->m_Neighbors[neighborListEntry];
		result.IsCleared = false;

		const uint particleCount = static_cast<uint>(queryPointSet.n_points());
		result.PointCount = particleCount;
		result.TotalCount = 0;
		result.HostValid = false;
		result.d_Counts.resize(particleCount);
		result.d_Offsets.resize(particleCount + 1);

		if (particleCount == 0)
		{
			thrust::fill(result.d_Offsets.begin(), result.d_Offsets.end(), 0u);
		}
		else if (pointSet.n_points() == 0)
		{
			// Empty point set: no grid has been built for it, so the kernels must not be started.
			// All query points simply have no neighbors in this point set.
			thrust::fill(result.d_Counts.begin(), result.d_Counts.end(), 0u);
			thrust::fill(result.d_Offsets.begin(), result.d_Offsets.end(), 0u);
		}
		else
		{
			USE_TIMING(Timing::startTiming("Execute kNeighborCount"));
			LaunchComputeCounts(
				particleCount,
				CudaHelper::GetPointer(queryPointSetImpl->d_SortIndices),
				(PaddedPoint*)CudaHelper::GetPointer(queryPointSetImpl->d_SortedParticles),

				pointSetImpl->gridInfo,
				(PaddedPoint*)CudaHelper::GetPointer(pointSetImpl->d_SortedParticles),
				CudaHelper::GetPointer(pointSetImpl->d_CellHashTable),

				CudaHelper::GetPointer(result.d_Counts)
				);
			CudaHelper::CheckLastError();
			USE_TIMING(Timing::stopTiming(PRINT_STATS));

			// offsets[0] = 0, offsets[i + 1] = counts[0] + ... + counts[i]
			CudaHelper::CheckError(cudaMemsetAsync(CudaHelper::GetPointer(result.d_Offsets), 0, sizeof(uint)));
			{
				const uint *counts = CudaHelper::GetPointer(result.d_Counts);
				uint *offsets = CudaHelper::GetPointer(result.d_Offsets) + 1;
				RunCub(d_TempStorage, [&](void *temp, size_t &bytes)
				{
					return cub::DeviceScan::InclusiveSum(temp, bytes, counts, offsets, static_cast<int>(particleCount));
				});
			}
			uint totalNeighborCount = 0;
			CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(result.d_Offsets) + particleCount, &totalNeighborCount, 1);
			result.TotalCount = totalNeighborCount;
			result.d_Neighbors.resize(totalNeighborCount);

			USE_TIMING(Timing::startTiming("Execute kNeighborhoodQueryWithCounts"));
			if (totalNeighborCount > 0)
			{
				LaunchNeighborhoodQuery(
					particleCount,
					CudaHelper::GetPointer(queryPointSetImpl->d_SortIndices),
					(PaddedPoint*)CudaHelper::GetPointer(queryPointSetImpl->d_SortedParticles),

					pointSetImpl->gridInfo,
					(PaddedPoint*)CudaHelper::GetPointer(pointSetImpl->d_SortedParticles),
					CudaHelper::GetPointer(pointSetImpl->d_SortIndices),
					CudaHelper::GetPointer(pointSetImpl->d_CellHashTable),

					CudaHelper::GetPointer(result.d_Offsets),
					CudaHelper::GetPointer(result.d_Neighbors)
					);
				CudaHelper::CheckLastError();
			}
			USE_TIMING(Timing::stopTiming(PRINT_STATS));
		}

		if (copyToHost)
		{
			USE_TIMING(Timing::startTiming("Neighbor copy from device to host"));
			result.h_Counts.reserve(particleCount);
			result.h_Offsets.reserve(particleCount + 1);
			result.h_Neighbors.reserve(result.TotalCount);
			CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(result.d_Offsets), result.h_Offsets.data(), particleCount + 1);
			if (particleCount > 0)
				CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(result.d_Counts), result.h_Counts.data(), particleCount);
			if (result.TotalCount > 0)
				CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(result.d_Neighbors), result.h_Neighbors.data(), result.TotalCount);
			result.HostValid = true;
			USE_TIMING(Timing::stopTiming(PRINT_STATS));
		}
		queryPointSet.updateHostViews();
	}
}
namespace cuNSearch
{
	void cuNSearchDeviceData::computeSinglePointNeighborhood(const Real3 &queryPoint, PointSet &pointSet, std::vector<unsigned int> &neighbors)
	{
		neighbors.clear();
		if (pointSet.n_points() == 0)
			return;

		auto pointSetImpl = pointSet.impl.get();

		// Grid not built yet (should be ensured by the caller).
		if (!pointSetImpl->hasGrid())
			return;

		uint capacity = std::max<uint>(256u, static_cast<uint>(d_SinglePointResult.size() > 0 ? d_SinglePointResult.size() - 1 : 0));
		for (;;)
		{
			if (d_SinglePointResult.size() < capacity + 1)
				d_SinglePointResult.resize(capacity + 1);

			cudaMemset(CudaHelper::GetPointer(d_SinglePointResult), 0, sizeof(uint));
			kSinglePointQuery << <1, 27 >> > (
				queryPoint,
				pointSetImpl->gridInfo,
				(PaddedPoint*)CudaHelper::GetPointer(pointSetImpl->d_SortedParticles),
				CudaHelper::GetPointer(pointSetImpl->d_SortIndices),
				CudaHelper::GetPointer(pointSetImpl->d_CellHashTable),
				CudaHelper::GetPointer(d_SinglePointResult),
				capacity
				);
			CudaHelper::CheckLastError();

			// Single synchronous copy of count + indices.
			h_SinglePointResult.resize(capacity + 1);
			CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(d_SinglePointResult), h_SinglePointResult.data(), capacity + 1);

			uint count = h_SinglePointResult[0];
			if (count <= capacity)
			{
				neighbors.assign(h_SinglePointResult.begin() + 1, h_SinglePointResult.begin() + 1 + count);
				break;
			}
			// Buffer too small: repeat with a larger buffer.
			capacity = 2 * count;
		}

		// Deterministic order (the kernel appends in arbitrary order).
		std::sort(neighbors.begin(), neighbors.end());
	}
}
