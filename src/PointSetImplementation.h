#pragma once
#include "Types.h"
#include "GridInfo.h"
#include <thrust/device_vector.h>
#include <vector>
#include "cuda_helper.h"

namespace cuNSearch
{
	class NeighborhoodSearch;
	class cuNSearchDeviceData;
	class PointSet;

	/** Page-locked host buffer (fast device -> host copies). Grows by 1.5x, deep copies. */
	template <typename T>
	class PinnedBuffer
	{
	public:
		PinnedBuffer() = default;
		PinnedBuffer(PinnedBuffer const& other) { assign(other); }
		PinnedBuffer(PinnedBuffer&& other) noexcept { swap(other); }
		PinnedBuffer& operator=(PinnedBuffer const& other) { if (this != &other) assign(other); return *this; }
		PinnedBuffer& operator=(PinnedBuffer&& other) noexcept { swap(other); return *this; }
		~PinnedBuffer() { release(); }

		/** Ensures a capacity of at least n elements (the content is not preserved). */
		void reserve(size_t n)
		{
			if (n <= m_capacity) return;
			release();
			m_capacity = static_cast<size_t>(n * 1.5) + 1;
			if (cudaMallocHost(&m_data, sizeof(T) * m_capacity) != cudaSuccess)
			{
				m_data = nullptr;
				m_capacity = 0;
				throw CUDAMallocException("cudaMallocHost failed");
			}
		}

		T* data() { return m_data; }
		const T* data() const { return m_data; }

	private:
		void release()
		{
			if (m_data) cudaFreeHost(m_data);
			m_data = nullptr;
			m_capacity = 0;
		}
		void assign(PinnedBuffer const& other)
		{
			release();
			if (other.m_capacity > 0)
			{
				reserve(other.m_capacity);
				std::copy(other.m_data, other.m_data + other.m_capacity, m_data);
			}
		}
		void swap(PinnedBuffer& other) noexcept
		{
			std::swap(m_data, other.m_data);
			std::swap(m_capacity, other.m_capacity);
		}

		T* m_data = nullptr;
		size_t m_capacity = 0;
	};

	/** Neighbor lists of the points of a point set in one other point set. */
	struct NeighborData
	{
		// GPU (CSR): offsets has n + 1 entries
		thrust::device_vector<uint> d_Counts;
		thrust::device_vector<uint> d_Offsets;
		thrust::device_vector<uint> d_Neighbors;
		uint PointCount = 0;
		uint TotalCount = 0;

		// Host copy (only if NeighborhoodSearch::host_neighbor_lists())
		PinnedBuffer<uint> h_Counts;
		PinnedBuffer<uint> h_Offsets;
		PinnedBuffer<uint> h_Neighbors;
		bool HostValid = false;
		bool IsCleared = false;    // lists were set to empty by clearNeighborhood (inactive pair)
	};

	class PointSetImplementation
	{
	public:
		PointSetImplementation(size_t particleCount, Real3 *particles);

		PointSetImplementation(PointSetImplementation const& other) = default;
		PointSetImplementation& operator=(PointSetImplementation const& other) = default;
		~PointSetImplementation() { }

		void resize(size_t particleCount, Real3 *particles)
		{
			m_ParticleCount = particleCount;
			m_Particles = particles;

			uint threadStarts = 0;
			CudaHelper::GetThreadBlocks(static_cast<unsigned int>(particleCount), ThreadsPerBlock, BlockStartsForParticles, threadStarts);

			copyToDevice();

			// Neighbor lists refer to the old point count.
			for (auto &n : m_Neighbors)
			{
				n.PointCount = 0;
				n.TotalCount = 0;
				n.HostValid = false;
			}
		}

		void copyToDevice();
		void copyToHost();

	private:
		friend NeighborhoodSearch;
		friend cuNSearchDeviceData;
		friend PointSet;

		// Min Max of all particles
		Real3 Min, Max;

		size_t m_ParticleCount;

		// Pointer to the host particle data
		Real3 *m_Particles;

		// Number of thread blocks that must be started to start a thread per particle
		int ThreadsPerBlock;
		uint BlockStartsForParticles;

		// All device data for the a point set to perform query operations.
		// The memory requirement is linear in the number of particles (the grid is sparse).
		GridInfo gridInfo;
		thrust::device_vector<Real3> d_Particles;          // positions in user order

		thrust::device_vector<uint> d_SortIndices;         // sorted position -> particle index (z-order)
		thrust::device_vector<PaddedPoint> d_SortedParticles;   // positions in sorted order

		// Hash table of the occupied cells: key -> range [start, start + count) in sorted order
		thrust::device_vector<CellHashEntry> d_CellHashTable;

		// Sort table of the last z_sort (sort_field / sort_field_device)
		thrust::device_vector<uint> d_ZSortTable;
		mutable thrust::device_vector<unsigned char> d_SortTemp;

		// Neighbor lists in each point set (index = other point set)
		std::vector<NeighborData> m_Neighbors;

		/** True if the search grid has been built (by cuNSearchDeviceData::computeCellInformation). */
		bool hasGrid() const { return !d_CellHashTable.empty(); }
	};
};
