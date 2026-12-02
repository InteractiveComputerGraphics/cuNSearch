#pragma once
// This is a public header. It does not depend on CUDA headers, so it can be included in host-only
// code. If it is compiled with nvcc, the accessors can also be used in CUDA kernels.

#include <cstddef>

#if defined(__CUDACC__)
	#define CUNSEARCH_HOST_DEVICE __host__ __device__ __forceinline__
#else
	#define CUNSEARCH_HOST_DEVICE inline
#endif

namespace cuNSearch
{
	/** Neighbor lists of all points of one point set (the query set) in one other point set,
	* stored in GPU memory in CSR format:
	*
	*     neighbors of point i: neighbors[offsets[i]] ... neighbors[offsets[i] + counts[i] - 1]
	*
	* offsets has n_points + 1 entries, offsets[n_points] == n_total. The neighbor indices refer to
	* the points of the other point set (same index as in its position array). The order of the
	* neighbors within a list is unspecified.
	*
	* The struct only contains device pointers and sizes, so it can be passed by value to a kernel:
	*
	*     __global__ void computeDensity(cuNSearch::DeviceNeighborList fluidNeighbors, ...)
	*     {
	*         const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	*         if (i >= fluidNeighbors.n_points) return;
	*         for (unsigned int k = 0; k < fluidNeighbors.n_neighbors(i); k++)
	*         {
	*             const unsigned int j = fluidNeighbors.neighbor(i, k);
	*             ...
	*         }
	*     }
	*
	* The pointers stay valid until the next neighborhood search, resize of one of the two point sets
	* or destruction of the NeighborhoodSearch. Fetch the struct again after each search.
	*/
	struct DeviceNeighborList
	{
		const unsigned int* counts = nullptr;     ///< [n_points] number of neighbors of each point
		const unsigned int* offsets = nullptr;    ///< [n_points + 1] start of each list in neighbors
		const unsigned int* neighbors = nullptr;  ///< [n_total] neighbor indices
		unsigned int n_points = 0;                ///< number of points of the query point set
		unsigned int n_total = 0;                 ///< total number of neighbors

		CUNSEARCH_HOST_DEVICE unsigned int n_neighbors(unsigned int i) const { return counts[i]; }
		CUNSEARCH_HOST_DEVICE unsigned int neighbor(unsigned int i, unsigned int k) const { return neighbors[offsets[i] + k]; }
		CUNSEARCH_HOST_DEVICE const unsigned int* neighbor_list(unsigned int i) const { return neighbors + offsets[i]; }
	};

	/** Read-only view of the neighbor list of one point in host memory, returned by
	* PointSet::neighbor_list(). It provides the subset of the std::vector interface used with
	* CompactNSearch (data(), size(), operator[], iterators) and converts implicitly to a pointer
	* (former cuNSearch interface). */
	class NeighborList
	{
	public:
		NeighborList() = default;
		NeighborList(const unsigned int* data, std::size_t size) : m_data(data), m_size(size) {}

		const unsigned int* data() const { return m_data; }
		std::size_t size() const { return m_size; }
		bool empty() const { return m_size == 0; }
		unsigned int operator[](std::size_t k) const { return m_data[k]; }
		const unsigned int* begin() const { return m_data; }
		const unsigned int* end() const { return m_data + m_size; }
		operator const unsigned int*() const { return m_data; }

	private:
		const unsigned int* m_data = nullptr;
		std::size_t m_size = 0;
	};
}
