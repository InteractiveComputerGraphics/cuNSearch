#pragma once
#include "Types.h"
#include "PointSet.h"
#include <thrust/device_vector.h>

namespace cuNSearch
{
	class cuNSearchDeviceData
	{
	public:
		cuNSearchDeviceData(Real searchRadius)
		{
			m_SearchRadius = searchRadius;
		}

		void setSearchRadius(Real searchRadius)
		{
			m_SearchRadius = searchRadius;
		}

		/** Compute min max for the given point set
		*/
		void computeMinMax(PointSet &pointSet);


		/** Constructs the uniform grid for the given point set a updates all cell information to allow queries on this point set
		*/
		void computeCellInformation(PointSet &pointSet);


		/** Queries the neighbors in the given point set for all particles in the query point set.
		*   The lists are stored on the GPU in the query point set (entry neighborListEntry) and
		*   copied to its pinned host buffers if copyToHost is true.
		*/
		void computeNeighborhood(PointSet &queryPointSet, PointSet &pointSet, uint neighborListEntry, bool copyToHost);

		/** Stores the current sort order of the grid as z-sort table (device and host). */
		void computeZSortTable(PointSet &pointSet);

		/** Sets all neighbor lists of the query point set in the given point set to empty (inactive pair). */
		void clearNeighborhood(PointSet &queryPointSet, uint neighborListEntry, bool copyToHost);

		/** Queries the neighbors of a single point in the given point set using the grid that was
		*   built by the last computeCellInformation() call of that point set. The indices are
		*   written to `neighbors` in ascending order.
		*/
		void computeSinglePointNeighborhood(const Real3 &queryPoint, PointSet &pointSet, std::vector<unsigned int> &neighbors);

	private:
		Real m_SearchRadius;

		thrust::device_vector<Int3> d_MinMax;

		//Temporary buffers of the grid construction (shared by all point sets, linear in the number of particles)
		thrust::device_vector<unsigned long long> d_CellKeys;
		thrust::device_vector<unsigned long long> d_SortedCellKeys;
		thrust::device_vector<uint> d_TempIndices;
		thrust::device_vector<unsigned long long> d_UniqueCellKeys;
		thrust::device_vector<uint> d_CellParticleCounts;
		thrust::device_vector<uint> d_CellStarts;
		thrust::device_vector<uint> d_CellCount;
		thrust::device_vector<unsigned char> d_TempStorage;

		//Single point query: result[0] = count, result[1..] = neighbor indices
		thrust::device_vector<uint> d_SinglePointResult;
		std::vector<uint> h_SinglePointResult;
	};
};