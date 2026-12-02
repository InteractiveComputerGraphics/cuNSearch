
#include "cuNSearch.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/fill.h>

#ifdef DEBUG
#define PRINT_STATS true
#define USE_TIMING(x) x;
#else
#define PRINT_STATS false
#define USE_TIMING(x)
#endif
#include "Timing.h"

#include "NotImplementedException.h"
#include "cuNSearchDeviceData.h"
#include "PointSetImplementation.h"
#include "cuNSearchKernels.cuh"
#include "cuda_helper.h"



namespace cuNSearch
{
	NeighborhoodSearch::NeighborhoodSearch(Real searchRadius, bool /*erase_empty_cells*/)
	{
		deviceData = std::make_unique<cuNSearchDeviceData>(searchRadius);
		set_radius(searchRadius);
	}

	NeighborhoodSearch::~NeighborhoodSearch()
	{

	}

	unsigned int NeighborhoodSearch::add_point_set(Real const* x, std::size_t n, bool is_dynamic,
		bool search_neighbors, bool find_neighbors, void *user_data)
	{
		auto index = pointSets.size();
		pointSets.push_back(PointSet(x, n, is_dynamic, user_data));
		m_activation_table.add_point_set(search_neighbors, find_neighbors);

		for (auto &pointSet : pointSets)
		{
			pointSet.impl->m_Neighbors.resize(pointSets.size());
			pointSet.updateHostViews();
		}

		return static_cast<unsigned int>(index);
	}


	void NeighborhoodSearch::set_radius(Real r)
	{
		this->searchRadius = r;
		deviceData->setSearchRadius(r);
		isInitialized = false;
	}

	void NeighborhoodSearch::zSort(bool uploadPoints)
	{
		for (auto &pointSet : pointSets)
		{
			if (pointSet.n_points() > 0)
				updatePointSet(pointSet, uploadPoints);
			deviceData->computeZSortTable(pointSet);
		}
		m_devicePositions = !uploadPoints;
		// The user reorders the positions with the sort table, so all grids (also those of static
		// point sets) must be rebuilt in the next search.
		isInitialized = false;
	}

	void NeighborhoodSearch::z_sort()
	{
		zSort(true);
	}

	void NeighborhoodSearch::z_sort_device()
	{
		zSort(false);
	}

	void
		NeighborhoodSearch::resize_point_set(unsigned int index, Real const* x, std::size_t size)
	{
		pointSets[index].resize(x, size);
	}

	void
		NeighborhoodSearch::update_activation_table()
	{
		//Update neighborhood search data structures after changing the activation table.
		//If general find_neighbors() function is called there is no requirement to manually update the point sets.
	}

	void
		NeighborhoodSearch::updatePointSet(PointSet &pointSet, bool uploadPoints)
	{
		if (uploadPoints)
		{
			USE_TIMING(Timing::startTiming("Update point sets - copyParticleData"));
			pointSet.impl->copyToDevice();
			USE_TIMING(Timing::stopTiming(PRINT_STATS));
		}

		USE_TIMING(Timing::startTiming("Update point sets - computeMinMax"));
		deviceData->computeMinMax(pointSet);
		USE_TIMING(Timing::stopTiming(PRINT_STATS));

		USE_TIMING(Timing::startTiming("Update point sets - computeCellInformation"));
		deviceData->computeCellInformation(pointSet);
		USE_TIMING(Timing::stopTiming(PRINT_STATS));
	}

	void
		NeighborhoodSearch::search(bool points_changed, bool uploadPoints)
	{
		if (points_changed || !isInitialized)
		{
			for (auto &pointSet : pointSets)
			{
				// Static point sets are only updated once, unless they have been resized since.
				const bool resized = pointSet.n_points() > 0 &&
					(!pointSet.impl->hasGrid() || pointSet.impl->gridInfo.ParticleCount != pointSet.n_points());
				if (!isInitialized || pointSet.is_dynamic() || resized)
				{
					updatePointSet(pointSet, uploadPoints);
				}
			}
		}
		isInitialized = true;
		m_devicePositions = !uploadPoints;

		for (unsigned int i = 0; i < pointSets.size(); i++)
		{
			for (unsigned int j = 0; j < pointSets.size(); j++)
			{
				if (m_activation_table.is_active(i, j))
					deviceData->computeNeighborhood(pointSets[i], pointSets[j], j, m_hostNeighborLists);
				else
					deviceData->clearNeighborhood(pointSets[i], j, m_hostNeighborLists);
			}
		}
	}

	void
		NeighborhoodSearch::find_neighbors(bool points_changed_)
	{
		search(points_changed_, true);
	}

	void
		NeighborhoodSearch::find_neighbors_device(bool points_changed_)
	{
		search(points_changed_, false);
	}

	void
		NeighborhoodSearch::ensureInitialized()
	{
		if (!isInitialized)
		{
			if (m_devicePositions)
			{
				for (auto &pointSet : pointSets)
					updatePointSet(pointSet, false);
				isInitialized = true;
			}
			else
			{
				update_point_sets();
			}
		}
	}

	void
		NeighborhoodSearch::find_neighbors(unsigned int point_set_id, unsigned int point_index, std::vector<std::vector<unsigned int>> &neighbors)
	{
		if (point_set_id >= pointSets.size())
			throw std::out_of_range("NeighborhoodSearch::find_neighbors(): invalid point set index " + std::to_string(point_set_id));
		auto const& querySet = pointSets[point_set_id];
		if (point_index >= querySet.n_points())
			throw std::out_of_range("NeighborhoodSearch::find_neighbors(): invalid point index " + std::to_string(point_index));

		ensureInitialized();

		Real x[3];
		if (m_devicePositions)
			CudaHelper::MemcpyDeviceToHost(const_cast<Real*>(querySet.device_points()) + 3 * point_index, x, 3);
		else
			std::copy(querySet.point(point_index), querySet.point(point_index) + 3, x);
		const Real3 queryPoint = Real3(x[0], x[1], x[2]);

		neighbors.resize(pointSets.size());
		for (unsigned int j = 0; j < pointSets.size(); j++)
		{
			if (m_activation_table.is_active(point_set_id, j))
				deviceData->computeSinglePointNeighborhood(queryPoint, pointSets[j], neighbors[j]);
			else
				neighbors[j].clear();
		}
	}

	void
		NeighborhoodSearch::find_neighbors(Real const* x, std::vector<std::vector<unsigned int>> &neighbors)
	{
		ensureInitialized();

		const Real3 queryPoint = Real3(x[0], x[1], x[2]);

		neighbors.resize(pointSets.size());
		for (unsigned int j = 0; j < pointSets.size(); j++)
		{
			deviceData->computeSinglePointNeighborhood(queryPoint, pointSets[j], neighbors[j]);
		}
	}

	void
		NeighborhoodSearch::update_point_sets()
	{
		for (unsigned int i = 0; i < pointSets.size(); i++)
		{
			update_point_set(i);
		}
		isInitialized = true;
		m_devicePositions = false;
	}

	void
		NeighborhoodSearch::update_point_set(int i)
	{
		updatePointSet(pointSets[i], true);
	}
}
