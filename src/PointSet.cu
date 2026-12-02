#include "PointSet.h"
#include "PointSetImplementation.h"
#include "cuda_helper.h"
#include "cuNSearchKernels.cuh"

#include <stdexcept>

namespace cuNSearch
{
	PointSet::PointSet(Real const* x, std::size_t n, bool dynamic, void *user_data)
		: m_x(x), m_n(n), m_dynamic(dynamic), m_user_data(user_data)
	{
		impl = make_unique<PointSetImplementation>(n, (Real3*)x);
	}

	PointSet::PointSet(PointSet const& other)
		: m_x(other.m_x), m_n(other.m_n), m_dynamic(other.m_dynamic), m_user_data(other.m_user_data),
		sortIndices(other.sortIndices)
	{
		impl = make_unique<PointSetImplementation>(*other.impl);
		updateHostViews();
	}

	PointSet::PointSet(PointSet&& other) noexcept = default;

	PointSet& PointSet::operator=(PointSet const& other)
	{
		if (this != &other)
		{
			PointSet tmp(other);
			*this = std::move(tmp);
		}
		return *this;
	}

	PointSet& PointSet::operator=(PointSet&& other) noexcept = default;

	PointSet::~PointSet()
	{
	}

	void PointSet::resize(Real const* x, std::size_t n)
	{
		m_x = x;
		m_n = n;

		impl->resize(n, (Real3*)x);
		updateHostViews();
	}

	void PointSet::updateHostViews()
	{
		neighbors.resize(impl->m_Neighbors.size());
		for (size_t j = 0; j < neighbors.size(); j++)
		{
			auto &n = impl->m_Neighbors[j];
			if (n.HostValid)
			{
				neighbors[j].Counts = n.h_Counts.data();
				neighbors[j].Offsets = n.h_Offsets.data();
				neighbors[j].Neighbors = n.h_Neighbors.data();
			}
			else
			{
				neighbors[j] = HostNeighborSet();
			}
		}
	}

	Real* PointSet::device_points()
	{
		return reinterpret_cast<Real*>(CudaHelper::GetPointer(impl->d_Particles));
	}

	Real const* PointSet::device_points() const
	{
		return reinterpret_cast<Real const*>(CudaHelper::GetPointer(impl->d_Particles));
	}

	DeviceNeighborList PointSet::device_neighbor_list(unsigned int point_set) const
	{
		DeviceNeighborList list;
		if (point_set >= impl->m_Neighbors.size())
			throw std::out_of_range("PointSet::device_neighbor_list(): invalid point set index " + std::to_string(point_set));
		auto &n = impl->m_Neighbors[point_set];
		if (n.PointCount != m_n || n.d_Offsets.size() < m_n + 1)
			return list;   // not searched (inactive pair or no search since the last resize)
		list.counts = CudaHelper::GetPointer(n.d_Counts);
		list.offsets = CudaHelper::GetPointer(n.d_Offsets);
		list.neighbors = n.TotalCount > 0 ? CudaHelper::GetPointer(n.d_Neighbors) : nullptr;
		list.n_points = n.PointCount;
		list.n_total = n.TotalCount;
		return list;
	}

	unsigned int const* PointSet::device_sort_table() const
	{
		return impl->d_ZSortTable.empty() ? nullptr : CudaHelper::GetPointer(impl->d_ZSortTable);
	}

	void PointSet::sort_field_device(void* d_lst, std::size_t elementSize) const
	{
		const size_t n = impl->d_ZSortTable.size();
		if (n == 0 || d_lst == nullptr)
			return;
		if (n != m_n)
			throw std::logic_error("PointSet::sort_field_device(): the sort table does not match the number of points; call z_sort() first");

		auto &temp = impl->d_SortTemp;
		temp.resize(n * elementSize);
		unsigned char *tempPtr = CudaHelper::GetPointer(temp);
		CudaHelper::CheckError(cudaMemcpy(tempPtr, d_lst, n * elementSize, cudaMemcpyDeviceToDevice));

		const uint threads = 256;
		const uint blocks = static_cast<uint>((n + threads - 1) / threads);
		kGatherElements << <blocks, threads >> > (
			static_cast<uint>(n),
			static_cast<uint>(elementSize),
			CudaHelper::GetPointer(impl->d_ZSortTable),
			tempPtr,
			static_cast<unsigned char*>(d_lst));
		CudaHelper::CheckLastError();
	}

	void PointSet::copy_points_to_device()
	{
		impl->copyToDevice();
	}

	void PointSet::copy_points_to_host()
	{
		impl->copyToHost();
	}
};
