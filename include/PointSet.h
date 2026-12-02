#pragma once
// This is a public header. Avoid references to cuda or other external references.

#include <vector>
#include <iostream>
#include <algorithm>
#include <memory>

#include "Common.h"
#include "DeviceNeighborList.h"

namespace cuNSearch
{
class NeighborhoodSearch;
class PointSetImplementation;
class cuNSearchDeviceData;

template<typename T, typename... Args>
std::unique_ptr<T> make_unique(Args&&... args)
{
    return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
}

/**
* @class PointSet.
* Represents a set of points in three-dimensional space.
*
* The host interface (n_neighbors, neighbor, neighbor_list, sort_field) matches CompactNSearch.
* The device interface (device_points, device_neighbor_list, sort_field_device) gives direct
* access to the data in GPU memory, e.g. for CUDA solvers.
*/
class PointSet
{
	// Host copy of the neighbor lists of this point set in one other point set (views into
	// pinned memory owned by the implementation).
	struct HostNeighborSet
	{
		const uint *Counts = nullptr;
		const uint *Offsets = nullptr;
		const uint *Neighbors = nullptr;
	};

public:
	PointSet(PointSet const& other);
	PointSet(PointSet&& other) noexcept;
	PointSet& operator=(PointSet const& other);
	PointSet& operator=(PointSet&& other) noexcept;

	~PointSet();
	//Define descructor in cpp file to allow unique_ptr to incomplete type.
	//https://stackoverflow.com/questions/9954518/stdunique-ptr-with-an-incomplete-type-wont-compile

	// ------------------------------------------------------------------------------------------
	// Host interface (CompactNSearch compatible). Requires that the neighbor lists are copied to
	// the host (NeighborhoodSearch::set_host_neighbor_lists(true), the default).
	// ------------------------------------------------------------------------------------------

	/**
	* Returns the number of neighbors of point i in the given point set.
	* @param i Point index.
	* @returns Number of points neighboring point i in point set point_set.
	*/
	inline std::size_t n_neighbors(unsigned int point_set, unsigned int i) const
	{
		return neighbors[point_set].Counts[i];
	}

	/**
	* Fetches id pair of kth neighbor of point i in the given point set.
	* @param point_set Point set index of other point set where neighbors have been searched.
	* @param i Point index for which the neighbor id should be returned.
	* @param k Represents kth neighbor of point i.
	* @returns Index of neighboring point i in point set point_set.
	*/
	inline unsigned int neighbor(unsigned int point_set, unsigned int i, unsigned int k) const
	{
		const auto &neighborSet = neighbors[point_set];
		return neighborSet.Neighbors[neighborSet.Offsets[i] + k];
	}

	/**
	* Returns the neighbors of point i in the given point set. The returned view provides data(),
	* size(), operator[] and iterators (like the std::vector of CompactNSearch) and converts
	* implicitly to const unsigned int*.
	*/
	inline NeighborList neighbor_list(unsigned int point_set, unsigned int i) const
	{
		const auto &neighborSet = neighbors[point_set];
		return NeighborList(neighborSet.Neighbors + neighborSet.Offsets[i], neighborSet.Counts[i]);
	}

	/**
	* @returns the number of points contained in the point set.
	*/
	std::size_t n_points() const { return m_n; }

	/*
	* Returns true, if the point locations may be updated by the user.
	**/
	bool is_dynamic() const { return m_dynamic; }

	/**
	* If true is passed, the point positions may be altered by the user.
	*/
	void set_dynamic(bool v) { m_dynamic = v; }

	Real const* GetPoints() { return m_x; }

	/**
	* Return the user data which can be attached to a point set.
	*/
	void *get_user_data() { return m_user_data; }

	/**
	* Reorders an array according to a previously generated sort table by invocation of the method
	* "z_sort" of class "NeighborhoodSearch". Please note that the method "z_sort" of class
	* "Neighborhood search" has to be called beforehand.
	*/
	template <typename T>
	void sort_field(T* lst) const;

	// ------------------------------------------------------------------------------------------
	// Device interface. All pointers refer to GPU memory.
	// ------------------------------------------------------------------------------------------

	/**
	* GPU copy of the point positions (3 * n_points() Real values, same order as the host array).
	* NeighborhoodSearch::find_neighbors() overwrites it with the host positions of dynamic point
	* sets. A CUDA solver may instead update the positions directly in this buffer and call
	* NeighborhoodSearch::find_neighbors_device(), which uses it without any host transfer.
	*/
	Real* device_points();
	Real const* device_points() const;

	/**
	* Neighbor lists of all points of this point set in point set `point_set` in GPU memory (CSR
	* format, see DeviceNeighborList). Valid after NeighborhoodSearch::find_neighbors() or
	* find_neighbors_device() if this point set searches point set `point_set` (activation
	* table); otherwise all lists are empty. Fetch it again after each search.
	*/
	DeviceNeighborList device_neighbor_list(unsigned int point_set) const;

	/**
	* GPU copy of the sort table of the last z_sort() / z_sort_device(): entry i is the old index
	* of the point that moves to position i.
	*/
	unsigned int const* device_sort_table() const;

	/**
	* Reorders an array in GPU memory according to the sort table of the last z_sort() /
	* z_sort_device() (the GPU equivalent of sort_field). The array must have n_points() elements.
	*/
	template <typename T>
	void sort_field_device(T* d_lst) const { sort_field_device(static_cast<void*>(d_lst), sizeof(T)); }
	void sort_field_device(void* d_lst, std::size_t elementSize) const;

	/** Copies the host positions to device_points(). */
	void copy_points_to_device();

	/** Copies device_points() to the host position array (the array passed to add_point_set /
	*   resize_point_set; its memory must be writable). */
	void copy_points_to_host();

private:
	friend NeighborhoodSearch;
	friend cuNSearchDeviceData;

	// Implementation and cuda data are hidden in the PointSetImplementation class to avoid unnecessary dependencies in public headers.
	std::unique_ptr<PointSetImplementation> impl;

	PointSet(Real const* x, std::size_t n, bool dynamic, void *user_data = nullptr);

	void resize(Real const* x, std::size_t n);

	Real const* point(unsigned int i) const { return &m_x[3*i]; }

	/** Updates the host views after the pinned buffers have been (re)allocated. */
	void updateHostViews();

	Real const* m_x;	//positions of the points
	std::size_t m_n;	//# of points in the set
	bool m_dynamic;		//if false the points do not move and the hash values do not change
	void *m_user_data;

	std::vector<uint> sortIndices;
	std::vector<HostNeighborSet> neighbors;
};


template <typename T>
void PointSet::sort_field(T* lst) const
{
	std::vector<T> tmp(lst, lst + sortIndices.size());
	std::transform(sortIndices.begin(), sortIndices.end(),
		lst,
		[&](unsigned int i) { return tmp[i]; });
}


}
