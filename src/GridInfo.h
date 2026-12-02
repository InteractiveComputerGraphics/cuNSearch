#pragma once
#include "Types.h"

namespace cuNSearch
{
	/** Description of the sparse search grid of a point set.
	*
	* The grid is not stored densely. Only the occupied cells are stored in a hash table that maps
	* the key of a cell to the range of the cell's particles in the sorted particle array.
	*
	* Cell coordinates are computed as floor((x - GridMin) * InvCellSize) (64 bit integers). The key
	* of a cell is the Morton code of its coordinates modulo 2^CoordBits (CoordMask = 2^CoordBits - 1).
	* CoordBits is chosen such that the bounding box of the point set fits (no wrap around) as long
	* as it extends over at most 2^21 cells per axis. For larger extents, cells which are 2^CoordBits
	* cells apart share a key. This is still correct: their particles only become additional
	* candidates which are rejected by the distance test (the 27 neighboring cells of a query always
	* have distinct keys since CoordBits >= 2).
	*/
	/** Slot of the cell hash table: the particles of the cell with key Key are the sorted
	*   particles [Start, Start + Count). Packed into 16 bytes so that a lookup is a single load. */
	struct alignas(16) CellHashEntry
	{
		unsigned long long Key;
		uint Start;
		uint Count;
	};

	struct GridInfo
	{
		cuNSearch::Real3 GridMin;
		Real InvCellSize;
		unsigned long long CoordMask;
		uint HashMask;               // hash table size - 1 (size is a power of two)
		uint ParticleCount;
		float SquaredSearchRadius;
	};
}
