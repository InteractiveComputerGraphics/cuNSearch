#include "cuNSearchKernels.cuh"
#include "Types.h"
#include "helper_mortonCode.h"
#include <cfloat>

#pragma region HelperMethods

/** Integer cell coordinate along one axis. Clamped so that coordinates of extreme or invalid
*   positions (inf, NaN) stay representable; neighboring coordinates (+-1) never overflow. */
inline __device__ long long CellCoordinate(Real x, Real gridMin, Real invCellSize)
{
#ifdef CUNSEARCH_USE_DOUBLE_PRECISION
	double c = floor((x - gridMin) * invCellSize);
	c = fmin(fmax(c, -4.0e18), 4.0e18);   // NaN -> -4e18
#else
	// single precision: no double precision instructions (slow on many GPUs), floor is exact
	float c = floorf((x - gridMin) * invCellSize);
	c = fminf(fmaxf(c, -4.0e18f), 4.0e18f);   // NaN -> -4e18
#endif
	return static_cast<long long>(c);
}

inline __device__ void CellCoordinates(const GridInfo &GridInfo, const Real3 &x, long long &cx, long long &cy, long long &cz)
{
	cx = CellCoordinate(x.x, GridInfo.GridMin.x, GridInfo.InvCellSize);
	cy = CellCoordinate(x.y, GridInfo.GridMin.y, GridInfo.InvCellSize);
	cz = CellCoordinate(x.z, GridInfo.GridMin.z, GridInfo.InvCellSize);
}

/** Key of a cell: Morton code of the coordinates modulo 2^CoordBits. */
inline __device__ unsigned long long CellKey(const GridInfo &GridInfo, long long cx, long long cy, long long cz)
{
	const unsigned long long mask = GridInfo.CoordMask;
	return MortonCode3_64(
		static_cast<unsigned long long>(cx) & mask,
		static_cast<unsigned long long>(cy) & mask,
		static_cast<unsigned long long>(cz) & mask);
}

/** 64 bit finalizer (fmix64) of MurmurHash3 (Austin Appleby, public domain): spreads the Morton
*   keys over the hash table. */
inline __device__ uint HashCellKey(unsigned long long key, uint hashMask)
{
	key ^= key >> 33;
	key *= 0xff51afd7ed558ccdULL;
	key ^= key >> 33;
	key *= 0xc4ceb9fe1a85ec53ULL;
	key ^= key >> 33;
	return static_cast<uint>(key) & hashMask;
}

/** Looks up a cell in the hash table (linear probing). Returns false if the cell is empty. */
inline __device__ bool FindCell(
	unsigned long long key, uint hashMask,
	const CellHashEntry *hashTable,
	uint &start, uint &count)
{
	uint slot = HashCellKey(key, hashMask);
	for (;;)
	{
		const CellHashEntry e = hashTable[slot];
		if (e.Key == key)
		{
			start = e.Start;
			count = e.Count;
			return true;
		}
		if (e.Key == CUDA_EMPTY_CELL_KEY)
			return false;
		slot = (slot + 1) & hashMask;
	}
}

/** Grid cell of a query point and the distances of the point to its neighboring cells.
*
* The cell size equals the search radius r. Per axis, lower2/upper2 is a lower bound of the
* squared distance (in units of r^2) between the query point and the lower/upper neighbor cell.
* A neighbor cell with offset (ox, oy, oz) can only contain neighbors if the sum of these bounds
* over the axes with a non-zero offset is < 1. On average only about 20.6 of the 27 cells pass
* (corner cells in 52%, edge cells in 79% of the cases), the others are skipped without a hash
* lookup.
*
* The bounds are conservative: the position in the cell, frac = t - floor(t) with
* t = (x - GridMin) * InvCellSize, is the value from which the cell coordinate is computed. It is
* reduced by a margin that covers the rounding errors of t (also of the neighbor's t) and the
* skip threshold is slightly above 1 to cover the rounding of the squared distance test. So a
* cell containing a neighbor is never skipped and the neighbor lists are identical (same order)
* to a search of all 27 cells.
*/
struct QueryCell
{
	long long cx, cy, cz;
	float lower2[3], upper2[3];
};

inline __device__ void AxisBounds(Real x, Real gridMin, Real invCellSize, float &lower2, float &upper2)
{
	// t and floor(t) in Real precision, as in CellCoordinate (frac must refer to the same cell)
	const Real t = (x - gridMin) * invCellSize;
	const float frac = static_cast<float>(t - floor(t));
	const float margin = 8.0f * FLT_EPSILON * (fabsf(static_cast<float>(t)) + 1.0f);
	// fmaxf returns 0 for NaN (inf/NaN positions: no cell is skipped)
	const float lower = fmaxf(frac - margin, 0.0f);
	const float upper = fmaxf(1.0f - frac - margin, 0.0f);
	lower2 = lower * lower;
	upper2 = upper * upper;
}

inline __device__ QueryCell MakeQueryCell(const GridInfo &GridInfo, const Real3 &queryPoint)
{
	QueryCell q;
	CellCoordinates(GridInfo, queryPoint, q.cx, q.cy, q.cz);
	AxisBounds(queryPoint.x, GridInfo.GridMin.x, GridInfo.InvCellSize, q.lower2[0], q.upper2[0]);
	AxisBounds(queryPoint.y, GridInfo.GridMin.y, GridInfo.InvCellSize, q.lower2[1], q.upper2[1]);
	AxisBounds(queryPoint.z, GridInfo.GridMin.z, GridInfo.InvCellSize, q.lower2[2], q.upper2[2]);
	return q;
}

/** Lower bound of the squared distance (in units of r^2) to the neighbor cell with offset o. */
inline __device__ float AxisDistance2(const int o, const float lower2, const float upper2)
{
	return (o < 0) ? lower2 : ((o > 0) ? upper2 : 0.0f);
}

/** Finds the particles [start, start + count) of the neighbor cell t (0..26, offset
*   (t % 3 - 1, (t / 3) % 3 - 1, t / 9 - 1)) of the query cell. Returns false if the cell is
*   farther than r from the query point (see QueryCell) or empty. */
inline __device__ bool LookupNeighborCell(
	const int t,
	const QueryCell &qc,
	const GridInfo &GridInfo,
	const CellHashEntry *hashTable,
	uint &start, uint &count)
{
	const int ox = t % 3 - 1, oy = (t / 3) % 3 - 1, oz = t / 9 - 1;
	const float d2 = AxisDistance2(ox, qc.lower2[0], qc.upper2[0]) + AxisDistance2(oy, qc.lower2[1], qc.upper2[1]) +
		AxisDistance2(oz, qc.lower2[2], qc.upper2[2]);
	if (d2 >= 1.0f + 1.0e-5f)
		return false;
	const unsigned long long key = CellKey(GridInfo, qc.cx + ox, qc.cy + oy, qc.cz + oz);
	return FindCell(key, GridInfo.HashMask, hashTable, start, count);
}

/** Neighbor criterion: 0 < |p - q|^2 < r^2 (squared distance in single precision). */
inline __device__ bool IsNeighbor(const PaddedPoint &p, const Real3 &queryPoint, const float squaredRadius)
{
	const Real3 diff = Real3(p.x - queryPoint.x, p.y - queryPoint.y, p.z - queryPoint.z);
	const float squaredDistance = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
	return (squaredDistance < squaredRadius) && (squaredDistance > 0.0f);
}

/** Calls f(particleIndex) for all particles of the neighbor cell t of the query cell that are
*   neighbors of queryPoint, in ascending order of the sorted particles. */
template <typename F>
inline __device__ void ForEachNeighborInCell(
	const int t,
	const QueryCell &qc,
	const Real3 &queryPoint,
	const GridInfo &GridInfo,
	const PaddedPoint *sortedParticles,
	const uint *sortIndices,
	const CellHashEntry *hashTable,
	F f)
{
	uint start, count;
	if (!LookupNeighborCell(t, qc, GridInfo, hashTable, start, count))
		return;
	for (uint i = start; i < start + count; i++)
	{
		if (IsNeighbor(sortedParticles[i], queryPoint, GridInfo.SquaredSearchRadius))
			f(sortIndices[i]);
	}
}

inline __device__ Real3 ToReal3(const PaddedPoint &p)
{
	return Real3(p.x, p.y, p.z);
}

/** Batch queries: G threads (a group) per query point. In round r, lane l of the group handles the
* neighbor cell t = r * G + l (t < 27), i.e. a query needs ceil(27 / G) rounds.
*
* Each lane tests the particles of its cell (CellNeighbors). A prefix sum over the lanes of the
* group gives the write position of each lane's neighbors, so the lanes write adjacent parts of the
* neighbor list. The order of a list is: cells in the order t = 0..26, within a cell ascending in
* the sorted particle order (deterministic and independent of G).
*/
struct CellResult
{
	uint start = 0, count = 0;   // particles of the cell
	uint mask = 0;               // neighbors among the first 32 particles of the cell
	uint neighbors = 0;          // number of neighbors in the cell
};

/** Tests the particles of the neighbor cell t (t >= 27: no cell). Returns the number of
*   neighbors and a bit mask of the neighbors among the first 32 particles of the cell, so that
*   the write pass does not have to test them again. */
inline __device__ CellResult CellNeighbors(
	const int t,
	const QueryCell &qc,
	const Real3 &queryPoint,
	const GridInfo &GridInfo,
	const PaddedPoint *sortedParticles,
	const CellHashEntry *hashTable)
{
	CellResult c;
	if ((t >= 27) || !LookupNeighborCell(t, qc, GridInfo, hashTable, c.start, c.count))
	{
		c.count = 0;
		return c;
	}
	for (uint k = 0; k < c.count; k++)
	{
		if (IsNeighbor(sortedParticles[c.start + k], queryPoint, GridInfo.SquaredSearchRadius))
		{
			c.neighbors++;
			if (k < 32)
				c.mask |= 1u << k;
		}
	}
	return c;
}

#pragma endregion HelperMethods

__global__ void kComputeMinMax(
	const Real3 *particles,
	uint particleCount,
	float searchRadius,
	Int3 *minCell,
	Int3 *maxCell
)
{
	uint particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
	if (particleIndex >= particleCount) return;
	const Real3 particle = particles[particleIndex];

	Int3 cell;
	cell.x = (int)floor(particle.x / searchRadius);
	cell.y = (int)floor(particle.y / searchRadius);
	cell.z = (int)floor(particle.z / searchRadius);

	atomicMin(&(minCell->x), cell.x);
	atomicMin(&(minCell->y), cell.y);
	atomicMin(&(minCell->z), cell.z);

	atomicMax(&(maxCell->x), cell.x);
	atomicMax(&(maxCell->y), cell.y);
	atomicMax(&(maxCell->z), cell.z);
}

__global__ void kComputeCellKeys(
	const GridInfo GridInfo,
	const Real3 *particles,
	unsigned long long *cellKeys,
	uint *indices
)
{
	uint particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
	if (particleIndex >= GridInfo.ParticleCount) return;

	long long cx, cy, cz;
	CellCoordinates(GridInfo, particles[particleIndex], cx, cy, cz);
	cellKeys[particleIndex] = CellKey(GridInfo, cx, cy, cz);
	indices[particleIndex] = particleIndex;
}

__global__ void kGatherParticles(
	const uint particleCount,
	const uint *sortIndices,
	const Real3 *particles,
	PaddedPoint *sortedParticles
)
{
	uint i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= particleCount) return;
	const Real3 p = particles[sortIndices[i]];
	PaddedPoint q;
	q.x = p.x; q.y = p.y; q.z = p.z; q.w = 0;
	sortedParticles[i] = q;
}

__global__ void kInsertCells(
	const uint *cellCount,
	const unsigned long long *cellKeys,
	const uint *cellStarts,
	const uint *cellParticleCounts,
	const uint hashMask,
	CellHashEntry *hashTable
)
{
	uint cell = blockIdx.x * blockDim.x + threadIdx.x;
	if (cell >= *cellCount) return;

	const unsigned long long key = cellKeys[cell];
	uint slot = HashCellKey(key, hashMask);
	for (;;)
	{
		// Keys are unique, so a slot is either empty or occupied by another cell.
		if (atomicCAS(&hashTable[slot].Key, CUDA_EMPTY_CELL_KEY, key) == CUDA_EMPTY_CELL_KEY)
		{
			hashTable[slot].Start = cellStarts[cell];
			hashTable[slot].Count = cellParticleCounts[cell];
			return;
		}
		slot = (slot + 1) & hashMask;
	}
}

// The batch queries process the query points in the z-order of the query point set (group i
// handles query point querySortIndices[i] at position querySortedPoints[i]). Neighboring groups
// then visit the same cells, so the hash table lookups and particle reads are coherent.
// All threads of a warp stay active until the end (shuffles over the full warp).

template <int G>
__global__ void kComputeCounts(
	const uint queryPointCount,
	const uint *querySortIndices,
	const PaddedPoint *querySortedPoints,

	const GridInfo GridInfo,
	const PaddedPoint *sortedParticles,
	const CellHashEntry *hashTable,

	uint *neighborCounts
)
{
	const unsigned long long i = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / G;
	const int lane = static_cast<int>(threadIdx.x % G);
	const bool valid = (i < queryPointCount);

	uint neighborCount = 0;
	if (valid)
	{
		const Real3 particle = ToReal3(querySortedPoints[i]);
		const QueryCell qc = MakeQueryCell(GridInfo, particle);
		for (int t = lane; t < 27; t += G)
			neighborCount += CellNeighbors(t, qc, particle, GridInfo, sortedParticles, hashTable).neighbors;
	}
	for (int offset = G / 2; offset > 0; offset /= 2)
		neighborCount += __shfl_xor_sync(0xffffffffu, neighborCount, offset, G);

	if (valid && (lane == 0))
		neighborCounts[querySortIndices[i]] = neighborCount;
}

template <int G>
__global__ void kNeighborhoodQueryWithCounts(
	const uint queryPointCount,
	const uint *querySortIndices,
	const PaddedPoint *querySortedPoints,

	const GridInfo GridInfo,
	const PaddedPoint *sortedParticles,
	const uint *sortIndices,
	const CellHashEntry *hashTable,

	const uint *neighborWriteOffsets,
	uint *neighbors
)
{
	const unsigned long long i = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / G;
	const int lane = static_cast<int>(threadIdx.x % G);
	const bool valid = (i < queryPointCount);

	Real3 particle = Real3(0, 0, 0);
	QueryCell qc;
	uint *out = nullptr;
	if (valid)
	{
		particle = ToReal3(querySortedPoints[i]);
		qc = MakeQueryCell(GridInfo, particle);
		out = neighbors + neighborWriteOffsets[querySortIndices[i]];
	}

	// Same cells and tests as in kComputeCounts, so exactly the counted neighbors are written.
	for (int round = 0; round * G < 27; round++)
	{
		const int t = round * G + lane;
		CellResult c;
		if (valid)
			c = CellNeighbors(t, qc, particle, GridInfo, sortedParticles, hashTable);

		// write position of the lane: exclusive prefix sum over the lanes of the group
		uint inclusive = c.neighbors;
		for (int d = 1; d < G; d *= 2)
		{
			const uint v = __shfl_up_sync(0xffffffffu, inclusive, d, G);
			if (lane >= d)
				inclusive += v;
		}
		const uint roundTotal = __shfl_sync(0xffffffffu, inclusive, G - 1, G);
		if (!valid)
			continue;

		uint *o = out + (inclusive - c.neighbors);
		// neighbors among the first 32 particles of the cell (from the bit mask)
		uint mask = c.mask;
		while (mask != 0)
		{
			const int k = __ffs(mask) - 1;
			*o++ = sortIndices[c.start + k];
			mask &= mask - 1;
		}
		// remaining particles of large cells
		for (uint k = 32; k < c.count; k++)
		{
			if (IsNeighbor(sortedParticles[c.start + k], particle, GridInfo.SquaredSearchRadius))
				*o++ = sortIndices[c.start + k];
		}
		out += roundTotal;
	}
}

void LaunchComputeCounts(const uint queryPointCount, const uint *querySortIndices,
	const PaddedPoint *querySortedPoints, const GridInfo &GridInfo, const PaddedPoint *sortedParticles,
	const CellHashEntry *hashTable, uint *neighborCounts)
{
	constexpr int G = CUDA_COUNT_GROUP_SIZE;
	const unsigned long long threads = static_cast<unsigned long long>(queryPointCount) * G;
	const unsigned int blocks = static_cast<unsigned int>((threads + CUDA_QUERY_BLOCK_SIZE - 1) / CUDA_QUERY_BLOCK_SIZE);
	kComputeCounts<G> << <blocks, CUDA_QUERY_BLOCK_SIZE >> > (queryPointCount, querySortIndices, querySortedPoints,
		GridInfo, sortedParticles, hashTable, neighborCounts);
}

void LaunchNeighborhoodQuery(const uint queryPointCount, const uint *querySortIndices,
	const PaddedPoint *querySortedPoints, const GridInfo &GridInfo, const PaddedPoint *sortedParticles,
	const uint *sortIndices, const CellHashEntry *hashTable, const uint *neighborWriteOffsets, uint *neighbors)
{
	constexpr int G = CUDA_QUERY_GROUP_SIZE;
	const unsigned long long threads = static_cast<unsigned long long>(queryPointCount) * G;
	const unsigned int blocks = static_cast<unsigned int>((threads + CUDA_QUERY_BLOCK_SIZE - 1) / CUDA_QUERY_BLOCK_SIZE);
	kNeighborhoodQueryWithCounts<G> << <blocks, CUDA_QUERY_BLOCK_SIZE >> > (queryPointCount, querySortIndices,
		querySortedPoints, GridInfo, sortedParticles, sortIndices, hashTable, neighborWriteOffsets, neighbors);
}

__global__ void kSinglePointQuery(
	const Real3 queryPoint,

	const GridInfo GridInfo,
	const PaddedPoint *sortedParticles,
	const uint *sortIndices,
	const CellHashEntry *hashTable,

	uint *result,
	const uint capacity)
{
	const int t = static_cast<int>(threadIdx.x);
	if (t >= 27) return;

	const QueryCell qc = MakeQueryCell(GridInfo, queryPoint);
	ForEachNeighborInCell(t, qc, queryPoint, GridInfo, sortedParticles, sortIndices, hashTable,
		[&](uint neighborIndex)
		{
			uint slot = atomicAdd(&result[0], 1u);
			if (slot < capacity)
				result[1 + slot] = neighborIndex;
			return true;
		});
}

__global__ void kGatherElements(
	const uint n,
	const uint elementSize,
	const uint *sortTable,
	const unsigned char *src,
	unsigned char *dst)
{
	const uint i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const size_t from = static_cast<size_t>(sortTable[i]) * elementSize;
	const size_t to = static_cast<size_t>(i) * elementSize;

	// Copy in the largest word size allowed by size and alignment.
	const size_t align = reinterpret_cast<size_t>(src) | reinterpret_cast<size_t>(dst) | elementSize;
	if ((align & 7) == 0)
	{
		const unsigned long long *s = reinterpret_cast<const unsigned long long*>(src + from);
		unsigned long long *d = reinterpret_cast<unsigned long long*>(dst + to);
		for (uint k = 0; k < elementSize / 8; k++) d[k] = s[k];
	}
	else if ((align & 3) == 0)
	{
		const uint *s = reinterpret_cast<const uint*>(src + from);
		uint *d = reinterpret_cast<uint*>(dst + to);
		for (uint k = 0; k < elementSize / 4; k++) d[k] = s[k];
	}
	else
	{
		for (uint k = 0; k < elementSize; k++) dst[to + k] = src[from + k];
	}
}
