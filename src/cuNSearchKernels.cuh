#pragma once
#include <cuda_runtime.h>
#include "Types.h"
#include "GridInfo.h"


// Maximum number of bits per axis of a cell key (3 * 21 = 63 bit Morton code).
#define CUDA_MAX_COORD_BITS 21

// Marks an empty slot of the cell hash table (no valid cell key has bit 63 set).
#define CUDA_EMPTY_CELL_KEY 0xffffffffffffffffULL

// Batch queries (kComputeCounts, kNeighborhoodQueryWithCounts): block size and threads per query
// point. Measured on an RTX 2070 SUPER (about 400k points, 29 neighbors): counting is fastest with
// one thread per point, writing with four (the lanes write adjacent parts of a list).
#define CUDA_QUERY_BLOCK_SIZE 128
#define CUDA_COUNT_GROUP_SIZE 1
#define CUDA_QUERY_GROUP_SIZE 4

typedef unsigned int uint;
typedef unsigned char byte;
using namespace cuNSearch;

__global__ void kComputeMinMax(
	const Real3 *particles,
	uint particleCount,
	float searchRadius,
	Int3 *minCell,
	Int3 *maxCell
);

/** Computes the cell key of each particle and initializes indices[i] = i. */
__global__ void kComputeCellKeys(
	const GridInfo GridInfo,
	const Real3 *particles,
	unsigned long long *cellKeys,
	uint *indices
);

/** sortedParticles[i] = particles[sortIndices[i]] */
__global__ void kGatherParticles(
	const uint particleCount,
	const uint *sortIndices,
	const Real3 *particles,
	PaddedPoint *sortedParticles
);

/** Inserts the occupied cells (unique keys of the sorted particles) into the hash table. */
__global__ void kInsertCells(
	const uint *cellCount,
	const unsigned long long *cellKeys,
	const uint *cellStarts,
	const uint *cellParticleCounts,
	const uint hashMask,
	CellHashEntry *hashTable
);

/** Number of neighbors of each query point (kComputeCounts, CUDA_COUNT_GROUP_SIZE threads per
*   query point). The query points are processed in the sort order of the query point set
*   (querySortIndices / querySortedPoints). */
void LaunchComputeCounts(const uint queryPointCount, const uint *querySortIndices,
	const PaddedPoint *querySortedPoints, const GridInfo &GridInfo, const PaddedPoint *sortedParticles,
	const CellHashEntry *hashTable, uint *neighborCounts);

/** Writes the neighbors counted by LaunchComputeCounts (kNeighborhoodQueryWithCounts) to
*   neighbors + neighborWriteOffsets[i] (CUDA_QUERY_GROUP_SIZE threads per query point). */
void LaunchNeighborhoodQuery(const uint queryPointCount, const uint *querySortIndices,
	const PaddedPoint *querySortedPoints, const GridInfo &GridInfo, const PaddedPoint *sortedParticles,
	const uint *sortIndices, const CellHashEntry *hashTable, const uint *neighborWriteOffsets, uint *neighbors);

/** Neighbors of a single query point in a point set. Must be launched with one block of 27
* threads (one per neighboring grid cell). result[0] must be zero on entry and receives the number
* of neighbors; the indices are written to result[1 .. capacity]. If result[0] > capacity, the
* list is incomplete and the query must be repeated with a larger buffer.
*/
__global__ void kSinglePointQuery(
	const Real3 queryPoint,

	const GridInfo GridInfo,
	const PaddedPoint *sortedParticles,
	const uint *sortIndices,
	const CellHashEntry *hashTable,

	uint *result,
	const uint capacity
);

/** dst[i] = src[sortTable[i]] for n elements of elementSize bytes (sort_field_device). */
__global__ void kGatherElements(
	const uint n,
	const uint elementSize,
	const uint *sortTable,
	const unsigned char *src,
	unsigned char *dst
);
