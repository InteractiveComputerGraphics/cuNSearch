#pragma once
#include <cuda_runtime.h>

// 64 bit Morton codes (21 bits per axis)
//
// Bit interleaving with the standard "magic bits" method (shifts and masks with binary magic
// numbers, cf. "Interleave bits by Binary Magic Numbers" in Sean Eron Anderson's "Bit Twiddling
// Hacks", public domain).

// "Insert" two 0 bits after each of the 21 low bits of x
__host__ __device__ inline unsigned long long Part1By2_64(unsigned long long x)
{
	x &= 0x1fffffULL;
	x = (x | (x << 32)) & 0x001f00000000ffffULL;
	x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
	x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
	x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
	x = (x | (x << 2)) & 0x1249249249249249ULL;
	return x;
}

__host__ __device__ inline unsigned long long MortonCode3_64(unsigned long long x, unsigned long long y, unsigned long long z)
{
	return (Part1By2_64(z) << 2) | (Part1By2_64(y) << 1) | Part1By2_64(x);
}
