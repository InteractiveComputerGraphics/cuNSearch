#include "PointSetImplementation.h"
#include "NotImplementedException.h"

namespace cuNSearch
{
	PointSetImplementation::PointSetImplementation(size_t particleCount, Real3 *particles)
	{
		m_ParticleCount = particleCount;
		m_Particles = particles;

		uint threadStarts = 0;
		ThreadsPerBlock = 64;
		CudaHelper::GetThreadBlocks(static_cast<unsigned int>(particleCount), ThreadsPerBlock, BlockStartsForParticles, threadStarts);

		copyToDevice();
	}

	void PointSetImplementation::copyToDevice()
	{
		d_Particles.resize(m_ParticleCount);
		if (m_ParticleCount > 0)
			CudaHelper::MemcpyHostToDevice(m_Particles, CudaHelper::GetPointer(d_Particles), m_ParticleCount);
	}

	void PointSetImplementation::copyToHost()
	{
		if (m_ParticleCount > 0)
			CudaHelper::MemcpyDeviceToHost(CudaHelper::GetPointer(d_Particles), m_Particles, m_ParticleCount);
	}
}
