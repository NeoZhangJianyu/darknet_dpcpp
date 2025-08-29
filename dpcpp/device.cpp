#define INIT_DEV

#include "device.h"

//extern "C" int gpu_index = 0;

void init_device(){

#ifdef GPU
	dev_s= cl::sycl::device(cl::sycl::gpu_selector());
#else
	dev_s = cl::sycl::device(cl::sycl::cpu_selector());
#endif

}
