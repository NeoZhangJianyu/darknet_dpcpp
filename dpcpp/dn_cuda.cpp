#ifdef __cplusplus
extern "C" {
#endif
int gpu_index = 0;
#ifdef __cplusplus
}
#endif


#ifdef GPU

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <dpct/blas_utils.hpp>
#include "oneapi/mkl/blas.hpp"
#include "mkl.h"

#include "dn_cuda.h"
#include "utils.h"
#include "blas.h"
#include <assert.h>
#include <stdlib.h>
#include <time.h>
#include <cmath>

void cuda_set_device(int n) try {
    gpu_index = n;
    /*
    DPCT1003:115: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status = (dpct::dev_mgr::instance().select_device(n), 0);
    check_error(status);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int cuda_get_device() try {
    int n = 0;
    int status = n = dpct::dev_mgr::instance().current_device_id();
    check_error(status);
    return n;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void check_error(int status)
{
    //cudaDeviceSynchronize();
    /*
    DPCT1010:120: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    int status2 = 0;
    /*
    DPCT1000:117: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (status != 0)
    {
        /*
        DPCT1009:121: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        const char *s =
            "cudaGetErrorString not supported" /*cudaGetErrorString(status)*/;
        char buffer[256];
        printf("CUDA Error: %s\n", s);
        /*
        DPCT1001:116: The statement could not be removed.
        */
        assert(0);
        snprintf(buffer, 256, "CUDA Error: %s", s);
        error(buffer);
    }
    /*
    DPCT1000:119: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (status2 != 0)
    {
        /*
        DPCT1009:122: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        const char *s =
            "cudaGetErrorString not supported" /*cudaGetErrorString(status)*/;
        char buffer[256];
        printf("CUDA Error Prev: %s\n", s);
        /*
        DPCT1001:118: The statement could not be removed.
        */
        assert(0);
        snprintf(buffer, 256, "CUDA Error Prev: %s", s);
        error(buffer);
    } 
}

sycl::range<3> cuda_gridsize(size_t n) {
    size_t k = (n-1) / BLOCK + 1;
    size_t x = k;
    size_t y = 1;
    if(x > 65535){
        x = ceil(sqrt(k));
        y = (n-1)/(x*BLOCK) + 1;
    }
    sycl::range<3> d = {1, static_cast<unsigned int>(y),
                        static_cast<unsigned int>(x)};
    //printf("%ld %ld %ld %ld\n", n, x, y, x*y*BLOCK);
    return d;
}

#ifdef CUDNN
cudnnHandle_t cudnn_handle()
{
    static int init[16] = {};
    static cudnnHandle_t handle[16];
    int i = cuda_get_device();
    if(!init[i]) {
        cudnnCreate(&handle[i]);
        init[i] = 1;
    }
    return handle[i];
}
#endif

sycl::queue *blas_handle()
{
    static int init[16] = {};
    static sycl::queue *handle[16];
    int i = cuda_get_device();
    if(!init[i]) {
        handle[i] = &dpct::get_default_queue();
        init[i] = 1;
    }
    return handle[i];
}

float *cuda_make_array(float *x, size_t n) try {
    float *x_gpu;
    size_t size = sizeof(float)*n;
    /*
    DPCT1003:123: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status =
        (x_gpu = (float *)sycl::malloc_device(size, dpct::get_default_queue()),
         0);
    check_error(status);
    if(x){
        /*
        DPCT1003:124: Migrated API does not return error code. (*, 0) is
        inserted. You may need to rewrite this code.
        */
        status = (dpct::get_default_queue().memcpy(x_gpu, x, size).wait(), 0);
	dpct::get_default_queue().wait();
        check_error(status);
    } else {
        fill_gpu(n, 0, x_gpu, 1);
    }
    if(!x_gpu) error("Cuda malloc failed\n");
    return x_gpu;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void cuda_random(float *x_gpu, size_t n)
{
    oneapi::mkl::rng::uniform<float> distr_ct1;
    static oneapi::mkl::rng::philox4x32x10 *gen[16];
    static int init[16] = {};
    int i = cuda_get_device();
    if(!init[i]){
        gen[i] = new oneapi::mkl::rng::philox4x32x10(dpct::get_default_queue(),
                                                     time(0));
        /*
        DPCT1026:125: The call to curandSetPseudoRandomGeneratorSeed was
        removed, because the function call is redundant in DPC++.
        */
        init[i] = 1;
    }
    oneapi::mkl::rng::generate(distr_ct1, *(gen[i]), n, x_gpu);
    /*
    DPCT1010:126: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    check_error(0);
}

float cuda_compare(float *x_gpu, float *x, size_t n, char *s)
{
    float *tmp =(float*) calloc(n, sizeof(float));
    cuda_pull_array(x_gpu, tmp, n);
    //int i;
    //for(i = 0; i < n; ++i) printf("%f %f\n", tmp[i], x[i]);
    axpy_cpu(n, -1, x, 1, tmp, 1);
    float err = dot_cpu(n, tmp, 1, tmp, 1);
    printf("Error %s: %f\n", s, sqrt(err/n));
    free(tmp);
    return err;
}

int *cuda_make_int_array(int *x, size_t n) try {
    int *x_gpu;
    size_t size = sizeof(int)*n;
    /*
    DPCT1003:127: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status =
        (x_gpu = (int *)sycl::malloc_device(size, dpct::get_default_queue()),
         0);
    check_error(status);
    if(x){
        /*
        DPCT1003:128: Migrated API does not return error code. (*, 0) is
        inserted. You may need to rewrite this code.
        */
        status = (dpct::get_default_queue().memcpy(x_gpu, x, size).wait(), 0);
	dpct::get_default_queue().wait();
        check_error(status);
    }
    if(!x_gpu) error("Cuda malloc failed\n");
    return x_gpu;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void cuda_free(float *x_gpu) try {
    /*
    DPCT1003:129: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status = (sycl::free(x_gpu, dpct::get_default_queue()), 0);
    check_error(status);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void cuda_push_array(float *x_gpu, float *x, size_t n) try {
    size_t size = sizeof(float)*n;
    /*
    DPCT1003:130: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status = (dpct::get_default_queue().memcpy(x_gpu, x, size).wait(), 0);
	dpct::get_default_queue().wait();
    check_error(status);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void cuda_pull_array(float *x_gpu, float *x, size_t n) try {
    size_t size = sizeof(float)*n;
    /*
    DPCT1003:131: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status = (dpct::get_default_queue().memcpy(x, x_gpu, size).wait(), 0);
	dpct::get_default_queue().wait();
    check_error(status);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

float cuda_mag_array(float *x_gpu, size_t n)
{
    float *temp =(float*) calloc(n, sizeof(float));
    cuda_pull_array(x_gpu, temp, n);
    float m = mag_array(temp, n);
    free(temp);
    return m;
}
#else
void cuda_set_device(int n){}

#endif
