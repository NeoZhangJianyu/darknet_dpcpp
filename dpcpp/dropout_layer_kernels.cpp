#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/rng/device.hpp>
#include <oneapi/mkl.hpp>
#include <dpct/blas_utils.hpp>

extern "C" {
#include "dropout_layer.h"
#include "dn_cuda.h"
#include "utils.h"
}

void yoloswag420blazeit360noscope(float *input, int size, float *rand, float prob, float scale,
                                  sycl::nd_item<3> item_ct1)
{
    int id = (item_ct1.get_group(2) +
              item_ct1.get_group(1) * item_ct1.get_group_range(2)) *
                 item_ct1.get_local_range().get(2) +
             item_ct1.get_local_id(2);
    if(id < size) input[id] = (rand[id] < prob) ? 0 : input[id]*scale;
}

void forward_dropout_layer_gpu(dropout_layer layer, network net)
{
    if (!net.train) return;
    int size = layer.inputs*layer.batch;
    cuda_random(layer.rand_gpu, size);
    /*
    int i;
    for(i = 0; i < size; ++i){
        layer.rand[i] = rand_uniform();
    }
    cuda_push_array(layer.rand_gpu, layer.rand, size);
    */

    /*
    DPCT1049:132: The workgroup size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the workgroup size if needed.
    */
    dpct::get_default_queue().submit([&](sycl::handler &cgh) {
        auto dpct_group_range = cuda_gridsize(size);

        cgh.parallel_for(
            sycl::nd_range<3>(cuda_gridsize(size) * sycl::range<3>(1, 1, BLOCK),
                              sycl::range<3>(1, 1, BLOCK)),
            [=](sycl::nd_item<3> item_ct1) {
                yoloswag420blazeit360noscope(net.input_gpu, size,
                                             layer.rand_gpu, layer.probability,
                                             layer.scale, item_ct1);
            });
    });
    /*
    DPCT1010:133: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    check_error(0);
}

void backward_dropout_layer_gpu(dropout_layer layer, network net)
{
    if(!net.delta_gpu) return;
    int size = layer.inputs*layer.batch;

    /*
    DPCT1049:134: The workgroup size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the workgroup size if needed.
    */
    dpct::get_default_queue().submit([&](sycl::handler &cgh) {
        auto dpct_group_range = cuda_gridsize(size);

        cgh.parallel_for(
            sycl::nd_range<3>(cuda_gridsize(size) * sycl::range<3>(1, 1, BLOCK),
                              sycl::range<3>(1, 1, BLOCK)),
            [=](sycl::nd_item<3> item_ct1) {
                yoloswag420blazeit360noscope(net.delta_gpu, size,
                                             layer.rand_gpu, layer.probability,
                                             layer.scale, item_ct1);
            });
    });
    /*
    DPCT1010:135: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    check_error(0);
}
