#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <dpct/blas_utils.hpp>
#include "oneapi/mkl/blas.hpp"
#include "mkl.h"

#include "gemm.h"
#include "utils.h"
#include "dn_cuda.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

void gemm_bin(int M, int N, int K, float ALPHA,
        char  *A, int lda,
        float *B, int ldb,
        float *C, int ldc)
{
    int i,j,k;
    for(i = 0; i < M; ++i){
        for(k = 0; k < K; ++k){
            char A_PART = A[i*lda+k];
            if(A_PART){
                for(j = 0; j < N; ++j){
                    C[i*ldc+j] += B[k*ldb+j];
                }
            } else {
                for(j = 0; j < N; ++j){
                    C[i*ldc+j] -= B[k*ldb+j];
                }
            }
        }
    }
}

float *random_matrix(int rows, int cols)
{
    int i;
    float *m =(float*) calloc(rows*cols, sizeof(float));
    for(i = 0; i < rows*cols; ++i){
        m[i] = (float)rand()/RAND_MAX;
    }
    return m;
}

void time_random_matrix(int TA, int TB, int m, int k, int n)
{
    float *a;
    if(!TA) a = random_matrix(m,k);
    else a = random_matrix(k,m);
    int lda = (!TA)?k:m;
    float *b;
    if(!TB) b = random_matrix(k,n);
    else b = random_matrix(n,k);
    int ldb = (!TB)?n:k;

    float *c = random_matrix(m,n);
    int i;
    /*
    DPCT1008:136: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    clock_t start = clock(), end;
    for(i = 0; i<10; ++i){
        gemm_cpu(TA,TB,m,n,k,1,a,lda,b,ldb,1,c,n);
    }
    /*
    DPCT1008:137: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    end = clock();
    printf("Matrix Multiplication %dx%d * %dx%d, TA=%d, TB=%d: %lf ms\n",m,k,k,n, TA, TB, (float)(end-start)/CLOCKS_PER_SEC);
    free(a);
    free(b);
    free(c);
}


void gemm(int TA, int TB, int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float BETA,
        float *C, int ldc)
{
    gemm_cpu( TA,  TB,  M, N, K, ALPHA,A,lda, B, ldb,BETA,C,ldc);
}

void gemm_nn(int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float *C, int ldc)
{
    int i,j,k;
    #pragma omp parallel for
    for(i = 0; i < M; ++i){
        for(k = 0; k < K; ++k){
            float A_PART = ALPHA*A[i*lda+k];
            for(j = 0; j < N; ++j){
                C[i*ldc+j] += A_PART*B[k*ldb+j];
            }
        }
    }
}

void gemm_nt(int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float *C, int ldc)
{
    int i,j,k;
    #pragma omp parallel for
    for(i = 0; i < M; ++i){
        for(j = 0; j < N; ++j){
            float sum = 0;
            for(k = 0; k < K; ++k){
                sum += ALPHA*A[i*lda+k]*B[j*ldb + k];
            }
            C[i*ldc+j] += sum;
        }
    }
}

void gemm_tn(int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float *C, int ldc)
{
    int i,j,k;
    #pragma omp parallel for
    for(i = 0; i < M; ++i){
        for(k = 0; k < K; ++k){
            float A_PART = ALPHA*A[k*lda+i];
            for(j = 0; j < N; ++j){
                C[i*ldc+j] += A_PART*B[k*ldb+j];
            }
        }
    }
}

void gemm_tt(int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float *C, int ldc)
{
    int i,j,k;
    #pragma omp parallel for
    for(i = 0; i < M; ++i){
        for(j = 0; j < N; ++j){
            float sum = 0;
            for(k = 0; k < K; ++k){
                sum += ALPHA*A[i+k*lda]*B[k+j*ldb];
            }
            C[i*ldc+j] += sum;
        }
    }
}


void gemm_cpu(int TA, int TB, int M, int N, int K, float ALPHA,
        float *A, int lda,
        float *B, int ldb,
        float BETA,
        float *C, int ldc)
{
    //printf("cpu: %d %d %d %d %d %f %d %d %f %d\n",TA, TB, M, N, K, ALPHA, lda, ldb, BETA, ldc);
    int i, j;
    for(i = 0; i < M; ++i){
        for(j = 0; j < N; ++j){
            C[i*ldc + j] *= BETA;
        }
    }
    if(!TA && !TB)
        gemm_nn(M, N, K, ALPHA,A,lda, B, ldb,C,ldc);
    else if(TA && !TB)
        gemm_tn(M, N, K, ALPHA,A,lda, B, ldb,C,ldc);
    else if(!TA && TB)
        gemm_nt(M, N, K, ALPHA,A,lda, B, ldb,C,ldc);
    else
        gemm_tt(M, N, K, ALPHA,A,lda, B, ldb,C,ldc);
}

#ifdef GPU

#include <math.h>

/*not used. only for reference*/
void gemm_dpcpp(sycl::queue q, int m, int n, int k, float* A, float* B, float* C) {
    try{
      q.submit([&](sycl::handler& h) {
        int width_a = k;
        h.parallel_for(sycl::range(m, n), [=](sycl::id<2> index) {
            int row = index[0];
            int col = index[1];
            float sum = 0.0f;
            for (int i = 0; i < width_a; i++) {
                sum += A[row*k+i] * B[i*n+col];
            }
            C[row*n+col] = sum;
            });
        });
    }catch (sycl::exception const& e) {
        std::cout << "An exception is caught while multiplying matrices.\n";
        std::terminate();
    }
}

void gemm_gpu_mkl(int TA, int TB, int M, int N, int K, float ALPHA, float *A_gpu,
              int lda, float *B_gpu, int ldb, float BETA, float *C_gpu,
              int ldc) try {
    sycl::queue *handle = blas_handle();
    /*
    DPCT1003:138: Migrated API does not return error code. (*, 0) is inserted.
    You may need to rewrite this code.
    */
    int status =
        (int)(oneapi::mkl::blas::gemm(
                  *handle,
                  (TB ? oneapi::mkl::transpose::trans
                      : oneapi::mkl::transpose::nontrans),
                  (TA ? oneapi::mkl::transpose::trans
                      : oneapi::mkl::transpose::nontrans),
                  N, M, K, ALPHA, B_gpu, ldb, A_gpu,
                  lda, BETA, C_gpu, ldc),
              0);

    check_error(status);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void gemm_dpcpp_nn(sycl::queue q, int M, int N, int K, float ALPHA,
        float *A_gpu, int lda,
        float *B_gpu, int ldb,
        float *C_gpu, int ldc)
{
    try{
        q.submit([&](sycl::handler& h) {
        int width_a = K;
        h.parallel_for(sycl::range(M, N), [=](sycl::id<2> index) {
            int row = index[0];
            int col = index[1];
            float sum = 0.0f;
            for (int i = 0; i < width_a; i++) {
                sum += A_gpu[row*lda+i] * B_gpu[i*ldb+col];
            }
            C_gpu[row*ldc+col] = ALPHA*sum;
            });
        });
    }catch (sycl::exception const& e) {
        std::cout << "An exception is caught while multiplying matrices.\n";
        std::terminate();
    }

}

void gemm_dpcpp_nt(sycl::queue q, int M, int N, int K, float ALPHA,
        float *A_gpu, int lda,
        float *B_gpu, int ldb,
        float *C_gpu, int ldc)
{
    try{
        q.submit([&](sycl::handler& h) {
        int width_a = K;
        //cl::sycl::stream output(4096, 4096, h);
        // Execute kernel.
        h.parallel_for(sycl::range(M, N), [=](sycl::id<2> index) {
            int row = index[0];
            int col = index[1];
            float sum = 0.0f;
            for (int i = 0; i < width_a; i++) {
                sum += A_gpu[row*lda+i] * B_gpu[col*ldb+i];
            }
            C_gpu[row*ldc+col] = ALPHA*sum;
            });
        });
    }catch (sycl::exception const& e) {
        std::cout << "An exception is caught while multiplying matrices.\n";
        std::terminate();
    }

}

void gemm_dpcpp_tn(sycl::queue q, int M, int N, int K, float ALPHA,
        float *A_gpu, int lda,
        float *B_gpu, int ldb,
        float *C_gpu, int ldc)
{
    try{
        q.submit([&](sycl::handler& h) {
        int width_a = K;

        h.parallel_for(sycl::range(M, N), [=](sycl::id<2> index) {
            int row = index[0];
            int col = index[1];
            float sum = 0.0f;
            for (int i = 0; i < width_a; i++) {
                sum += A_gpu[i*lda+row] * B_gpu[i*ldb+col];
            }
            C_gpu[row*ldc+col] = ALPHA*sum;
            });
        });
    }catch (sycl::exception const& e) {
        std::cout << "An exception is caught while multiplying matrices.\n";
        std::terminate();
    }
}

void gemm_dpcpp_tt(sycl::queue q, int M, int N, int K, float ALPHA,
        float *A_gpu, int lda,
        float *B_gpu, int ldb,
        float *C_gpu, int ldc)
{
    try{
        q.submit([&](sycl::handler& h) {
        int width_a = K;
        h.parallel_for(sycl::range(M, N), [=](sycl::id<2> index) {
            int row = index[0];
            int col = index[1];
            float sum = 0.0f;
            for (int i = 0; i < width_a; i++) {
                sum += A_gpu[i*lda+row] * B_gpu[col*ldb+i];
            }
            C_gpu[row*ldc+col] = ALPHA*sum;
            });
        });
    }catch (sycl::exception const& e) {
        std::cout << "An exception is caught while multiplying matrices.\n";
        std::terminate();
    }
}


void gemm_gpu_dpcpp(int TA, int TB, int M, int N, int K, float ALPHA, float *A_gpu,
              int lda, float *B_gpu, int ldb, float BETA, float *C_gpu,
              int ldc) try {
    sycl::queue *q = blas_handle();

    if (BETA!=1.0){
        try{
          (*q).submit([&](sycl::handler& h) {
            //cl::sycl::stream output(4096, 4096, h);
            // Execute kernel.
            h.parallel_for(sycl::range(M, N), [=](sycl::id<2> index) {
                int row = index[0];
                int col = index[1];
                C_gpu[row*ldc+col] *= BETA;
                });
            });
        }catch (sycl::exception const& e) {
            std::cout << "An exception is caught while multiplying matrices.\n";
            std::terminate();
        }
    }

    if(!TA && !TB)
        gemm_dpcpp_nn(*q, M, N, K, ALPHA,A_gpu,lda, B_gpu, ldb,C_gpu,ldc);
    else if(TA && !TB)
        gemm_dpcpp_tn(*q, M, N, K, ALPHA,A_gpu,lda, B_gpu, ldb,C_gpu,ldc);
    else if(!TA && TB)
        gemm_dpcpp_nt(*q, M, N, K, ALPHA,A_gpu,lda, B_gpu, ldb,C_gpu,ldc);
    else
        gemm_dpcpp_tt(*q, M, N, K, ALPHA,A_gpu,lda, B_gpu, ldb,C_gpu,ldc);

}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void gemm_gpu(int TA, int TB, int M, int N, int K, float ALPHA, float *A_gpu,
              int lda, float *B_gpu, int ldb, float BETA, float *C_gpu,
              int ldc) try {
    // gemm_gpu_mkl(TA, TB, M, N, K, ALPHA, A_gpu,lda, B_gpu, ldb, BETA, C_gpu, ldc);
    gemm_gpu_dpcpp(TA, TB, M, N, K, ALPHA, A_gpu,lda, B_gpu, ldb, BETA, C_gpu, ldc);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void time_gpu_random_matrix(int TA, int TB, int m, int k, int n)
{
    float *a;
    if(!TA) a = random_matrix(m,k);
    else a = random_matrix(k,m);
    int lda = (!TA)?k:m;
    float *b;
    if(!TB) b = random_matrix(k,n);
    else b = random_matrix(n,k);
    int ldb = (!TB)?n:k;

    float *c = random_matrix(m,n);
    int i;
    /*
    DPCT1008:139: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    clock_t start = clock(), end;
    for(i = 0; i<32; ++i){
        gemm_gpu(TA,TB,m,n,k,1,a,lda,b,ldb,1,c,n);
    }
    /*
    DPCT1008:140: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    end = clock();
    printf("Matrix Multiplication %dx%d * %dx%d, TA=%d, TB=%d: %lf s\n",m,k,k,n, TA, TB, (float)(end-start)/CLOCKS_PER_SEC);
    free(a);
    free(b);
    free(c);
}

void time_gpu(int TA, int TB, int m, int k, int n)
{
    int iter = 1;
    float *a = random_matrix(m,k);
    float *b = random_matrix(k,n);

    int lda = (!TA)?k:m;
    int ldb = (!TB)?n:k;

    float *c = random_matrix(m,n);

    float *a_cl = cuda_make_array(a, m*k);
    float *b_cl = cuda_make_array(b, k*n);
    float *c_cl = cuda_make_array(c, m*n);

    int i;
    /*
    DPCT1008:141: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    clock_t start = clock(), end;
    for(i = 0; i<iter; ++i){
        gemm_gpu_dpcpp(TA,TB,m,n,k,1,a_cl,lda,b_cl,ldb,1,c_cl,n);
        //dpct::get_current_device().queues_wait_and_throw();
    }
    double flop = ((double)m)*n*(2.*k + 2.)*iter;
    double gflop = flop / sycl::pown(10., 9);
    /*
    DPCT1008:142: clock function is not defined in the DPC++. This is a
    hardware-specific feature. Consult with your hardware vendor to find a
    replacement.
    */
    end = clock();
    double seconds = sec(end-start);
    printf("Matrix Multiplication %dx%d * %dx%d, TA=%d, TB=%d: %lf s, %lf GFLOPS\n",m,k,k,n, TA, TB, seconds, gflop/seconds);
    cuda_free(a_cl);
    cuda_free(b_cl);
    cuda_free(c_cl);
    free(a);
    free(b);
    free(c);
}


void test_gpu_accuracy(int TA, int TB, int m, int k, int n)
{
    srand(0);
    float *a;
    if(!TA) a = random_matrix(m,k);
    else a = random_matrix(k,m);
    int lda = (!TA)?k:m;
    float *b;
    if(!TB) b = random_matrix(k,n);
    else b = random_matrix(n,k);
    int ldb = (!TB)?n:k;

    float *c = random_matrix(m,n);
    memset(c, 0, m*n*sizeof(float));

    float *c_local = (float*)malloc(m*n*sizeof(float));

    float *a_gpu = cuda_make_array(a, m*k);
    float *b_gpu = cuda_make_array(b, k*n);
    float *c_gpu = cuda_make_array(c, m*n);

    //memset(c_gpu, 0, m*n*sizeof(float));
    int i;
    //pm(m,k,b);
    //gemm_gpu(TA,TB,m,n,k,1,a_gpu,lda,b_gpu,ldb,1,c_gpu,n);
    gemm_gpu_dpcpp(TA,TB,m,n,k,1,a_gpu,lda,b_gpu,ldb,1,c_gpu,n);
    //printf("GPU\n");
    //pm(m, n, c_gpu);

    gemm_cpu(TA,TB,m,n,k,1,a,lda,b,ldb,1,c,n);
    //printf("\n\nCPU\n");
    //pm(m, n, c);
    cuda_pull_array(c_gpu, c_local, m*n);
    double sse = 0;
    for(i = 0; i < m*n; ++i) {
        //printf("%f %f\n", c[i], c_local[i]);
        sse += (c[i] - c_local[i]) * (c[i] - c_local[i]);
    }
    printf("Matrix Multiplication %dx%d * %dx%d, TA=%d, TB=%d: %g SSE\n",m,k,k,n, TA, TB, sse/(m*n));
    free(a);
    free(b);
    free(c);
    free(c_local);
    cuda_free(c_gpu);
    cuda_free(a_gpu);
    cuda_free(b_gpu);
}

extern "C" int test_gpu_blas()
{
   test_gpu_accuracy(1,0,2, 2, 3);
   test_gpu_accuracy(0,1,17,10,10);
   test_gpu_accuracy(1,1,17,10,10);
   test_gpu_accuracy(0,0,2, 2, 3);
   test_gpu_accuracy(0,0,100,576,75);


   test_gpu_accuracy(0,0,10,576,75);

   test_gpu_accuracy(0,0,17,10,10);
   test_gpu_accuracy(1,0,17,10,10);

   test_gpu_accuracy(0,1,17,10,10);
   test_gpu_accuracy(1,1,17,10,10);

   test_gpu_accuracy(0,0,1000,10,100);
   test_gpu_accuracy(1,0,1000,10,100);
   test_gpu_accuracy(0,1,1000,10,100);
   test_gpu_accuracy(1,1,1000,10,100);

   test_gpu_accuracy(0,0,10,10,10);

/*
   time_gpu(0,0,64,2916,363);
   time_gpu(0,0,64,2916,363);
   time_gpu(0,0,64,2916,363);
   time_gpu(0,0,192,729,1600);
   time_gpu(0,0,384,196,1728);
   time_gpu(0,0,256,196,3456);
   time_gpu(0,0,256,196,2304);
   time_gpu(0,0,128,4096,12544);
   time_gpu(0,0,128,4096,4096);

    time_gpu(0,0,64,75,12544);
    time_gpu(0,0,64,75,12544);
    time_gpu(0,0,64,75,12544);
    time_gpu(0,0,64,576,12544);
    time_gpu(0,0,256,2304,784);
    time_gpu(1,1,2304,256,784);
    time_gpu(0,0,512,4608,196);
    time_gpu(1,1,4608,512,196);
    time_gpu(0,0,32, 43264, 144);
    time_gpu(0,0,32, 43264, 144);
    time_gpu(0,0,32, 43264, 144);

    time_gpu(0,0,32, 82944, 144);
    time_gpu(0,0,32, 82944, 144);
    time_gpu(0,0,32, 82944, 144);

    time_gpu(0,0,128, 5184, 576);
    time_gpu(0,0,128, 5184, 576);
    time_gpu(0,0,128, 5184, 576);
*/

    time_gpu(0,0,16,230400,27);
    time_gpu(0,1,16,27,230400);

    time_gpu(0,0,16,230400,27);
    time_gpu(0,1,16,27,230400);

    time_gpu(1,0,16,230400,27);
    time_gpu(1,1,16,230400,27);

    //time_gpu(0,1,16,27,230400);
    //time_gpu(0,1,16,27,230400);

    //gemm_gpu(0,0,m,n,k,1,a,k,b,n,1,c,n);
    //gemm_gpu(0,1,m,n,k,1,a,k,b,k,1,c,n);
    return 0;
}
#endif

