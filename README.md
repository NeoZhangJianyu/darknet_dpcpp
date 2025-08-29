# Darknet based on oneAPI

![Darknet Logo](http://pjreddie.com/media/files/darknet-black-small.png)
  
# Darknet
Darknet is an open source neural network framework written in C and CUDA. It is fast, easy to install, and supports CPU and GPU computation.

# Goal
This project is aimed to migrate the [Darknet](https://github.com/pjreddie/darknet) to DPC++ by Intel(R) oneAPI Toolkit.

Make the Darknet run on Intel CPU or GPU controlled by envrionment varible.

# Migration

The migration work is finished based on [oneAPI Golden Release](https://www.oneapi.com/). 

The Darknet based on oneAPI could be built with successfully.

The migration includes two steps:

1. Draft DPC++ code to replace CUDA code.

This 95% work is done by [Intel(R) DPC++ Compatibility Tool (DPCT)](https://software.intel.com/content/www/us/en/develop/articles/intel-oneapi-toolkit-release-notes.html#inpage-nav-undefined-undefined-3) automatically. The DPCT also uses oneMKL gemm() to replace the cuBLAS gemm(). 

The left 5% work is to change the Makefile and file struture to adapt the build system.

2. Migrate the C code to C++ code.

The original Darknet is based on pure C code. There are some variables to be named by the key words of C++ (like **class**, **new**), and some gramma is not supported by C++.

DPC++ program is also a C++ program. So we must fix above issue to make the code to be compiled by DPC++.


## Progress

| oneAPI Release|  Hardware     | Model  | Action | Status |
| ------------- |:-------------:| -----:| -----:| -----:|
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) i7-7567U | YOLOv3-tiny | Infer | Done |
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) Xeon(R) Gold 6252 | YOLOv3-tiny | Infer| Done |
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) Gen9 GPU (integrated in i7-7567U) | YOLOv3-tiny | Infer | Done |
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) DG1 GPU | YOLOv3-tiny | Infer| Done |
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) Iris(R) Xe Graphics (integrated in i7-1185G7E) | YOLOv3-tiny | Infer| Done |
| [Intel(R) oneAPI Golden Release 2021.1.1](https://www.oneapi.com/)| Intel(R) Gen9 GPU  (integrated in i7-7567U)| YOLOv3-tiny | Training| Done |


## Build

### Prepare

#### GPU Driver

Please refer to the [Installatin Guide of Intel GPU](driver.md)

#### Intel(R) oneAPI Base Toolkit

Please install [Intel(R) oneAPI Base Toolkit 2021.1.1](https://software.intel.com/content/www/us/en/develop/articles/intel-oneapi-toolkit-release-notes.html) as the guide.

#### Enable oneAPI Environment

```
source /opt/intel/oneapi/setvars.sh
```

Note, we assumes the oneAPI installed folder is `/opt/intel/oneapi`

### Building
```
git clone https://gitlab.devtools.intel.com/mlov/ml-tce-group/team-deep-learning/darknet_dpcpp.git
cd darknet_dpcpp
make -j
```

### Check
There is a binary file `darknet` to be created in current folder.
```
ls darknet
```

## Test

### Download model
```
wget https://pjreddie.com/media/files/yolov3-tiny.weights
```

### Run test

#### Enable oneAPI Environment

```
source /opt/intel/oneapi/setvars.sh
```
Note, we assumes the oneAPI installed folder is `/opt/intel/oneapi`

#### Test with Intel Gen9 GPU.

Darknet based on oneAPI will choose available GPU as default device.

You could force it to choose GPU by:
```
export SYCL_DEVICE_TYPE=GPU
```

Run CMD to infer:
```
./darknet detect cfg/yolov3-tiny.cfg yolov3-tiny.weights data/dog.jpg -i 0


Platform: Intel(R) OpenCL HD Graphics
  Device: Intel(R) Graphics [0x5927]
Max work group size 256
Platform: Intel(R) Level-Zero
  Device: Intel(R) Graphics [0x5927]
Max work group size 256
Platform: SYCL host platform
  Device: SYCL host device
Max work group size 1

Current device: Intel(R) Graphics [0x5927]
 Max work group size 256
layer     filters    size              input                output
    0 conv     16  3 x 3 / 1   416 x 416 x   3   ->   416 x 416 x  16  0.150 BFLOPs
    1 max          2 x 2 / 2   416 x 416 x  16   ->   208 x 208 x  16
    2 conv     32  3 x 3 / 1   208 x 208 x  16   ->   208 x 208 x  32  0.399 BFLOPs
    3 max          2 x 2 / 2   208 x 208 x  32   ->   104 x 104 x  32
    4 conv     64  3 x 3 / 1   104 x 104 x  32   ->   104 x 104 x  64  0.399 BFLOPs
    5 max          2 x 2 / 2   104 x 104 x  64   ->    52 x  52 x  64
    6 conv    128  3 x 3 / 1    52 x  52 x  64   ->    52 x  52 x 128  0.399 BFLOPs
    7 max          2 x 2 / 2    52 x  52 x 128   ->    26 x  26 x 128
    8 conv    256  3 x 3 / 1    26 x  26 x 128   ->    26 x  26 x 256  0.399 BFLOPs
    9 max          2 x 2 / 2    26 x  26 x 256   ->    13 x  13 x 256
   10 conv    512  3 x 3 / 1    13 x  13 x 256   ->    13 x  13 x 512  0.399 BFLOPs
   11 max          2 x 2 / 1    13 x  13 x 512   ->    13 x  13 x 512
   12 conv   1024  3 x 3 / 1    13 x  13 x 512   ->    13 x  13 x1024  1.595 BFLOPs
   13 conv    256  1 x 1 / 1    13 x  13 x1024   ->    13 x  13 x 256  0.089 BFLOPs
   14 conv    512  3 x 3 / 1    13 x  13 x 256   ->    13 x  13 x 512  0.399 BFLOPs
   15 conv    255  1 x 1 / 1    13 x  13 x 512   ->    13 x  13 x 255  0.044 BFLOPs
   16 yolo
   17 route  13
   18 conv    128  1 x 1 / 1    13 x  13 x 256   ->    13 x  13 x 128  0.011 BFLOPs
   19 upsample            2x    13 x  13 x 128   ->    26 x  26 x 128
   20 route  19 8
   21 conv    256  3 x 3 / 1    26 x  26 x 384   ->    26 x  26 x 256  1.196 BFLOPs
   22 conv    255  1 x 1 / 1    26 x  26 x 256   ->    26 x  26 x 255  0.088 BFLOPs
   23 yolo
Loading weights from yolov3-tiny.weights...Done!
data/dog.jpg: Predicted in 0.522614 seconds.
dog: 57%
car: 52%
truck: 56%
car: 62%
bicycle: 59%

```

#### Test with Intel DG1 GPU.

DG1 doesn't support **double** type data. You would meet error log, like:

```
error: double type is not supported on this platform
error: backend compiler failed build.
```

Run following cmd to fix it:

```
export IGC_EnableDPEmulation=1
export OverideDefaultFP64Settings=1 
```

#### Test with Intel CPU.

Darknet based on oneAPI will choose available GPU as default device.

You could force it to choose CPU by:
```
export SYCL_DEVICE_TYPE=CPU
```

Run CMD to infer:
```
./darknet detect cfg/yolov3-tiny.cfg yolov3-tiny.weights data/dog.jpg -i 0


Platform: Intel(R) OpenCL
  Device: Intel(R) Core(TM) i7-7567U CPU @ 3.50GHz
Max work group size 8192
Platform: SYCL host platform
  Device: SYCL host device
Max work group size 1

Current device: Intel(R) Core(TM) i7-7567U CPU @ 3.50GHz
 Max work group size 8192
layer     filters    size              input                output
    0 conv     16  3 x 3 / 1   416 x 416 x   3   ->   416 x 416 x  16  0.150 BFLOPs
    1 max          2 x 2 / 2   416 x 416 x  16   ->   208 x 208 x  16
    2 conv     32  3 x 3 / 1   208 x 208 x  16   ->   208 x 208 x  32  0.399 BFLOPs
    3 max          2 x 2 / 2   208 x 208 x  32   ->   104 x 104 x  32
    4 conv     64  3 x 3 / 1   104 x 104 x  32   ->   104 x 104 x  64  0.399 BFLOPs
    5 max          2 x 2 / 2   104 x 104 x  64   ->    52 x  52 x  64
    6 conv    128  3 x 3 / 1    52 x  52 x  64   ->    52 x  52 x 128  0.399 BFLOPs
    7 max          2 x 2 / 2    52 x  52 x 128   ->    26 x  26 x 128
    8 conv    256  3 x 3 / 1    26 x  26 x 128   ->    26 x  26 x 256  0.399 BFLOPs
    9 max          2 x 2 / 2    26 x  26 x 256   ->    13 x  13 x 256
   10 conv    512  3 x 3 / 1    13 x  13 x 256   ->    13 x  13 x 512  0.399 BFLOPs
   11 max          2 x 2 / 1    13 x  13 x 512   ->    13 x  13 x 512
   12 conv   1024  3 x 3 / 1    13 x  13 x 512   ->    13 x  13 x1024  1.595 BFLOPs
   13 conv    256  1 x 1 / 1    13 x  13 x1024   ->    13 x  13 x 256  0.089 BFLOPs
   14 conv    512  3 x 3 / 1    13 x  13 x 256   ->    13 x  13 x 512  0.399 BFLOPs
   15 conv    255  1 x 1 / 1    13 x  13 x 512   ->    13 x  13 x 255  0.044 BFLOPs
   16 yolo
   17 route  13
   18 conv    128  1 x 1 / 1    13 x  13 x 256   ->    13 x  13 x 128  0.011 BFLOPs
   19 upsample            2x    13 x  13 x 128   ->    26 x  26 x 128
   20 route  19 8
   21 conv    256  3 x 3 / 1    26 x  26 x 384   ->    26 x  26 x 256  1.196 BFLOPs
   22 conv    255  1 x 1 / 1    26 x  26 x 256   ->    26 x  26 x 255  0.088 BFLOPs
   23 yolo
Loading weights from yolov3-tiny.weights...Done!
data/dog.jpg: Predicted in 0.469012 seconds.
dog: 57%
car: 52%
truck: 56%
car: 62%
bicycle: 59%

```
# darknet_dpcpp
