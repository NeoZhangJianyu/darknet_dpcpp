export IGC_EnableDPEmulation=1
export OverideDefaultFP64Settings=1
export SYCL_DEVICE_TYPE=GPU
./darknet detector train cfg/voc.data cfg/yolov3-tiny.cfg darknet53.conv.74
