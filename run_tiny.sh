#export IGC_EnableDPEmulation=1
#export OverideDefaultFP64Settings=1
export SYCL_DEVICE_TYPE=GPU
./darknet detect cfg/yolov3-tiny.cfg yolov3-tiny.weights data/dog.jpg -i 0
