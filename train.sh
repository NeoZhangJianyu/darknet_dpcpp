export SYCL_DEVICE_TYPE=CPU

./darknet detector train cfg/voc.data cfg/yolov3-voc.cfg darknet53.conv.74
