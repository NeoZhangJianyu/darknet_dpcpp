#include <CL/sycl.hpp>

using namespace cl::sycl;

#ifdef INIT_DEV
    device dev_s;
#else
    extern device dev_s;
#endif
