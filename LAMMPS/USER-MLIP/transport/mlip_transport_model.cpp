// Compile the shared reader once, including in a source-only installation.
#if __has_include("mlip_transport_runtime/mlip-core/mlip.cpp")
#include "mlip_transport_runtime/mlip-core/mlip.cpp"
#else
#include "../../../runtime/mtp/mlip.cpp"
#endif
