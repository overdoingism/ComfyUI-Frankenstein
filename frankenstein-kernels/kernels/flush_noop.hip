// flush_noop.hip - 空 kernel：hip.flush() 記錄 event 之後接著發一個，讓之後的 SDMA 複製照常等前面的 kernel
// 本檔由 Claude（AI）撰寫，2026-12-04。原因見 frankenstein_core/hip.py 的 flush()。
#include <hip/hip_runtime.h>

extern "C" __global__ void fk_noop() {}
