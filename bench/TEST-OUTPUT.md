============================= test session starts ==============================
collecting ... collected 6 items

registered/cpu/arm64/test_gemm_int8.py::TestConvertWeightPackedI8mm::test_exact_bytes_2d PASSED [ 16%]
registered/cpu/arm64/test_gemm_int8.py::TestConvertWeightPackedI8mm::test_exact_bytes_3d_moe PASSED [ 33%]
registered/cpu/arm64/test_gemm_int8.py::TestConvertWeightPackedI8mm::test_rejects_bad_k PASSED [ 50%]
registered/cpu/arm64/test_gemm_int8.py::TestConvertWeightPackedI8mm::test_rejects_bad_oc PASSED [ 66%]
registered/cpu/arm64/test_gemm_int8.py::TestInt8GemmPackedB::test_packed_vs_raw 
registered/cpu/arm64/test_gemm_int8.py::TestInt8GemmPackedB::test_packed_vs_raw PASSED [ 83%]
registered/cpu/arm64/test_moe.py::TestFusedExpertsInt8::test_int8_moe 
registered/cpu/arm64/test_moe.py::TestFusedExpertsInt8::test_int8_moe PASSED [100%]

==================== 6 passed, 78 subtests passed in 14.59s ====================
