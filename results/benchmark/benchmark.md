| variant | device | precision | size_mb | fps_end_to_end | latency_ms_mean | latency_ms_p95 | inference_ms | map50 | map50_95 |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 (baseline) | Tesla T4 | FP32 | 5.51 | 83.7 | 11.94 | 16.37 | 9.69 | 0.7133 | 0.4977 |
| PyTorch FP16 | Tesla T4 | FP16 | 5.51 | 56.1 | 17.82 | 16.63 | 15.35 | 0.7133 | 0.4977 |
| Pruned 30% FP32 | Tesla T4 | FP32 | 5.53 | 97.6 | 10.24 | 11.6 | 8.1 | 0.6993 | 0.4896 |
| TensorRT FP16 | Tesla T4 | FP16 | 57.04 | 245.6 | 4.07 | 4.81 | 1.63 | 0.7121 | 0.4941 |
| PyTorch FP32 (baseline) | Intel(R) Xeon(R) CPU @ 2.00GHz | FP32 | 5.51 | 16.1 | 62.08 | 70.72 | 59.21 | 0.7133 | 0.4977 |
| Pruned 30% FP32 | Intel(R) Xeon(R) CPU @ 2.00GHz | FP32 | 5.53 | 16.5 | 60.52 | 65.57 | 58.0 | 0.6993 | 0.4896 |
| ONNX Runtime FP32 | Intel(R) Xeon(R) CPU @ 2.00GHz | FP32 | 10.67 | 16.9 | 59.22 | 62.02 | 56.02 | 0.7134 | 0.4961 |
| ONNX Runtime INT8 (static PTQ) | Intel(R) Xeon(R) CPU @ 2.00GHz | INT8 | 3.18 | 12.8 | 78.16 | 81.43 | 74.24 | 0.7075 | 0.4877 |
