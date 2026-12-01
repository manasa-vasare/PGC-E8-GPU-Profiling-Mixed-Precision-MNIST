# GPU Profiling and Mixed Precision Training (FP32 vs AMP) on MNIST

## 1. Overview

This experiment evaluates the performance of **Full Precision (FP32)** and **Automatic Mixed Precision (AMP)** training using PyTorch on an NVIDIA GPU.

The objective is to study how mixed precision affects:
- Training execution time
- GPU memory consumption
- Model accuracy
- Performance across different batch sizes
- GPU utilization

The MNIST handwritten digit dataset is used to train and evaluate a neural network under both precision modes.

## 2. Objectives

- Implement a neural network training pipeline using PyTorch.
- Establish a baseline using FP32 precision.
- Implement mixed precision training using `torch.amp.autocast` and `GradScaler`.
- Compare execution time and GPU memory consumption.
- Evaluate performance across different batch sizes.
- Analyze the trade-off between computational performance and model accuracy.

## 3. Hardware and Software Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 4500 Ada Generation |
| GPU Architecture | Ada Lovelace |
| Compute Capability | 8.9 |
| Tensor Cores | Supported |
| Framework | PyTorch |
| PyTorch Version | 2.14.1+cu126 |
| CUDA Runtime | 12.6 |
| Dataset | MNIST |
| Programming Language | Python |

## 4. Dataset

The MNIST dataset contains grayscale handwritten digit images representing digits from 0 to 9.

| Dataset | Number of Images |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |
| Image Dimensions | 28 × 28 |
| Number of Classes | 10 |

Images are converted into tensors and normalized before being passed to the neural network.

## 5. Implementation

### FP32 Training

The baseline model performs training using standard 32-bit floating-point precision.

- All model computations use FP32.
- The baseline is used to evaluate conventional GPU training performance.
- Training is conducted for five epochs.

### Automatic Mixed Precision (AMP)

AMP allows selected operations to use lower precision, such as FP16, while maintaining numerical stability for other operations.

The implementation uses:

- `torch.amp.autocast`
- `torch.amp.GradScaler`

AMP can take advantage of GPU Tensor Cores to accelerate supported computations and reduce memory requirements.

### Training Configuration

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Epochs | 5 |
| Baseline Batch Size | 128 |
| Optimizer | Adam |
| Loss Function | Cross Entropy |
| FP32 Precision | Float32 |
| AMP Precision | Mixed precision with FP16 autocast |
| Hardware | NVIDIA RTX 4500 Ada |

## 6. Baseline Results

### FP32 Baseline

| Metric | Result |
|---|---:|
| Batch Size | 128 |
| Average Epoch Time (excluding first epoch) | 1.0358 seconds |
| Total Training Time | 6.4852 seconds |
| Test Accuracy | 98.56% |
| Peak GPU Memory | 1652.15 MB |

### AMP Baseline

| Metric | Result |
|---|---:|
| Batch Size | 128 |
| Average Epoch Time (excluding first epoch) | 0.9784 seconds |
| Total Training Time | 16.708 seconds |
| Test Accuracy | 98.66% |
| Peak GPU Memory | 703.15 MB |

The average epoch time excludes the first epoch to reduce the influence of initialization and warm-up overhead.

The total time includes initialization and other overheads and should not be used alone to compare steady-state training performance.

## 7. Batch Size Performance Analysis

The experiment was repeated with batch sizes of 32, 64, 128, 256, 512, 1024, and 2048.

The following table presents the latest recorded results for each batch size.

| Batch Size | FP32 Time (s/epoch) | AMP Time (s/epoch) | FP32 Memory (MB) | AMP Memory (MB) | FP32 Accuracy | AMP Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.1378 | 6.4252 | 1651.57 | 702.68 | 99.12% | 99.05% |
| 64 | 2.1616 | 2.0011 | 680.03 | 438.40 | 98.19% | 98.88% |
| 128 | 1.0541 | 1.1217 | 857.16 | 354.30 | 98.73% | 98.33% |
| 256 | 1.2229 | 0.7321 | 1211.85 | 618.89 | 98.36% | 98.51% |
| 512 | 1.3840 | 0.7463 | 1922.24 | 602.00 | 98.48% | 98.13% |
| 1024 | 1.4887 | 0.8083 | 3342.01 | 1335.91 | 97.13% | 97.38% |
| 2048 | 1.4634 | 0.8411 | 6177.55 | 2293.19 | 95.20% | 95.80% |

*Time represents average epoch time excluding the first epoch. Memory represents recorded peak GPU memory. Accuracy may vary between runs.*

## 8. Performance Comparison

### Training Speed

AMP provided better steady-state training performance at several larger batch sizes.

| Batch Size | Speedup with AMP |
|---:|---:|
| 32 | 0.49× |
| 64 | 1.08× |
| 128 | 0.94× |
| 256 | 1.67× |
| 512 | 1.85× |
| 1024 | 1.84× |
| 2048 | 1.74× |

Speedup is calculated as:

`FP32 average epoch time / AMP average epoch time`

At batch size 512, AMP achieved approximately **1.85× speedup** compared with FP32.

### GPU Memory Consumption

AMP consistently reduced recorded GPU memory consumption.

At batch size 512:

- FP32 memory: 1922.24 MB
- AMP memory: 602.00 MB
- Memory reduction: approximately 68.7%

At batch size 2048:

- FP32 memory: 6177.55 MB
- AMP memory: 2293.19 MB
- Memory reduction: approximately 62.9%

Memory reduction is calculated as:

`((FP32 memory - AMP memory) / FP32 memory) × 100`

### Accuracy

Both precision modes maintained competitive accuracy across the tested batch sizes.

The results demonstrate that mixed precision can improve performance while maintaining reasonable model accuracy. Accuracy decreases at very large batch sizes in these experiments, which can be influenced by optimization behavior and training configuration.

## 9. GPU Utilization

GPU utilization was monitored using NVIDIA System Management Interface (`nvidia-smi`) during training.

Observed snapshots:

| Training Mode | GPU Utilization |
|---|---:|
| FP32 | Approximately 99% |
| AMP | Approximately 43% |

GPU utilization is a time-dependent measurement and can vary with batch size, workload, monitoring interval, and system activity. These screenshots represent observed utilization during particular training runs rather than a universal utilization value.

## 10. Results Visualization

The generated comparison graph visualizes training time and peak GPU memory consumption for FP32 and AMP across the tested batch sizes.

![FP32 vs AMP Comparison](comparison.png)

## 11. Experimental Observations

1. AMP reduced GPU memory consumption for every tested batch size.
2. AMP provided the most noticeable speed improvement at larger batch sizes.
3. Performance was not uniformly faster with AMP for every batch size.
4. The workload, batch size, initialization overhead, and GPU utilization influence measured performance.
5. Mixed precision maintained comparable test accuracy to FP32 for the tested configurations.
6. Larger batch sizes increased memory requirements for both modes.
7. The experiment demonstrates the benefits of Tensor Core-compatible mixed precision on a modern NVIDIA GPU.

## 12. Conclusion

The experiment successfully implemented and evaluated FP32 and Automatic Mixed Precision training using PyTorch and the MNIST dataset on an NVIDIA RTX 4500 Ada GPU.

The results show that AMP can substantially reduce GPU memory consumption and improve training speed under suitable workload conditions. The largest measured speedup in the batch-size sweep was approximately 1.85× at batch size 512, while memory savings reached approximately 68.7% at the same batch size.

Mixed precision is therefore an effective optimization technique for deep learning workloads, particularly when GPU memory efficiency and computational throughput are important.

## 13. Project Structure

```text
PGC-E8-GPU-Profiling-Mixed-Precision-MNIST/
│
├── lab_common.py
├── step0_check.py
├── step2_fp32.py
├── step3_amp.py
├── step3_see_autocast.py
├── step4_batch_sweep.py
├── step5_compare.py
├── results.csv
├── comparison.png
├── screenshots/
│   ├── 01_GPU_Info.png
│   ├── 02_MNIST_Dataset.png
│   ├── 03_FP32_Baseline.png
│   ├── 04_Autocast_FP16.png
│   ├── 05_AMP_Baseline.png
│   ├── 06_FP32_GPU_Utilization.png
│   ├── 07_AMP_GPU_Utilization.png
│   ├── 08_Batch_Sweep.png
│   └── 09_Comparison_Graph.png
│
└── .gitignore
```

## 14. Execution

Install the required Python packages:

```bash
pip install torch torchvision matplotlib
```

Run the experiment scripts from the project directory:

```bash
python step0_check.py
python step2_fp32.py
python step3_see_autocast.py
python step3_amp.py
python step4_batch_sweep.py
python step5_compare.py
```

The scripts generate training measurements, GPU memory statistics, result files, and visual comparisons.

---

**Experiment:** GPU Profiling and Mixed Precision Training  
**Framework:** PyTorch  
**Dataset:** MNIST  
**GPU:** NVIDIA RTX 4500 Ada Generation
