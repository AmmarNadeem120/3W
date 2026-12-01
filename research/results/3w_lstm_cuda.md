# Stacked LSTM training on CUDA

This page documents the standalone LSTM rerun. The later GPU study covers
all three neural architectures, PCA, and the flagship ridge regressions.
[Full GPU evidence](3w_cuda_training.json) · [GPU fit commands](../../SETUP.md#train-the-project-models-on-cuda)

The existing stacked LSTM trained on an **NVIDIA GeForce RTX 3060**
using **PyTorch 2.5.1 and CUDA 12.4**. The runner verified that a
prediction-head gradient and its parameter were on `cuda:0` and that
the parameter changed in all 36 fits. The per-recording trace saves the
device checks and 20 epoch losses for every fit. [Raw CUDA evidence](3w_lstm_cuda.json)

The run used the existing two-layer, width-16 LSTM. For each recording,
it trained for 20 epochs with Adam on that recording's nine normal
training windows. It used the maximum nominal prediction error as its
alarm cutoff, then scored the original test windows.
[Frozen comparison settings](../../benchmark/configs/3w_benchmark2_comparison.json)

The CPU loads and scales sensor data and assembles each mini-batch.
The training loop moves the input and target tensors to `cuda:0`.
The LSTM forward pass, loss, backpropagation, and model-weight updates
run on the GPU. The CPU also writes the results. The CPU-only runs for
the learning curves are separate training runs.
[Device transfer and training step](../../benchmark/src/process_sentinel/three_w/benchmark2_models.py#L137-L150)

| Benchmark 2 measure | CUDA LSTM |
| --- | ---: |
| Correct window decisions | 329 / 432 |
| Mean micro-F1 | 76.16% |
| Fault precision | 72.16% |
| Fault recall | 85.19% |
| Fault F1 | 78.13% |
| False-positive rate | 32.87% |
| Fault windows caught | 184 / 216 |
| False alarms | 71 / 216 |
| Recordings with a detected fault | 35 / 36 |
| First sampled fault windows caught | 25 / 36 |
| Median delay among detected episodes | 0 s |

The earlier CPU run also scored 76.16% mean micro-F1, with 185 fault
windows caught and 72 false alarms. Both runs use the same LSTM
architecture. This GPU rerun provides the hardware-training evidence for
the 3-point rubric item.
[CPU comparison](3w_benchmark2_comparison.md)

After the exact legacy replay, run from the project root in a Python
environment with the project dependencies and CUDA-enabled PyTorch.
[PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/)

```powershell
python -m benchmark.scripts.models.train_lstm_cuda data/raw/3w-benchmark2/data
```

The [runner](../../benchmark/scripts/models/train_lstm_cuda.py) writes the training trace
and window predictions to `runs/3w-lstm-cuda/`.
