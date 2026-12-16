# HBM and NVLink contention on DGX-H100

This experiment measures how much bandwidth a local GPU memory kernel and
bidirectional peer copies lose when they run together. It reproduces **Figure 3**
in [GPUWeaver, Section 3.1 (APSys 2026)](https://doi.org/10.1145/3838177.3841731)
and the results on [slides 4–5](https://huangyibo.github.io/files/APSys2026_GPUWeaver_slides.pdf#page=4).

![Figure 3. HBM and NVLink bandwidth loss by buffer size](reference/figure3.png)

Rows vary the local HBM buffer and columns vary the NVLink buffer **per
direction**. For example, with both buffers set to 1 GiB, HBM bandwidth fell
from 2884.82 to 2267.40 GB/s (21.40% loss). Bidirectional NVLink bandwidth
fell from 787.57 to 734.58 GB/s (6.73% loss).

## Redraw the figure without GPUs

From the repository root, run the following commands with Python 3 and Make.
The plotting versions below match the reference image.

```sh
cd llm_problem_analysis/hbm_nvlink_contention
python3 -m pip install numpy==2.2.2 matplotlib==3.10.0
make plot
```

This reads the [original measurements](reference/exp3_contention.csv) and
writes `results/figure3_reference.png`. The CSV contains the 36 bidirectional
rows used for the paper, selected from a larger sweep. Each axis covers 128,
256, 512, 1024, 2048 and 4096 MiB. The figure retains the paper's GB labels
for sizes in units of 2³⁰ bytes. Bandwidth uses decimal GB/s.

## Collect new measurements

The original setup used two H100 SXM 80 GB GPUs on a DGX-H100 with NV18
connectivity and CUDA 12.8.1. From this directory, select two GPUs connected
by NVLink (`NV#` in the topology matrix) with peer access in both directions.
The example uses GPUs 0 and 1. The default build targets `sm_90`.

```sh
nvidia-smi topo -m
CUDA_VISIBLE_DEVICES=0,1 make run
```

This compiles [the CUDA benchmark](exp3_contention.cu), runs only the
published grid and writes `results/exp3_contention.csv` and
`results/figure3.png`. Repeated runs replace these outputs. The files under
`reference/` stay unchanged. New timings can vary with clocks, topology and
other GPU activity.

## How to read the measurements

- GPU 0 runs a contiguous `float4` read-modify-write kernel with 132 blocks of
  1024 threads. Effective HBM traffic counts one read and one write per element.
- Two copy streams issue `cudaMemcpyPeerAsync` in opposite directions. The
  original benchmark reuses each GPU's peer buffer for both sending and
  receiving. It generates traffic only and does not check the copied payload.
  Aggregate NVLink bandwidth counts twice the per-direction size divided by
  the longer of the two measured copy times.
- The benchmark measures each isolated baseline once per size and reuses it
  across its row or column. It then times the three streams concurrently for
  each size pair. Each measurement uses 5 warm-up iterations and 20 timed
  iterations with CUDA events.
- For each resource, loss is `100 × (1 − concurrent bandwidth / isolated bandwidth)`.
  The CSV stores bandwidths and losses rounded independently to two decimals.
  [The plotting script](plot.py) checks the grid and the loss calculation,
  then rounds the stored loss percentages to whole numbers for the annotations.
