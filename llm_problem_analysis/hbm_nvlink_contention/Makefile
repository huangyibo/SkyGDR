NVCC ?= nvcc
PYTHON ?= python3
NVCCFLAGS ?= -O3 -gencode=arch=compute_90,code=sm_90

.PHONY: all plot run
all: exp3_contention

exp3_contention: exp3_contention.cu common_utils.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

plot:
	$(PYTHON) plot.py reference/exp3_contention.csv results/figure3_reference.png

run: exp3_contention
	mkdir -p results
	./exp3_contention
	$(PYTHON) plot.py results/exp3_contention.csv results/figure3.png
