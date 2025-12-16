# PhageHost

An ensemble pipeline for large-scale phage tail fiber discovery and accurate phage -- K. pneumoniae host prediction using protein language models

## Overview

This repository contains the implementation script of HostBuster, a phage-host interaction prediction tool using protein language models and machine learning; and an inference script for TailSeek, that visualize the prediction performence of large-scale phage tail fiber discovery tool TailSeek.

## Model and Data
To run PhageHost locally, please download our model checkpoints and data from https://nmdc.cn/phage/download

## Files

- `PH_inference.ipynb` - Main analysis notebook for phage-host interactions
- `TailSeek.py` - Tail fiber protein identification
- `tailseek/` - Protein language model utilities and ESM integration
- `data/` - Experimental data and annotation data and other reference files
- `predictions/` - Model predictions and results

## Installation

```bash
git clone https://github.com/fuzzylogics/PhageHost.git
cd PhageHost
pip install -r requirements.txt
```
