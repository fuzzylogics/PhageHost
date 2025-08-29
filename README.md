# PhageHost

An ensemble pipeline for large-scale phage tail fiber discovery and accurate K. pneumoniae host prediction using protein language models

## Overview

This repository contains the implementation script of HostBuster, a phage-host interaction prediction tool using protein language models and machine learning; and a evaluation script for TailSeek, that visualize the prediction performence of large-scale phage tail fiber discovery tool TailSeek.

## Files

- `HostBuster.ipynb` - Main analysis notebook for phage-host interactions
- `TailSeek.ipynb` - Tail fiber protein identification model evaluation
- `plm/` - Protein language model utilities and ESM integration
- `data/` - Experimental data and annotation data and other reference files
- `predictions/` - Model predictions and results

## Installation

```bash
git clone https://github.com/fuzzylogics/PhageHost.git
cd PhageHost
pip install -r requirements.txt
```
