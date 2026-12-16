# HMRA

Official implementation of **“LLM-based Hierarchical Multi-modal Representation and Alignment for Few-Shot Action Recognition.”**

HMRA uses LLM-generated entity and sub-action descriptions to guide spatial and temporal representation learning for few-shot action recognition.

## Overview

![teaser](grad_cam/model.png)

Built on a frozen CLIP visual backbone, HMRA includes three modules:

- **Entity-Aware Spatial Adapter (ESA):** incorporates entity semantics to emphasize action-relevant regions.
- **Sub-Action-Aware Motion Encoder (SME):** captures frame-level motion and introduces sub-action guidance.
- **Spatio-Temporal XField Modeling (SXM):** models structured relationships between textual action stages and entities and visual temporal and spatial features.

## Requirements

- Python [version]
- PyTorch [version]
- CUDA [version]

Install dependencies:

    pip install -r requirements.txt

## Data Preparation

HMRA is evaluated on UCF101, HMDB51, Kinetics, and Something-Something V2.

Download the following datasets from their original source and put them into [data](./data/) folder.

- [SSv2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) (which is the original dataset of both the SSv2-full and SSv2-small datasets)
- [Kinetics-400](https://github.com/Showmax/kinetics-downloader) (which is the original dataset of the Kinetics-100 dataset)
- [HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/#Downloads)
- [UCF101](https://www.crcv.ucf.edu/data/UCF101.php)

## Training and Evaluation

Training:

    pyton runs/run.py --cfg [config_file]


## Acknowledgments

This project builds on [CLIP-FSAR](https://github.com/alibaba-mmai-research/CLIP-FSAR) and related few-shot action recognition research. Please also acknowledge the upstream repositories used in this implementation.

