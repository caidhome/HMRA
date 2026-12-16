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

Download the datasets from their official sources, follow the preprocessing and class splits described in the paper, and configure the dataset paths in [configuration file].

Prepare the CLIP checkpoint and precomputed entity/sub-action text features as described in [preparation instructions].

## Training and Evaluation

Training:

    [training command]

Evaluation:

    [evaluation command]

## Results

Accuracy (%) under the 5-way 1-shot setting:

| Dataset | Accuracy |
|---------|----------|
| UCF101 | 98.8 |
| HMDB51 | 86.5 |
| Kinetics | 94.9 |
| SSv2-Small | 67.4 |
| SSv2-Full | 76.1 |

## Citation

If you find this work useful, please cite our paper.

[Add the BibTeX entry when publication or preprint information is available.]

## Acknowledgments

This project builds on CLIP and related few-shot action recognition research. Please also acknowledge the upstream repositories used in this implementation.

## License

[Specify the repository license and any applicable third-party restrictions.]
