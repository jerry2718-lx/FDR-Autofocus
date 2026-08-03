# FDR-Autofocus

Official implementation of "Fast Autofocus Based on Dual-Image with Frequency-Domain Defocus Representation".

## Highlights
- Dual-image input eliminates defocus direction ambiguity
- Explicit frequency-domain feature (FDR) from radial power spectrum ratio
- Only 2 frames + 1 forward pass; 93.8% success rate on multi-material industrial dataset
- Validation MAE 1.60 fv, 33.6% lower than the dual-image baseline without FDR

## Installation
```bash
conda create -n fdr python=3.10 -y
conda activate fdr
pip install -r requirements.txt
```
## Training
Full method (with FDR):
```bash
python train.py --use_fdr --exp_name full_method
```
Ablation: without FDR
```bash
python train.py --exp_name no_fdr
```
Ablation: without interaction features
```bash
python train.py --use_fdr --no_diff --exp_name no_interaction
```
Different backbones:
```bash
python train.py --use_fdr --backbone convnext_tiny --exp_name convnext
python train.py --use_fdr --backbone efficientnet_b0 --exp_name effb0
```

## Evaluation
```bash
python eval_from_defocus.py
```
Compares the proposed method with Tenengrad / Brenner / Laplacian hill-climbing baselines.

## Pretrained Weights
Download `best.pth` from [link] and put it in `checkpoints/full_method/`.

## Hardware
- Camera: C314 (4000×3000, 1.85 μm)
- Lens: FA2516A
- 1 fv = 40 μm (motor step)
- Training: Intel i5-12490F + RTX 3060 12GB


## License
MIT
