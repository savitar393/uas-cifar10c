# Robust CIFAR-10-C Classifier (From Scratch)

Implementasi klasifikasi citra untuk challenge UAS ML CIFAR-10 dan CIFAR-10-C Severity 5.

## Cara menjalankan

Jalankan `report.ipynb` (mendukung Google Colab maupun Jupyter lokal), atau lewat CLI:

```bash
pip install -r requirements.txt

# Training (pilihan model: wrn28_10, wrn28_4, wrn40_2, cct7_3x2, cct7_3x1, vit_spt_lsa)
python -m src.train --model wrn28_4 --mode robust --data-dir ./data --save-dir ./checkpoints/cnn_robust --epochs 200

# Evaluasi single model atau weighted ensemble (opsional --tta)
python -m src.evaluate \
  --models wrn28_4:./checkpoints/cnn_robust/ema_last.pt:0.50 \
           vit_spt_lsa:./checkpoints/pure_vit/ema_last.pt:0.35 \
           cct7_3x2:./checkpoints/hybrid_cct/ema_last.pt:0.15 \
  --data-dir ./data --tta --out-json ./results/eval_ensemble_tta.json

# Membuat grafik evaluasi
python -m src.plot eval --input ./results/eval_ensemble_tta.json --out ./results/overall_evaluation.png
```

## Referensi

* [CIFAR-10-C](https://arxiv.org/abs/1903.12261) (Hendrycks & Dietterich, ICLR 2019)
* [AugMix](https://github.com/google-research/augmix) (Hendrycks et al., ICLR 2020)
* [APR](https://github.com/iCGY96/APR) (Chen et al., ICCV 2021)
* [PatchGaussian](https://arxiv.org/abs/1906.02611) (Lopes et al., 2019)
* [WideResNet](https://arxiv.org/abs/1605.07146) (Zagoruyko & Komodakis, BMVC 2016)
* [Compact Transformers (CCT)](https://github.com/SHI-Labs/Compact-Transformers) (Hassani et al., 2021)
* [SPT & LSA ViT](https://github.com/aanna0701/SPT_LSA_ViT) (Lee et al., 2021)
* [RobustBench](https://github.com/RobustBench/robustbench) (Croce et al., NeurIPS 2021)
