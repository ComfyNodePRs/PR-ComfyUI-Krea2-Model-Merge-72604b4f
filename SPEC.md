# Krea2 Model Merge 仕様 v0.2.0

## 目的

ComfyUI標準`Load Diffusion Model`の`MODEL`出力を直接接続し、Krea 2モデルを単一ratioでマージする。専用ローダー・独自型は使用しない。

## 構成

1. `Krea2 Model Merge Simple`
2. `Krea2 Model Save`

## Merge

入力：`MODEL / MODEL / ratio`

出力：`MODEL`

- model1をclone
- model2の実在するdiffusion_modelパラメータを取得
- 量子化補助仮想キーを除外
- `add_patches(..., 1-ratio, ratio)`で遅延登録
- model2に既存LoRA等のpatchがある場合もネストしたpatchとして維持

除外キー：

- `weight_scale`
- `weight_scale_2`
- `input_scale`
- `pre_quant_scale`
- `comfy_quant`
- `scaled_fp8`

## Save

入力：`MODEL / filename_prefix / save_dtype`

保存形式：

- BF16
- FP16
- FP32
- FP8 scaled E4M3FN

保存先：`models/diffusion_models`

保存はテンソル単位のストリーミング処理。量子化補助キーは元データを流用せず、マージ後の実重量から再生成する。
