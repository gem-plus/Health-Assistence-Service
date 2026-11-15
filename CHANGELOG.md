# Changelog (lesion-model-service)

Model, preprocessing, and evaluation history. Newest entries on top.
See AGENTS.md for what requires an entry.

## [Unreleased]

## Baseline ResNet18 (7-class, HAM10000)
- Date: <fill in>
- Architecture: ResNet18, ImageNet-pretrained, final layer replaced (7 classes)
- Training: Colab T4, class-weighted cross-entropy, Adam lr=1e-4, 15 epochs
- Test set: 1,503 images (stratified 70/15/15 split, seed 42)
- Overall accuracy: ~85.7%
- Recall: akiec 73.5%, bcc 85.7%, bkl 74.5%, df 76.5%, mel 71.3%, nv 90.5%, vasc 95.5%
- Macro ROC-AUC: <fill in from eval_summary.json>
- Export: model.onnx (opset 17); PyTorch vs ONNX max output diff 4.5e-06,
  identical predictions on random-tensor check
- Notes: melanoma recall is the weakest high-risk metric