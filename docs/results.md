# Results

Every number here is read from `experiments/results/holdout/test_summary.csv` and `experiments/results/lora/test_summary.csv`. All models share one train, validation and test split (`experiments/splits/holdout_split.csv`). Test macro F1 comes with a 95% interval from a paired bootstrap over the 391 test games (2,000 resamples). Val macro F1 belongs to the chosen config.

## All Models

| Family | Model | Training data | Val macro F1 | Test accuracy | Test macro F1 [95%] | F1 anak | F1 remaja | F1 dewasa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Classical | dummy_most_frequent | none | 0.216 | 0.479 | 0.216 [0.198, 0.233] | 0.648 | 0.000 | 0.000 |
| Classical | dummy_stratified | none | 0.304 | 0.425 | 0.332 [0.305, 0.361] | 0.468 | 0.441 | 0.088 |
| Classical | linear_svc | none | 0.558 | 0.644 | 0.519 [0.483, 0.559] | 0.713 | 0.660 | 0.185 |
| Classical | linear_svc | aug | 0.541 | 0.626 | 0.517 [0.477, 0.558] | 0.709 | 0.641 | 0.201 |
| Classical | svc_rbf | none | 0.532 | 0.619 | 0.507 [0.469, 0.545] | 0.727 | 0.605 | 0.188 |
| Classical | svc_rbf | aug | 0.537 | 0.608 | 0.496 [0.460, 0.530] | 0.686 | 0.617 | 0.185 |
| Classical | logreg | none | 0.534 | 0.568 | 0.491 [0.457, 0.523] | 0.698 | 0.544 | 0.229 |
| Classical | logreg | aug | 0.553 | 0.617 | 0.518 [0.481, 0.558] | 0.709 | 0.629 | 0.217 |
| Classical | random_forest | none | 0.543 | 0.629 | 0.492 [0.454, 0.526] | 0.688 | 0.646 | 0.141 |
| Classical | random_forest | aug | 0.547 | 0.620 | 0.493 [0.458, 0.527] | 0.696 | 0.626 | 0.157 |
| Classical | hist_gb | none | 0.527 | 0.650 | 0.497 [0.464, 0.527] | 0.694 | 0.672 | 0.124 |
| Classical | hist_gb | aug | 0.569 | 0.645 | 0.500 [0.467, 0.534] | 0.714 | 0.650 | 0.137 |
| Classical | knn | none | 0.466 | 0.560 | 0.421 [0.388, 0.454] | 0.543 | 0.623 | 0.099 |
| Classical | knn | aug | 0.496 | 0.515 | 0.408 [0.377, 0.436] | 0.534 | 0.582 | 0.107 |
| Classical | gaussian_nb | none | 0.438 | 0.489 | 0.437 [0.400, 0.475] | 0.566 | 0.526 | 0.219 |
| Classical | gaussian_nb | aug | 0.420 | 0.486 | 0.433 [0.396, 0.472] | 0.562 | 0.529 | 0.209 |
| Small CNN | t2_stock | none | 0.553 | 0.639 | 0.549 [0.507, 0.588] | 0.721 | 0.637 | 0.289 |
| Small CNN | t2_stock | aug | 0.620 | 0.674 | 0.562 [0.524, 0.598] | 0.748 | 0.674 | 0.265 |
| Small CNN, searched | t3_stock | none | 0.614 | 0.639 | 0.529 [0.493, 0.564] | 0.727 | 0.645 | 0.216 |
| Small CNN, searched | t3_stock | aug | 0.638 | 0.677 | 0.560 [0.524, 0.591] | 0.750 | 0.684 | 0.245 |
| Transfer learning | t1_mobilenet_v3_large | none | 0.691 | 0.716 | 0.634 [0.588, 0.674] | 0.824 | 0.676 | 0.401 |
| Transfer learning | t1_mobilenet_v3_large | aug | 0.685 | 0.742 | 0.643 [0.594, 0.687] | 0.834 | 0.721 | 0.373 |
| Transfer learning | t1_resnet50 | none | 0.746 | 0.777 | 0.664 [0.619, 0.704] | 0.849 | 0.772 | 0.370 |
| Transfer learning | t1_resnet50 | aug | 0.735 | 0.780 | 0.667 [0.624, 0.704] | 0.854 | 0.774 | 0.373 |
| Transfer learning | t1_vgg16 | none | 0.693 | 0.718 | 0.629 [0.588, 0.665] | 0.824 | 0.696 | 0.365 |
| Transfer learning | t1_vgg16 | aug | 0.687 | 0.723 | 0.617 [0.577, 0.654] | 0.822 | 0.711 | 0.319 |
| Transfer learning | t1_vgg16_fc7 | none | 0.727 | 0.756 | 0.644 [0.604, 0.677] | 0.833 | 0.749 | 0.348 |
| Transfer learning | t1_vgg16_fc7 | aug | 0.695 | 0.754 | 0.633 [0.590, 0.672] | 0.831 | 0.749 | 0.320 |
| Transfer learning | t5_pe_core_b16 | none | 0.783 | 0.853 | 0.787 [0.742, 0.823] | 0.912 | 0.839 | 0.609 |
| Transfer learning | t5_pe_core_b16 | aug | 0.782 | 0.861 | 0.782 [0.738, 0.818] | 0.917 | 0.850 | 0.579 |
| Transfer learning | t5_pe_core_l14_336 | none | 0.825 | 0.868 | 0.798 [0.753, 0.834] | 0.935 | 0.853 | 0.606 |
| Transfer learning | t5_pe_core_l14_336 | aug | 0.825 | 0.866 | 0.778 [0.736, 0.814] | 0.931 | 0.858 | 0.545 |
| Transfer learning | r_clip_vitb16 | none | 0.760 | 0.846 | 0.775 [0.732, 0.813] | 0.907 | 0.832 | 0.585 |
| Transfer learning | r_clip_vitb16 | aug | 0.774 | 0.845 | 0.761 [0.709, 0.806] | 0.902 | 0.836 | 0.545 |
| Transfer learning | t4_mobilenet_v3_large | none | 0.717 | 0.792 | 0.699 [0.653, 0.738] | 0.855 | 0.772 | 0.471 |
| Transfer learning | t4_mobilenet_v3_large | aug | 0.754 | 0.775 | 0.645 [0.604, 0.683] | 0.846 | 0.766 | 0.324 |
| Transfer learning | t4_resnet50 | none | 0.756 | 0.811 | 0.704 [0.656, 0.745] | 0.875 | 0.801 | 0.437 |
| Transfer learning | t4_resnet50 | aug | 0.754 | 0.807 | 0.676 [0.624, 0.722] | 0.874 | 0.797 | 0.358 |
| Transfer learning | t4_vgg16 | none | 0.756 | 0.782 | 0.682 [0.637, 0.721] | 0.837 | 0.782 | 0.428 |
| Transfer learning | t4_vgg16 | aug | 0.734 | 0.791 | 0.681 [0.638, 0.719] | 0.848 | 0.785 | 0.409 |

Transfer learning covers frozen embeddings with a logistic regression head (`t1_*`, `t5_*`, `r_*`) and full fine-tuning (`t4_*`). Training data: `none` is the original images, `aug` adds augmented copies of the dewasa training images.

![Test macro F1](../experiments/reports/figures_holdout/test_macro_f1.png)

## LoRA vs Frozen vs Full Fine-Tuning

| Backbone | Method | Training data | Trainable params | Val macro F1 | Test accuracy | Test macro F1 [95%] | F1 dewasa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3-L | frozen | none | 2,883 | 0.691 | 0.716 | 0.634 [0.588, 0.674] | 0.401 |
| MobileNetV3-L | lora | none | 380,403 | 0.722 | 0.759 | 0.666 [0.619, 0.705] | 0.422 |
| MobileNetV3-L | full | none | 2,974,835 | 0.717 | 0.792 | 0.699 [0.653, 0.738] | 0.471 |
| ResNet-50 | frozen | none | 6,147 | 0.746 | 0.777 | 0.664 [0.619, 0.704] | 0.370 |
| ResNet-50 | lora | none | 1,277,235 | 0.748 | 0.777 | 0.664 [0.619, 0.704] | 0.372 |
| ResNet-50 | full | none | 23,514,179 | 0.756 | 0.811 | 0.704 [0.656, 0.745] | 0.437 |
| VGG16 | frozen | none | 1,539 | 0.693 | 0.718 | 0.629 [0.588, 0.665] | 0.365 |
| VGG16 | lora | none | 604,083 | 0.735 | 0.759 | 0.634 [0.597, 0.669] | 0.324 |
| VGG16 | full | none | 14,716,227 | 0.756 | 0.782 | 0.682 [0.637, 0.721] | 0.428 |
| PE-Core B-16 | frozen | none | 3,075 | 0.783 | 0.853 | 0.787 [0.742, 0.823] | 0.609 |
| PE-Core B-16 | lora | none | 297,987 | 0.820 | 0.863 | 0.780 [0.740, 0.814] | 0.566 |
| PE-Core L-14-336 | frozen | none | 3,075 | 0.825 | 0.868 | 0.798 [0.753, 0.834] | 0.606 |
| PE-Core L-14-336 | lora | none | 789,507 | 0.849 | 0.875 | 0.797 [0.754, 0.831] | 0.590 |
| MobileNetV3-L | frozen | aug | 2,883 | 0.685 | 0.742 | 0.643 [0.594, 0.687] | 0.373 |
| MobileNetV3-L | lora | aug | 380,403 | 0.706 | 0.774 | 0.663 [0.619, 0.701] | 0.381 |
| MobileNetV3-L | full | aug | 2,974,835 | 0.754 | 0.775 | 0.645 [0.604, 0.683] | 0.324 |
| ResNet-50 | frozen | aug | 6,147 | 0.735 | 0.780 | 0.667 [0.624, 0.704] | 0.373 |
| ResNet-50 | lora | aug | 1,277,235 | 0.738 | 0.793 | 0.679 [0.635, 0.718] | 0.392 |
| ResNet-50 | full | aug | 23,514,179 | 0.754 | 0.807 | 0.676 [0.624, 0.722] | 0.358 |
| VGG16 | frozen | aug | 1,539 | 0.687 | 0.723 | 0.617 [0.577, 0.654] | 0.319 |
| VGG16 | lora | aug | 604,083 | 0.694 | 0.739 | 0.640 [0.599, 0.676] | 0.364 |
| VGG16 | full | aug | 14,716,227 | 0.734 | 0.791 | 0.681 [0.638, 0.719] | 0.409 |
| PE-Core B-16 | frozen | aug | 3,075 | 0.782 | 0.861 | 0.782 [0.738, 0.818] | 0.579 |
| PE-Core B-16 | lora | aug | 297,987 | 0.813 | 0.854 | 0.752 [0.709, 0.788] | 0.495 |
| PE-Core L-14-336 | frozen | aug | 3,075 | 0.825 | 0.866 | 0.778 [0.736, 0.814] | 0.545 |
| PE-Core L-14-336 | lora | aug | 789,507 | 0.828 | 0.862 | 0.774 [0.731, 0.811] | 0.542 |
| linear_svc | classical | none |  | 0.558 | 0.644 | 0.519 [0.483, 0.559] | 0.185 |

![Test macro F1, LoRA](../experiments/reports/figures_lora/test_macro_f1.png)

Paired differences between runs are in `bootstrap_diffs.csv`, and full classification reports in `classification_reports.txt`, in both result folders.
