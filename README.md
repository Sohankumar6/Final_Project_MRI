# Brain Tumour Classification from MRI Images using Deep Learning

**MSc Data Science dissertation (2024):** *Advanced Deep Learning for Automated Brain Tumor Detection and Classification via MRI Images*. A comparison of deep learning and classical machine learning models for classifying brain MRI scans into four classes: **glioma, meningioma, pituitary tumour and no tumour**.

The full report is in this repository: [`Image classification Final Report .pdf`](./Image%20classification%20Final%20Report%20.pdf).

## Results

| Model | Training accuracy | Test accuracy |
|---|---|---|
| **CNN (built from scratch)** | 99.89% | **99.16%** |
| CNN with VGG-16 (transfer learning, fine-tuned) | 98.44% | 97.63% |
| Random Forest | 100% | 93.82% |
| K-Nearest Neighbours | 92.87% | 85.35% |

The CNN misclassified **12 of 1,311** test images, and VGG-16 misclassified 29. Most errors were confusions between tumour types that look similar on MRI. Random Forest reached 100% training accuracy but 93.82% on test data, a clear sign of overfitting.

## Follow-up: uncertainty estimation with Monte Carlo dropout (December 2026)

Notebook: [`MC_dropout_uncertainty.ipynb`](./MC_dropout_uncertainty.ipynb)

I retrained the same CNN with two dropout layers added (0.3 after flattening, 0.5 after the dense layer) and a **separate validation split** (15% of the training folder), so the test set played no part in training or model selection. I then kept dropout switched on at prediction time and predicted every test image 30 times.

- **Test accuracy: 98.78%** (dropout off) and 98.70% (mean of 30 MC dropout passes, 17 errors in 1,311 images)
- **Misclassified scans were far less certain:** mean predictive entropy 0.517 for wrong predictions vs 0.029 for correct ones; mean confidence 74.5% vs 99.0%

| Least-certain images referred to a human | Accuracy on the rest | Errors caught |
|---|---|---|
| 0% | 98.70% | 0 / 17 |
| 1% | 99.30% | 8 / 17 |
| 2% | 99.45% | 10 / 17 |
| 5% | 99.60% | 12 / 17 |
| 10% | 99.92% | 16 / 17 |

The most uncertain scans were mainly confusions between glioma, meningioma and pituitary tumours.

## Follow-up 2: where does the model look? Grad-CAM + MC dropout (December 2026)

Notebook: [`GradCAM_uncertainty.ipynb`](./GradCAM_uncertainty.ipynb)

Knowing that the model is unsure is not enough for clinical use; we also need to know **what evidence it used**. I applied **Grad-CAM** (Selvaraju et al., 2017) to the last convolutional layer of the dropout CNN, using the class score before softmax so heatmaps do not vanish when the softmax is saturated. I linked each heatmap to the MC dropout uncertainty (30 passes) and tested three questions on the 1,308 test scans loaded in this run:

![Grad-CAM heatmaps on the most confident correct predictions, two per class](figures/gradcam_confident_correct.png)
*Grad-CAM on the most confident correct predictions (two per class). Red = regions that most increased the predicted class score.*

1. **Do confident, correct predictions focus on the tumour?** For glioma and meningioma the heatmap sits inside the brain, on or near the tumour, though not always exactly on the visible lesion. No-tumour and pituitary scans show more spread-out attention.
2. **Do mistakes come from looking outside the head (shortcut learning)?** No. Share of heatmap inside the head was 0.645 for correct and 0.727 for wrong predictions, with almost no correlation with uncertainty (Spearman rho = 0.05, p = 0.06). Mistakes happen inside the brain, on genuinely hard scans. However, about a third of attention falls outside the head even on correct predictions (glioma lowest at 0.53), which needs further checking.
3. **Is the explanation itself stable when the model is unsure?** I recomputed each heatmap 30 times with dropout on (MC dropout Grad-CAM). Heatmap variation was slightly higher on wrong scans (mean pixel std 0.062 vs 0.054). On the most uncertain mistake (no tumour predicted as pituitary) it was about twice that of the most confident correct scan (0.114 vs 0.055).

![MC dropout Grad-CAM: the most uncertain mistake vs the most confident correct scan](figures/mc_gradcam_most_uncertain_wrong.png)
![MC dropout Grad-CAM on the most confident correct scan](figures/mc_gradcam_most_confident_correct.png)
*MC dropout Grad-CAM: input scan, mean heatmap over 30 dropout passes, and pixel-wise standard deviation. Top: the most uncertain mistake (no tumour predicted as pituitary). Bottom: the most confident correct scan (glioma).*

More figures: [all misclassified scans](figures/gradcam_misclassified.png) · [heatmap share inside the head vs uncertainty](figures/gradcam_inside_head_vs_entropy.png)

| Result (this run) | Value |
|---|---|
| Test accuracy (MC dropout mean, 30 passes) | 98.85% (15 errors) |
| Mean predictive entropy, correct vs wrong | 0.03 vs ~0.5 |
| Heatmap share inside head, correct vs wrong | 0.645 vs 0.727 |
| Heatmap instability (MC dropout Grad-CAM), correct vs wrong | 0.054 vs 0.062 |
| Mistakes involving meningioma | 12 of 15 |

Most errors involve meningioma (glioma → meningioma 4, meningioma → no tumour 4, meningioma → pituitary 3); on these scans the heatmaps are diffuse rather than focused.

**Limitations of this analysis:** Grad-CAM on an 8 × 8 feature map is coarse; there are no tumour masks, so "inside the head" is only a rough brightness-based check; only 15 errors, so correct-vs-wrong comparisons rest on a small sample; MC dropout results vary slightly between runs.

## Follow-up 3: is the model well calibrated? (December 2026)

Notebook: [`Calibration_uncertainty.ipynb`](./Calibration_uncertainty.ipynb)

A model that says "99% sure" must be right about 99% of the time to be trusted in a clinic. I measured calibration (reliability diagrams, Expected Calibration Error, NLL, Brier score) for three versions of the same CNN: plain softmax, MC dropout (30 passes), and **temperature scaling** (Guo et al., 2017), where one temperature is fitted on the validation set.

![Reliability diagrams for plain softmax, MC dropout and temperature scaling](figures/calibration_reliability_diagrams.png)

| Version (1,308 test scans) | Accuracy | ECE | NLL | Brier | Mean confidence |
|---|---|---|---|---|---|
| Plain softmax | 98.85% | 0.76% | 0.061 | 0.0197 | 99.47% |
| MC dropout (30 passes) | 98.85% | **0.71%** | 0.050 | **0.0185** | 98.75% |
| Temperature scaled (T = 2.08) | 98.85% | 0.84% | **0.045** | 0.0195 | 98.36% |

- **Slightly overconfident:** the fitted temperature is above 1, and the 26 scans on which the plain model was 60-93% confident were right only 62% of the time. Overall ECE looks small only because 98% of scans are confidently correct.
- **Temperature scaling** cut NLL by 26% without changing any prediction; **MC dropout** gave the best ECE and Brier score, with mean confidence almost equal to accuracy.
- Referring the 5% least-confident scans catches 11 of 15 errors with MC dropout or temperature scaling (10 of 15 with plain softmax).
- Confidence matches accuracy within 0.7 points for every class; meningioma is the hardest class, consistent with the Grad-CAM analysis.

**Limitations:** only 15 errors, so low-confidence bins are sparse; the validation set used for T was also used for epoch selection; one dataset.

## Follow-up 4: answers with a guarantee (conformal prediction, December 2026)

Notebook: [`Conformal_prediction.ipynb`](./Conformal_prediction.ipynb)

Instead of a single label, **conformal prediction** gives each scan a set of labels that contains the true class with a chosen probability (e.g. 99%), without retraining the CNN. A single label means the model can answer alone; an empty set or two or more labels means "refer to a radiologist". I calibrated it on the 843-scan validation split and tested on 1,308 scans, with two methods (LAC and APS) on plain softmax and MC dropout.

![Conformal prediction: coverage against target, and share of scans referred](figures/conformal_coverage_and_referrals.png)

| 99% target (MC dropout) | Coverage | Answers alone | Accuracy when answering alone | Referred | Mistakes referred |
|---|---|---|---|---|---|
| LAC | 99.46% | 98.0% | 99.5% | 2.0% | 10 of 16 |
| APS | 99.39% | 90.0% | 99.8% | 10.0% | 13 of 16 |

- **The guarantee held at every target from 94% to 99.7%** (left plot).
- **Workload vs safety is a choice:** at a 99.5% target, LAC refers 20% of scans and catches 15 of 16 mistakes, leaving the answered scans 99.9% accurate.
- Referred scans come with useful two-label sets such as {glioma, meningioma}, telling the radiologist which tumour types to compare.
- All mistakes the model still answered alone involve meningioma, the same weak class found by Grad-CAM and calibration; class-conditional conformal prediction is the natural next step.

**Limitations:** the calibration split was also used for epoch selection; the guarantee only covers scans from the same source; one dataset.

## Follow-up 5: would we notice when the model starts to fail? (drift monitoring, December 2026)

Notebook: [`Drift_monitoring.ipynb`](./Drift_monitoring.ipynb)

Once deployed, a model can quietly get worse: a new scanner, a changed protocol or different patients. The true diagnosis often arrives weeks later, so drift has to be spotted **without labels**. I simulated a hospital stream: the 1,308 test scans were shuffled into 20 "months" of 60 scans, unchanged for months 1-8, then slowly corrupted from month 9 (noise, blur or lower contrast, rising to full strength by month 17). On each month I tracked label-free signals (MC dropout confidence, predictive entropy, conformal referral rate) and ran a **CUSUM control chart** (k = 0.5, h = 4) against a reference period of months 1-6. Each scenario was repeated with 50 random shuffles, plus a no-drift scenario to count false alarms. Nothing was retrained.

![Accuracy and label-free signals at each drift strength](figures/drift_effect_by_strength.png)

- **Drift really hurts the model:** at full strength, accuracy fell from 98.8% to 84.4% (noise), 78.7% (blur) and 77.3% (contrast).
- **But the model stays overconfident:** mean confidence only fell to 88-92%, so its confidence cannot be read as a probability once the data changes.

![One example stream per drift type, with CUSUM alarms](figures/drift_example_streams.png)

| Drift (50 streams each) | Entropy alarm: detected | Median delay | Accuracy in alarm month | Error-rate alarm (needs labels): median delay | Accuracy in alarm month |
|---|---|---|---|---|---|
| Noise | 98% | 4 months | 94.3% | 4 months | 92.0% |
| Blur | 98% | 3 months | 96.7% | 5 months | 90.7% |
| Contrast | 98% | 3 months | 96.3% | 5 months | 92.7% |

- **Label-free signals warned as early as, or earlier than, waiting for true labels**, while accuracy was still high.
- **The conformal referral rate is the easiest signal to explain:** it rose from 2.3% of scans to 15-24% at full drift ("the model is asking for help far more often").
- **False alarms are the weak point:** with no drift at all, 10-18% of streams still raised an alarm over 14 monitored months, because the reference period is short and errors are rare. Longer reference periods or adjusted thresholds would trade speed for fewer false alarms.

**Limitations:** synthetic corruptions rather than real scanner changes; streams reuse the same 1,308 scans; 60 scans a month makes monthly signals noisy.

## Dataset

- 7,023 brain MRI images from a public Kaggle dataset, in four classes
- Split into training (5,712 images) and testing (1,311 images) folders

## Method

**Preprocessing (deep learning models)**
- Resized images to 250 × 250 pixels and scaled pixel values to 0–1
- Data augmentation to reduce overfitting: random flipping, rotation, contrast adjustment, zooming and translation

**CNN**
- Four convolutional layers (ReLU) with max-pooling, a 512-unit fully connected layer and a softmax output (no dropout layers in the final CNN)
- Adam optimiser (learning rate 0.001, beta_1 = 0.85, beta_2 = 0.9925), 50 epochs, batch size 32
- Callbacks: reduce learning rate on plateau, model checkpoint, custom learning-rate scheduler

**VGG-16 (transfer learning)**
- Pre-trained VGG-16 (ImageNet weights) with early layers frozen and the last layers fine-tuned, followed by dropout (0.3 and 0.2) and dense layers

**KNN and Random Forest**
- Images resized to 250 × 250, normalised and flattened into 1-D vectors

**Evaluation**
- Accuracy, confusion matrices, precision, recall and F1-score, plus learning curves

## Limitations

- In the original dissertation the test set was also used for validation (for checkpointing and learning-rate decisions), so the reported 99.16% may be slightly optimistic. The follow-up above fixes this with a separate validation split.
- The original models output a class label but no measure of confidence. The follow-up above adds Monte Carlo dropout uncertainty estimates.

## Future work

- Compare MC dropout and temperature scaling with deep ensembles
- Class-conditional conformal prediction, and checking coverage on scans from other hospitals
- Test the model on out-of-distribution scans (other MRI datasets, non-brain images)
- Drift monitoring on real scanner or protocol changes, and methods that reduce CUSUM false alarms
- Grad-CAM on an earlier, higher-resolution layer, and evaluation against tumour masks
- Try other architectures such as ResNet, EfficientNet or Vision Transformers
- Use larger and more varied datasets, and ensemble methods

## Repository contents

| File | Contents |
|---|---|
| `brain_tumor_classification.ipynb` | Main project notebook (Google Colab) |
| `final_cnn.ipynb`, `bt_deep_learning.ipynb` | CNN development and training |
| `VGG_16.ipynb`, `cnn_vgg16_training.ipynb` | VGG-16 transfer-learning experiments |
| `KNN.ipynb` | K-Nearest Neighbours model |
| `Final_project_1.ipynb` | Additional project notebook |
| `Image classification Final Report .pdf` | Full dissertation report |
| `MC_dropout_uncertainty.ipynb` | Follow-up: CNN with dropout, clean validation split, Monte Carlo dropout uncertainty |
| `GradCAM_uncertainty.ipynb` | Follow-up 2: Grad-CAM heatmaps linked to MC dropout uncertainty |
| `Calibration_uncertainty.ipynb` | Follow-up 3: calibration (reliability diagrams, ECE, temperature scaling) |
| `Conformal_prediction.ipynb` | Follow-up 4: conformal prediction sets with a coverage guarantee |
| `Drift_monitoring.ipynb` | Follow-up 5: simulated hospital drift, label-free signals and CUSUM alarms |
| `figures/` | Grad-CAM, MC dropout Grad-CAM, calibration, conformal and drift figures used in this README |

## Tools

Python, TensorFlow, Keras, Scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Google Colab

## Acknowledgement

Thanks to Alyssa Drake for her guidance throughout the project.
