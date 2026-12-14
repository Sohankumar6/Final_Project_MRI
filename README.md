# Brain Tumour Classification from MRI Images using Deep Learning

**MSc Data Science dissertation (2024).** A comparison of deep learning and classical machine learning models for classifying brain MRI scans into four classes: **glioma, meningioma, pituitary tumour and no tumour**.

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

- Compare MC dropout with other uncertainty methods, such as deep ensembles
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

## Tools

Python, TensorFlow, Keras, Scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Google Colab

## Acknowledgement

Thanks to Alyssa Drake for her guidance throughout the project.
