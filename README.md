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

- The test set was also used for validation during training (for checkpointing and learning-rate decisions), so the reported test accuracy may be slightly optimistic. A separate validation split would give a cleaner estimate.
- The models output a class label but no measure of confidence, so they give no warning on the cases they get wrong.

## Future work

- Estimate prediction uncertainty (for example with Monte Carlo dropout) so the model can flag cases it is unsure about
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

## Tools

Python, TensorFlow, Keras, Scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Google Colab

## Acknowledgement

Thanks to Alyssa Drake for her guidance throughout the project.
