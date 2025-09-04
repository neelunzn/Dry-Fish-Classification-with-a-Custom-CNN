# Dry Fish Classification with a Custom CNN
Dry fish classified using a custom CNN and compared with other pretrained model ResNET, DenseNET and more

# Dry Fish Classification (PyTorch + Transfer Learning + XAI)
A PyTorch-based image classification project for dry fish species. Trains a custom CNN and multiple transfer learning backbones (ResNet50, VGG16, MobileNetV2, DenseNet121, EfficientNet-B0), with evaluation and explainability using Grad-CAM variants and LIME.

## Highlights
  - Modeling: Custom CNN + fine-tuning of resnet50, vgg16, mobilenet_v2, densenet121, efficientnet_b0 with stratified splits, augmentation, early stopping, and AMP mixed precision.
  - Performance: Best test accuracy up to ~99% (weighted precision/recall/F1 ~0.99) on the curated dataset.
  - XAI: Grad-CAM, Grad-CAM++, Eigen-CAM, and LIME visualizations for interpretability.

## Project Structure
  - End-to-end notebook (data prep, training, evaluation, XAI)
  - Fine-tuned weights and Custom CNN weights
  - Plots and XAI images (add your results here)
  - 
## Environment and Requirements
  - Python 3.9+
  - PyTorch 2.x, Torchvision scikit-learn, numpy, matplotlib, tqdm
  - OpenCV, LIME, pytorch-grad-cam
  - Install key dependencies:

## Training Details
  - Transforms: Resize(224,224), normalization, random horizontal flip, random rotation (train)
  - Split: Stratified train/val/test with train_test_split
  - Optimization: Adam (lr 1e-3 or 1e-4), CrossEntropyLoss, early stopping (patience=5)
  - AMP: torch.cuda.amp for faster training on GPU
  - Batch size: 32 (adjust for your GPU)
## Results (example from notebook)

Model	Test Acc	Precision	Recall	F1

Custom CNN	96.35%	0.9647	0.9635	0.9634

ResNet50 (TL)	99.24%	0.9925	0.9924	0.9924

VGG16 (TL)	98–99%	~0.98–0.99	~0.98–0.99	~0.98–0.99

MobileNetV2 TL	98–99%	~0.98–0.99	~0.98–0.99	~0.98–0.99

DenseNet121 TL	98–99%	~0.98–0.99	~0.98–0.99	~0.98–0.99

EfficientNet-B0	98–99%	~0.98–0.99	~0.98–0.99	~0.98–0.99

## Here are some sample images- 

  - Sample images from each class: 

    <img width="1005" height="141" alt="Screenshot 2025-09-04 at 6 44 19 PM" src="https://github.com/user-attachments/assets/f8637374-716e-4912-b881-4364811ebabb" />

  - Taining and Validation Loss of Custom CNN

    <img width="566" height="453" alt="Screenshot 2025-09-04 at 6 46 32 PM" src="https://github.com/user-attachments/assets/91821f90-05d4-4f01-8de7-e84feccddce1" />

  - Plot using Lime
    
    <img width="792" height="413" alt="Screenshot 2025-09-04 at 6 47 46 PM" src="https://github.com/user-attachments/assets/4a041989-6a05-4f62-8ec1-0d6a85f7f0a9" />

