# PlantCare AI — Plant Disease Detection

## Project Overview

PlantCare AI is a web application that uses a Convolutional Neural Network (CNN) to classify plant leaf images into 15 categories, including healthy plants and different diseases affecting tomatoes, potatoes and bell peppers.

## Technologies

- Python
- PyTorch
- Torchvision
- Streamlit
- PlantVillage Dataset

## Model Performance

- Test accuracy: 87.65%
- Test loss: 0.3636
- Number of classes: 15

## Installation

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

## How to Use

1. Upload a leaf image in JPG, JPEG or PNG format.
2. Click the Predict button.
3. View the predicted class, model confidence and top three predictions.

The application loads a pretrained model without retraining it.

## Limitations

The model was trained on the PlantVillage dataset. Its performance may decrease when using images captured under different lighting, backgrounds or real-world conditions.

## Application Demo Video

The following video demonstrates the PlantCare AI application,
including image upload, disease classification, confidence
scores and two prediction examples.

[Watch the demonstration video] https://drive.google.com/file/d/1hKsCT86ICOCa9cYD-n83rBlBzFDDb6Ho/view?usp=sharing


## Authors

- Alejandra Villegas
- Ángel Jácome Olivares
- Francisco Javier Romero 

Advanced Python & AI Libraries — ECE Paris, 2026.
