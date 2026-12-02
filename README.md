# Trading Card Classifier

We constructed 3 machine learning models, a CNN, a ViT, and a MobileViT, to classify trading card images as one of 3 categories: Magic: The Gathering, Pokemon, or Yu-Gi-Oh.

Table of Contents:
* [Developers](#developers-group-7)
* [About Our Project](#about-our-project)
* [Image Datasets and Models](#image-datasets-and-models)
* [Using the Application](#using-the-application)

## Developers (Group 7)

- Brady Friese (bmf4295)
- Nathan Russo (ndr8530)
- Tyler Alvarez (tma9531)

## About Our Project

This project is for CSCI-635 Introduction to Machine Learning.

We constructed three machine learning models to classify trading card images as one of three categories: 
- Magic: The Gathering
- Pokemon
- Yu-Gi-Oh

The three models that we built were:
- Convolutional Neural Network (CNN)
- Vision Transformer (ViT)
- Mobile Vision Transformer (MobileViT)

We obtained image card data from Hugging Face and Kaggle and stored the grayscale, normalized, flattened, and compressed image vectors in our dataset for model training and evaluation. We also developed a live image-tracking system to demonstrate our trading card classification models.

## Image Datasets and Models

### Hugging Face Repository for All Trading Card Images and Models

- All (https://huggingface.co/datasets/bmf4295/CSCI635_Final_Project)

### Original Sources of Trading Card Images

- Magic: The Gathering (https://huggingface.co/datasets/acidtib/tcg-mtg-cards)
- Pokemon (https://www.kaggle.com/datasets/ellimaaac/pokemon-tcg-all-image-cards)
- Yu-Gi-Oh (https://www.kaggle.com/datasets/ioexception/yugioh-cards)

## Model Evaluation
The following are results from the 3 different versions of the models.

| # | CNN | ViT | MobileViT |
|---|---:|---:|---:|
| 1 | 98.35% | 99.93% | 99.55% |
| 2 | 97.43% | 99.657% | 99.82% |
| 3 | 99.4% | 98.7% | 99.3% |

## Using the Application

### Notes

The models versions for classifier 1 and 2 were trained and saved with different TensorFlow/Keras/KerasHub stacks, with classifier 3 needing a different versions of the packages in the stack and python in order to compile properly. Because of that the requirements below will be separated into 2 different sections.

If you want to use the 3rd set of models, please use the requirements right below this. If you want to use the first 2 variations, please go to the **Requirements for Classifier 1 and 2** section

### PLATFORM COMPATIBILITY

For the 3rd iterations of the models: Due to Tensorflow-text 2.20.0, a necessary dependency, not having a native windows build, classifier3 ane live_demo3 can only be run through Linux, WSL, or macOS.

classifier1, classifier2, live_demo1, and live_demo2 are able to be used on windows natively with no issues.


### Requirements

1. You **must** have **Python (3.12.+)** installed. Downloads can be found at https://www.python.org/downloads/. To verify Python was installed, run...

Windows
```bash
py --list
```

MacOS
```bash
ls -1 /Library/Frameworks/Python.framework/Versions/
```

Linux
```bash
ls -1 /usr/bin/python3.*
```

2. You **should** use a Python **virtual environment**. To create and activate the environment, run...

Windows
```bash
py -3.12 -m venv .venv
```
```bash
.\.venv\Scripts\activate
```

MacOS and Linux
```bash
python3.12 -m venv .venv
```
```bash
source .venv/bin/activate
```

3. You **must** install all necessary **libraries**. To get the application requirements, run...

```bash
pip install -r requirements.txt
```

Linux: You might have to run this also...

```bash
sudo apt install -y libgl1
```

### Requirements for Classifier 1 and 2

1. You **must** have **Python (3.14.+)** installed. Downloads can be found at https://www.python.org/downloads/. To verify Python was installed, run...

Windows
```bash
py --list
```

MacOS
```bash
ls -1 /Library/Frameworks/Python.framework/Versions/
```

Linux
```bash
ls -1 /usr/bin/python3.*
```

2. You **should** use a Python **virtual environment**. To create and activate the environment, run...

Windows
```bash
py -3.14 -m venv .venv_1_2
```
```bash
.\.venv_1_2\Scripts\activate
```

MacOS and Linux
```bash
python3.14 -m venv .venv
```
```bash
source .venv/bin/activate
```

3. You **must** install all necessary **libraries**. To get the application requirements, run...

```bash
pip install -r requirements_1_2.txt
```

### Setup

All models are uploaded to the Hugging Face repository.
While the CNN and MobileViT are small enough for GitHub, the ViT is not.

1. You **must** download the **ViT** from Hugging Face. To get the model (+ the CNN and MobileViT), run...

```bash
python .\code\download_models.py
```

### Running

You can now classify trading card images using the models in two ways: the CLI and the live demo.

#### CLI Classifier

The CLI takes in a list of image paths and classifies each card using all 3 models.
There are 2 classifiers with their own set of models.
Neither classifier was better than the other on all fronts.
- Classifier #1 is the original, and its models were trained on perfect card scans/images.
- Classifier #2 is the 2nd iteration , and its models were trained on altered card images which were changed to simulate real life conditions.
- Classifier #3 is the newest one, and its models were trained on both altered card images which were changed to simulate real life conditions as well as perfect card scans/images.
  
#### Choose the Python environment

Activate the environment for the classifier you want to run:

| Classifier | Python version | Requirements |
|---|---:|---|
| #1 or #2 | 3.14 | `requirements_1_2.txt` |
| #3 | 3.12 | `requirements.txt` |

#### Running a classifier

1. To classify a list of images with the CLI #1, #2, or #3, run either...


```bash
python .\code\classifier1.py --images image_1_path image_2_path ...
```
```bash
python .\code\classifier2.py --images image_1_path image_2_path ...
```
```bash
python .\code\classifier3.py --images image_1_path image_2_path ...
```
- Example #1:

```bash
python .\code\classifier1.py --images .\data\mtg\mtg_000001.jpg .\data\pokemon\pokemon_000001.jpg .\data\yugioh\yugioh_000001.jpg

[INFO] Importing libraries...
[INFO] Running application...
[INFO] Classifying image(s)...

Classification Image #1: .\data\mtg\mtg_000001.jpg
        CNN:          [99.991 0.008 0.001], Magic: The Gathering
        ViT:          [100.000 0.000 0.000], Magic: The Gathering
        MobileViT:    [99.897 0.000 0.103], Magic: The Gathering

Classification Image #2: .\data\pokemon\pokemon_000001.jpg
        CNN:          [0.298 99.687 0.014], Pokemon
        ViT:          [0.026 99.973 0.002], Pokemon
        MobileViT:    [0.000 99.977 0.023], Pokemon

Classification Image #3: .\data\yugioh\yugioh_000001.jpg
        CNN:          [0.130 0.001 99.869], Yu-Gi-Oh
        ViT:          [0.000 0.000 100.000], Yu-Gi-Oh
        MobileViT:    [0.008 0.000 99.992], Yu-Gi-Oh

```

- Example #2:

```bash
python .\code\classifier2.py --images .\data\mtg\mtg_000001.jpg .\data\pokemon\pokemon_000001.jpg .\data\yugioh\yugioh_000001.jpg

[INFO] Importing libraries...
[INFO] Running application...
[INFO] Classifying image(s)...

Classification Image #1: .\data\mtg\mtg_000001.jpg
        CNN:          [75.832 24.109 0.059], Magic: The Gathering
        ViT:          [5.511 94.489 0.000], Pokemon
        MobileViT:    [94.605 2.421 2.974], Magic: The Gathering

Classification Image #2: .\data\pokemon\pokemon_000001.jpg
        CNN:          [1.064 98.892 0.044], Pokemon
        ViT:          [3.031 96.931 0.038], Pokemon
        MobileViT:    [0.000 99.993 0.007], Pokemon

Classification Image #3: .\data\yugioh\yugioh_000001.jpg
        CNN:          [6.638 91.103 2.259], Pokemon
        ViT:          [3.525 96.474 0.000], Pokemon
        MobileViT:    [0.000 0.002 99.997], Yu-Gi-Oh

```

- Example #3:

```bash
python .\code\classifier3.py --images .\data\mtg\mtg_000001.jpg .\data\pokemon\pokemon_000001.jpg .\data\yugioh\yugioh_000001.jpg

[INFO] Importing libraries...
[INFO] Running application...
[INFO] Classifying image(s)...

Classification Image #1: data/mtg/mtg_000001.jpg
        CNN:          [99.981 0.019 0.000], Magic: The Gathering
        ViT:          [100.000 0.000 0.000], Magic: The Gathering
        MobileViT:    [60.378 37.908 1.713], Magic: The Gathering

Classification Image #2: data/pokemon/pokemon_000001.jpg
        CNN:          [0.264 99.726 0.010], Pokemon
        ViT:          [0.000 100.000 0.000], Pokemon
        MobileViT:    [5.591 94.352 0.057], Pokemon

Classification Image #3: .\data\yugioh\yugioh_000001.jpg
         CNN:          [3.758 16.017 80.225], Yu-Gi-Oh
        ViT:          [0.000 0.000 100.000], Yu-Gi-Oh
        MobileViT:    [15.284 0.007 84.709], Yu-Gi-Oh

```




#### Live Demo

The live demo tracks card-shaped objects and draws a green box around them.
When you see a green box that lines up fairly well with the card, click the space bar to start the classification.
The demo will then display its predictions on the screen.
It uses classifier #2.

2. To classify a live image captured from your camera, run either...

```bash
python .\code\live_demo1.py.    OR      python .\code\live_demo2.py.
```

- Live Demo 1 automatically detects a card, though it is somewhat finicky.
- Live Demo 2 uses a static box where you can line up your card. This one is much easier to use.

Using the Live Demo:
1. Run the demo file.
2. Hold up a trading card.
3. Press the spacebar once the card is detected or inside the static box.
4. Observe results from each model after a few seconds.
5. Press Q to quit.

DISCLAIMER: Despite the high accuracy on test images, real snapshots of cards in the demo do not get classified well.
