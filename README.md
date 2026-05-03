# MLP-RF

This is a repository for the paper entitled "AI-driven substructure recognition enables high-throughput reaction discovery".

## Introduction

We developed a hybrid model combining a multi-layer perceptron and random forest model (MLP-RF) to predict the presence or absence of specific target moieties in unknown mass spectra. The model was trained on a total of 276,248 spectrum-structure entries collected from the NIST14 database, with the prediction task focusing on 8 sulfur-containing moieties that are commonly existed in small molecular drugs. Due to the significant imbalance in the number of training samples across these 8 moieties, the current model only performs binary classification to determine whether any target moiety is present, without distinguishing between the specific types inside these 8 moieties. This classification ability is sufficient enough for identifying initial hits in high-throughput screening, while more detailed and powerful moiety-specific classification models will be developed in future work.

## Dependence

python==3.12.1

Third party libraries:

```raw
imbalanced-learn==0.12.3
matplotlib==3.9.2
networkx==3.3
numpy==1.26.4
pandas==2.2.2
rdkit==2023.9.6
scikit-learn==1.5.1
scipy==1.13.0
torch==2.4.1
```

## Installation of dependence

We recommend using PyCharm for preparing the dependence as some packages are built-in PyCharm base environment, which are not mentioned in the dependence section.

Excute following command to install:

```bash
git clone https://github.com/Ruize1024/mass_spectra_identification.git
cd mass_spectra_identification
conda create -n mlp-rf python=3.12.1 -y
conda activate mlp-rf
pip install -r requirements.txt
```

## Demo

The Jupyter notebook file ***model_train_example.ipynb*** in the ***example*** folder presents an example of training the MLP-RF model using the electron ionization mass spectrometry–SMILES structure dataset from the NIST14 database, including model performance evaluation and the training process for classifying high-throughput experimental results. Another Jupyter notebook file ***model_predict_example.ipynb*** in the same folder demonstrates the application of this classification model to categorize 4,103 EI-MS analysis results generated from 288 reaction combinations in high-throughput experiments to identify initial hits. Due to copyright restrictions, the NIST14 database used as training and testing datasets need to be added separately.
