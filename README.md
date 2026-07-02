# MLP-RF

This is a repository for the paper entitled "Substructure recognition by mass-spectral AI enables high-throughput discovery of unknown reactions".

## Introduction

We developed a hybrid model combining a multi-layer perceptron and random forest model (MLP-RF) to predict the presence or absence of specific target moieties in unknown mass spectra. The model was trained on a total of 276,248 spectrum-structure entries collected from the NIST14 database, with the prediction task focusing on 8 sulfur-containing moieties that are commonly existed in small molecular drugs. Due to the significant imbalance in the number of training samples across these 8 moieties, the current model only performs binary classification to determine whether any target moiety is present, without distinguishing between the specific types inside these 8 moieties. This classification ability is sufficient enough for identifying initial hits in high-throughput screening, while more detailed and powerful moiety-specific classification models will be developed in future work.

The ***HTE_data*** folder contains the GC-MS analysis results of the reaction mixtures for all 288 substrate combinations obtained from the high-throughput experiments, including information on mass-to-charge ratio, ion intensity, retention time, chromatographic peak area, and other relevant parameters.

The ***HTE_result*** folder contains the result files generated from the automated analysis and classification of the high-throughput experimental data, as well as the corresponding visualization images.

The ***NIST14*** folder contains the mass spectral database used for training and testing. The specific data format can be found in the provided ***example_dataset.csv*** file inside. Due to copyright restrictions on the NIST database, the complete training and testing database in CSV format is not provided.

The ***example*** folder contains the workflows for model training and testing, as well as the analysis process of the high-throughput experimental data (i.e., the data in the ***HTE_data*** folder).

The ***labels*** folder contains the classification label assignments for the training and testing datasets based on the defined substructure features. This folder will be automatically updated according to different input datasets.

The ***model*** folder contains the model weight files. Since the weight files are too large, they are temporarily stored in Zenodo (https://doi.org/10.5281/zenodo.19996985). The weight files can be downloaded and placed in this folder to enable normal use of the model.

The ***tools*** folder contains all source code files.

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

We recommend using PyCharm 2025.2 for preparing the dependence as some packages are built-in PyCharm base environment, which are not mentioned in the dependence section.

Excute following command to install:

```bash
git clone https://github.com/Ruize1024/mass_spectra_identification.git
cd mass_spectra_identification
conda create -n mlp-rf python=3.12.1 -y
conda activate mlp-rf
pip install -r requirements.txt
```

The download time for the dependencies depends on the network speed, but it generally does not exceed 5 minutes.

## Demo

The Jupyter notebook file ***model_train_example.ipynb*** in the ***example*** folder presents an example of training the MLP-RF model using the electron ionization mass spectrometry–SMILES structure dataset from the NIST14 database, including model performance evaluation and the training process for classifying high-throughput experimental results. Another Jupyter notebook file ***model_predict_example.ipynb*** in the same folder demonstrates the application of this classification model to categorize 4,103 EI-MS analysis results generated from 288 reaction combinations in high-throughput experiments to identify initial hits. Due to copyright restrictions, the NIST14 database used as training and testing datasets need to be added separately. For the training and testing processes, the runtime generally does not exceed 30 minutes when using only the CPU for computation. For the processing of high-throughput experimental results, the runtime generally does not exceed 3 minutes when using only the CPU for computation.
