# Scripts

This directory contains scripts to generate the training data for training or fine-tuning the model. The script contains two variables:
- ouput_dir
- csv

This requires the filepath for the output directory (output_dir) and the filepath to a csv file containing molecular smiles strings and converts them to SAFE strings, and splits the files as train/test/valid .txt and .bin files. 

For fine-tuning models, the script to generate tokens can be removed. The tokens for the base model should be used for fine-tuning. 