# loralib

This repo contains the source code of the Python package `loralib` and several examples of how to integrate it with PyTorch models, such as those in Hugging Face.

## Quickstart

Installing `loralib` is simply `pip install loralib`. You can choose to adapt some layers by replacing them with counterparts implemented in `loralib`, for example `lora.Linear(in_features, out_features, r=16)`. Before the training loop begins, mark only LoRA parameters as trainable with `lora.mark_only_lora_as_trainable(model)`.

## Results

We obtain results comparable or superior to full fine-tuning on the GLUE benchmark using RoBERTa base and large and DeBERTa XXL 1.5B, while only training and storing a fraction of the parameters.

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a Contributor License Agreement.
