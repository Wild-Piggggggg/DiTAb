# DiTAb

![cover-large](./assets/pipeline.png)

Antibody CDR Sequence-Structure Design and with a Diffusion Transformer

<!-- [[Paper]](https://www.biorxiv.org/content/10.1101/2022.07.10.499510.abstract)[[Demo]](https://huggingface.co/spaces/luost26/DiffAb) -->

This repo is based on [**DiffAb**](https://github.com/luost26/diffab/tree/main), thanks for the original author's contribution.

## Install

### Environment

```bash
conda env create -f env.yaml -n ditab
conda activate diffab

pip install -U ray

## Apart from above, PyRosetta is also required to be installed↓↓↓.
```

PyRosetta is required to relax the generated structures and compute binding energy. Please follow the instruction [**here**](https://www.pyrosetta.org/downloads) to install.

The default `cudatoolkit` version is 11.3. You may change it in [`env.yaml`](./env.yaml).

### Datasets and Trained Weights

Protein structures in the `SAbDab` dataset can be downloaded [**here**](https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/archive/all/). Extract `all_structures.zip` into the `data` folder. 

The `data` folder contains a snapshot of the dataset index (`sabdab_summary_all.tsv`). You may replace the index with the latest version [**here**](https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/summary/all/).

The models can be obtained with different training config. Here we put only one model in `./trained_models` floder, whose corresponding configs are `./configs/train/dit_codesign_single_full.yml` and `./configs/train/dit_codesign_single_full.yml`.



## Design Antibodies


```bash
## you can see the following code in `sample.sh`
for i in {0..18}; do
  CUDA_VISIBLE_DEVICES=0 python design_testset.py $i --config ./configs/test/<config-file-name>
done
```


## Train

```bash
CUDA_VISIBLE_DEVICES=0 python train.py ./configs/train/<config-file-name>
```

## Reference

```bibtex
@inproceedings{luo2022antigenspecific,
  title={Antigen-Specific Antibody Design and Optimization with Diffusion-Based Generative Models for Protein Structures},
  author={Shitong Luo and Yufeng Su and Xingang Peng and Sheng Wang and Jian Peng and Jianzhu Ma},
  booktitle={Advances in Neural Information Processing Systems},
  editor={Alice H. Oh and Alekh Agarwal and Danielle Belgrave and Kyunghyun Cho},
  year={2022},
  url={https://openreview.net/forum?id=jSorGn2Tjg}
}

<!-- our paper -->
```
