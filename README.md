# VISION
The source code for "Advancing Graph Few-Shot Learning via In-Context Learning"

# Requirement
conda create -n VISION python=3.8

conda activate VISION

conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia

pip install --no-cache-dir
torch-scatter
torch-sparse
torch-cluster
torch-spline-conv
pyg-lib
torch-geometric
-f https://data.pyg.org/whl/torch-2.4.1+cu118.html

pip install scikit-learn

pip install ogb

pip install matplotlib

# Usage
Modify the experimental settings in main.py by adjusting the following parameters in the argparse configuration:

`dataset`\
`n_way`\
`k_shot`

After setting the above parameters, run the following command in the terminal:

`python main.py`

# Citation
If you find our work useful, please cite it.

```
@inproceedings{guan2026advancing,
  title={Advancing Graph Few-Shot Learning via In-Context Learning},
  author={Guan, Renchu and Wang, Yajun and Guo, Chunli and Cao, Bowen and Giunchiglia, Fausto and Pang, Wei and Liu, Yonghao and Feng, Xiaoyue},
  booktitle={KDD},
  year={2026}
}
```

