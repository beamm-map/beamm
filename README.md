# BEAMM

Bayesian Expandable Ambient Magnetic Mapping: Continual Learning with a Physics-Constrained Bayesian Neural Network is a framework for mapping indoor ambient magnetic fields. The system implments a continual learning BNN that enables fast interpolations of magnetic fields while maintaining constraints set by Maxwells equations.

This repository houses the main network and framework for BEAMM. The package contains `BEAMMMapper`, which fits all of the data at once (batch BEAMM), and `OnlineBEAMM`, the frozen configuration used for the paper's continual and hardware results, which learns continually. The repository also includes some examples to run and test the code for yourself along with a submoduled dataset that can be found at https://github.com/beamm-map/beamm-dataset

If you use the code please cite:

``` bibtext
@Provided Upon Acceptance
```

## Environment Setup

A `uv` environment is included to handle all the dependencies needed to run BEAMM. If you'd like to abstract BEAMM to run on your own framework, please check out the `pyproject.toml` for any dependencies you may need.

Setting up the `uv` environment is straight forward and will require the installation of [Astral UV](https://docs.astral.sh/uv/#installation). To add an install an environment you can simply do 

```bash
uv add beamm
uv sync
```

That's it!

## Running BEAMM

Both versions take and return physical units (m and uT) and normalize internally with one length and one field scale, so the field stays curl-free. They need the sensor noise variance in uT^2. The defaults in `beamm/config.toml` are those of the dipole simulations (0.5 m, 5 uT, 0.04 uT^2). The values used in the paper are

| Data | `length` (m) | `field_scale` (uT) | `noise_var` (uT^2) | `field_offset` |
|---|---|---|---|---|
| Dipole simulations | 0.5 | 5 | 0.04 | mean of the first batch |
| Simu3D, curl free (raw units) | 1 | 1 | 0.01 | `(0, 0, 0)` |
| Hardware | 0.5 | 27 | 0.005 | mean of the first batch |

### BEAMM

`BEAMMMapper` fits a MAP estimate by Adam, then draws 40 samples with one NUTS chain under a Gaussian prior centred on the MAP with a fan-in scaled variance. Call `torch.manual_seed` first to repeat a run.

```python
import torch
from beamm import BEAMMMapper, import_data

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
torch.manual_seed(42)

X_train, Y_train = import_data(
    "beamm-dataset/large-scale-magnetic-mapping/simu1D2D3D/simu3D_training.csv", device=device
)
X_test, Y_test = import_data("beamm-dataset/large-scale-magnetic-mapping/simu1D2D3D/simu_test.csv", device=device)

mapper = BEAMMMapper(device=device, noise_var=0.01, length=1.0, field_scale=1.0, field_offset=(0.0, 0.0, 0.0))
mapper.fit(X_train, Y_train)
mean, std = mapper.predict(X_test, noisy=True)
```

`noisy=True` adds the sensor noise variance to the predicted variance, which is the predictive distribution of a noisy measurement. The default is the latent field only. You will have to import data and format it as the datasets with

```csv
# x,y,z,Bx,By,Bz
```

### Continual learning

`OnlineBEAMM` is the frozen continual mapper. At every update it fits the new batch together with a stratified replay buffer (800 samples in 0.5 m cells) of past samples, with 4 chains of 10 draws each, every chain started from its own MAP and sampled under the fan-in prior centred on it. The draws replace the particles of the previous update.

```python
from beamm import OnlineBEAMM

continual_beamm = OnlineBEAMM(device=device, noise_var=0.04, length=0.5, field_scale=5.0)

mean, std, _ = continual_beamm.update_and_predict(
    xd_all=x_acc,
    yd_all=y_acc,
    xd_new=xd_batch,
    yd_new=yd_batch,
    xtd=X_test,
    noisy=True,
)
```

`xd_all` and `yd_all` are only used when the first call has no new data, which fits all of the data at once. After the first update the replay buffer provides the earlier samples. `mapper.curl_residual(X_test)` returns the median relative curl of the map, which is zero up to float error for this model.

Please checkout the examples folder for more detailed examples, including a replay of a hardware trial from the dataset. The example folder may be updated with a ROS 2 package in the future for users to access and use.

## Reproducing the paper

The datasets used in the paper are in the [beamm-dataset](https://github.com/beamm-map/beamm-dataset) submodule: the simulated sets with their noise seeds (`simulated/`), the Simu1D/2D/3D sets of the original authors (`large-scale-magnetic-mapping/`), the curl-free ablation set (`curl_free/`), and the hardware survey and trials (`physical/` and `hardware/`). `BEAMMMapper` reproduces the BEAMM row of the ablation table (Simu3D, MSE of about 5.9e-3 uT^2, 40 draws) and `OnlineBEAMM` gives the continual errors of the paper within the seed to seed variation (checked on the spiral and on a hardware trial). A given seed does not reproduce the numbers of an individual paper run bit for bit.

## Citations

If you use any of the work please cite the `bibtex` entry above. If you use the large-scale-magnetic-mapping dataset please cite the orginal authors:

```bibtex
@InProceedings{abdul-raouf_large_2024,
  title = 	 {Large Scale Mapping of Indoor Magnetic Field by Local and Sparse Gaussian Processes},
  author =       {Abdul-Raouf, Iad and Gay-Bellile, Vincent and Joly, Cyril and Bourgeois, Steve and Paljic, Alexis},
  booktitle = 	 CORL,
  pages = 	 {2104--2119},
  year = 	 {2024},
  volume = 	 {270},
  series = 	 {Proceedings of Machine Learning Research},
  publisher =    {PMLR},
  url = 	 {https://proceedings.mlr.press/v270/abdul-raouf25a.html},
  abstract = 	 {Magnetometer-based indoor navigation uses variations in the magnetic field to determine the robot’s location. For that, a magnetic map of the environment has to be built beforehand from a collection of localized magnetic measurements. Existing solutions built on sparse Gaussian Process (GP) regression do not scale well to large environments, being either slow or resulting in discontinuous prediction. In this paper, we propose to model the magnetic field of large environments based on GP regression. We first modify a deterministic training conditional sparse GP by accounting for magnetic field physics to map small environments efficiently. We then scale the model on larger scenes by introducing a local expert aggregation framework. It splits the scene into subdomains, fits a local expert on each, and then aggregates expert predictions in a differentiable and probabilistic way. We evaluate our model on real and simulated data and show that we can smoothly map a three-story building in a few hundred milliseconds.}
}
```
