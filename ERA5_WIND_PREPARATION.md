# ERA5 wind interpolation preparation

**Status.** The official orbit and graph can be reconstructed before obtaining wind values. On the expected CDS grid, 50 of 9,088 held-out vertices lie beyond four hops of an observation. The NetCDF, its dimension ordering and wind values still need verification. The authors supply a retrieval recipe, without the file or a reference checksum. No local baseline fit, RMSE, NLPD or baseline timing is available. A CDS client check on this machine returned “Missing/incomplete configuration file” for `~/.cdsapirc`.

## Which experiment can be reproduced?

The conference paper describes wind velocity fields at about 0.1, 2 and 5 km, a 2.5° k-nearest-neighbour graph and 1,441 track locations. The released regression code defines a more specific, **scalar, single-field** benchmark. Replicate that code and label it accordingly. The paper's Figure 3(c–d) gives accuracy against walk count, not a wind timing baseline. [ICLR paper, Appendix C.6](https://openreview.net/pdf?id=89SQfLguNn) · [Pinned experiment notebooks and preparation](https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes/tree/274b7ee393ee516585552f053e9d4a9c6ad2222f/experiments/regression/wind_interpolation)

- **Field.** Global ERA5 monthly averaged reanalysis on pressure levels. The authors request both wind components, all 12 months of 2010, levels 500/800/1000 hPa, time selector 00:00, unarchived NetCDF. They take `u[0,0,:,:]` and `v[0,0,:,:]`. January 2010 is expected. The code names the slice “500” but never reads the level coordinate. Record the actual first pressure before attaching a level or altitude label. The target is the magnitude of the monthly mean horizontal wind vector in m/s. The satellite supplies sampling locations only. [Authors’ exact request](https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes/blob/274b7ee393ee516585552f053e9d4a9c6ad2222f/data/wind_interpolation/README.md)
- **Graph.** Take every tenth latitude and longitude starting at index zero. Node ID is latitude index × longitude count + longitude index. Connect the four grid neighbours, wrapping longitude only. Weights are unit-sphere great-circle distances, including the small numerical weights along the pole rows. Keep each longitude vertex at each pole. Symmetrize the adjacency and use the weighted symmetric normalized Laplacian L = I − D⁻¹ᐟ² A D⁻¹ᐟ². The adapter uses the upstream sparse form of that calculation.
- **Split and scaling.** The pinned Skyfield two-line elements generate 1,441 subpoints every minute from 2019-01-01 09:00 UTC through the next 09:00 inclusive. Upstream snaps latitude and longitude separately by absolute difference after reducing track longitudes modulo 360, then takes unique node IDs. Test on every other vertex. Center and scale speeds by the observed vertices' mean and population SD. The orbit date differs from the meteorological month.
- **Demo reproduction target.** The notebook uses GeneralGRF first, Gaussian likelihood and zero mean, seed 0 for NumPy and Torch, 10,000 walks/node, four sampler processes, halt probability .05, five terms (lengths 0–4), five unconstrained randomly initialized modulation coefficients, and 300 AdamW updates at .01 with default decay .01. The second, diffusion-shaped arm shares the sampled matrices and uses softplus beta and signal SD (both raw starts 1). Likelihood noise is learned from its library default. Graph and targets are float64; the notebook leaves default parameter dtype alone. Device is CUDA if available, otherwise CPU.
- **Figure sweep differs.** Both kernels, seeds 0–2, powers of two from 32 to 8192 walks/node, halt .1, five terms, 1000 AdamW updates at .01. No wind-specific wall-clock definition or timing column in the sweep. We designate the first GeneralGRF demo arm as the single baseline for this preparation.
- **Inference and scores.** Upstream disables Cholesky and preconditioning, uses CG tolerance .01, 64 trace samples and one Lanczos quadrature step. RMSE is in m/s, from the mean of 64 latent posterior draws. NLPD uses their diagonal sample variances in normalized units, without adding test observation noise. The sweep's declared 200 samples are unused. “LML” evaluates an MLL on training vertices in *evaluation mode* and multiplies by the training count; it is not the training-mode objective. Preserve these definitions for notebook parity. [Pinned core implementation](https://github.com/MatthewZhang473/Fast-Graph-GP/tree/268fff9a3724cdd480dce4b2946068d8211b4f30/src/grf_gp) · [Evaluation helper](https://github.com/MatthewZhang473/Graph-Random-Features-for-Scalable-Gaussian-Processes/blob/274b7ee393ee516585552f053e9d4a9c6ad2222f/experiments/utils.py)

|Saved upstream demo output only|LML|RMSE (m/s)|NLPD|
|---|---:|---:|---:|
|GeneralGRF|−341.3529|2.2377|1.1961|
|DiffusionGRF|−205.6600|2.3396|1.2552|

## Distance and integration measurements

We used the official graph and orbit routines on the expected global 0.25° CDS coordinates, downsampled to 73 × 144. The 10,512 vertices split into 1,424 observed and 9,088 test vertices. An unweighted multisource shortest-path calculation over the original adjacency gave a maximum distance of six hops.

|Strict distance threshold|Test vertices beyond|Fraction of all test vertices|
|---|---:|---:|
|4 hops|50|0.5502%|
|8 hops|0|0%|
|16 hops|0|0%|
|32 hops|0|0%|

For the existing degree-two root, the covariance degree is four. At those 50 vertices the test-to-train covariance is zero, so the posterior mean equals the prior mean (the observed mean speed after back-transformation). Being within four hops permits coupling but does not guarantee appreciable covariance. The adapter's 16 × 8 block of observed and held-out covariance entries agreed with an independent full-graph monomial calculation to 2.23e−16 absolute error. This check used no targets and fitted no parameters. The file-backed check repeats it using the actual GP inputs.

## Obtain the file and reproduce

Register or log in to CDS, manually accept the dataset terms on the download tab, and store the personal token locally as directed by CDS. The catalogue lists a CC-BY licence. Retain the dataset citation, DOI 10.24381/cds.6860a573, access date, request, file hash and selected coordinate metadata. A fresh export can verify the prescribed field but its bytes cannot be authenticated against the authors’ file from the filename alone. [CDS setup](https://cds.climate.copernicus.eu/how-to-api) · [ERA5 dataset and licence](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels-monthly-means?tab=download)

From the research repo root, use the README's pinned traffic environment/checkouts. These commands add wind-only packages in an ignored sibling environment. Use a fresh directory for a repeat download.

```sh
mkdir -p results/wind
uv venv --python results/traffic_env/bin/python results/wind/env
PY="$PWD/results/wind/env/bin/python"
SITE=$("$PY" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$PWD/results/traffic_env/lib/python3.12/site-packages" \
  "$PWD/results/traffic_upstream/Fast-Graph-GP/src" > "$SITE/traffic.pth"
uv pip install --python "$PY" --no-deps skyfield==1.55 sgp4==2.27 jplephem==2.24 \
  netCDF4==1.7.5.1.post1 cftime==1.6.6.1
uv pip install --python "$PY" cdsapi==0.7.7
"$PY" experiment_wind_prepare.py --geometry-only
UP="$PWD/results/traffic_upstream/experiments"
NC="$UP/data/wind_interpolation/aac1241c2ceff963a460829f1c68b132.nc"
# Run the exact Python request from the pinned authors' Markdown in a fresh directory.
mkdir results/wind/download
(cd results/wind/download && sed -n '/^```$/,/^```$/{ /^```$/d; p; }' \
  "$UP/data/wind_interpolation/README.md" | "$PY")
# Put the one delivered NetCDF at the notebook's expected path.
test ! -e "$NC" && cp results/wind/download/*.nc "$NC"
"$PY" experiment_wind_prepare.py --netcdf "$NC"
```

After successful metadata, target and split verification, execute the saved demo from its own directory in a fresh process through the GeneralGRF cell only. This preserves RNG order and notebook defaults. The official notebook explicitly densifies its 10,512-square adjacency and normalization matrices; allow for multiple roughly 843 MiB float64 arrays. Record machine, package versions, completion status, warnings and the external elapsed time (includes imports, preparation, sampling, training and scoring).

```sh
(cd "$UP/experiments/regression/wind_interpolation" && \
  /usr/bin/time -p "$PY" - <<'PYCODE'
import json
from pathlib import Path
cells = json.loads(Path("demo.ipynb").read_text())["cells"]
source = []
for cell in cells:
    code = "".join(cell["source"])
    if cell["cell_type"] == "markdown" and "## Diffusion GRF" in code:
        break
    if cell["cell_type"] == "code":
        source.extend(line for line in code.splitlines() if not line.startswith("%"))
exec(compile("\n".join(source), "demo.ipynb", "exec"))
PYCODE
)
```

## Proposed final comparison, after baseline review

Freeze one existing degree-two polynomial and one GeneralGRF setting (the reproduced demo), the exact file and split, and one seed before scoring. Use the identical training targets and training-only normalization. Preserve the upstream scores separately. For a fair point-prediction comparison, score each fitted kernel's conditional mean using the same verified solve tolerance, report overall raw RMSE and descriptive RMSE inside/beyond four hops, and state the size of the far subgroup. Record preparation, feature generation, training, and prediction wall time separately plus standalone total on the same hardware. This is one spatial mask on one monthly field. No polynomial fit or final comparison has been run.
