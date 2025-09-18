AI Recognition Pipeline for Perineuronal Nets (PNNs)

This folder contains a self-contained inference pipeline adapted from and inspired by `counting_perineuronal_nets`. We gratefully acknowledge their work and base our usage and structure on that repository. If you use this code, please also cite/credit the original authors of `counting_perineuronal_nets`.

Reference repository: `counting_perineuronal_nets`

Environment (Conda)
- Python: 3.13
- Create and activate environment:
```
conda create -n env_cp38_pnnAI python==3.8 -y
conda activate env_cp38_pnnAI
# then install project requirements
pip install -r requirements.txt  # if you maintain one here
```
Notes:
- Ensure CUDA/PyTorch versions match your system if using GPU.
- Input images must be 8-bit TIFFs. If your images are 16-bit or floating point, convert to 8-bit before running the pipeline (e.g., percentile scaling). The models assume 8-bit style intensity distribution.

Folder layout (key parts)
- code/
  - predict.py: Run model inference on one or more images; can optionally rescore detections.
  - _pipeline_generateLoc_onlyRemainXY.py: Batch over a directory of `.tif` files, call `predict.py`, and write CSV outputs containing only `x,y`.
  - draw_predictions.py or draw_predictions_withoutScore.py: Visualize predicted points on the image.
- Copied runtime dependencies from the main project:
  - datasets/, methods/, models/, utils/, and utils.py (co-located in code/ as needed by predict.py).
- src/ (if present): model checkpoints and demo data paths used by examples in this folder.

Typical workflow
1) Prepare data
   - Place 8-bit `.tif` images into an input directory.
   - Filenames ending with `-C1.tif` are processed by the PNN model; `-C2.tif` by the PV model.
2) Batch inference to CSV (only x,y retained)
```
python code/_pipeline_generateLoc_onlyRemainXY.py \
  --input_dir /path/to/tifs \
  --output_dir /path/to/out \
  --pnn_model /path/to/pnn_run/ \
  --pv_model /path/to/pv_run/ \
  --pnn_score '' \
  --pv_score '' \
  --device cuda:0 \
  --batch_size 8 \
  --threshold 0.0
```
3) Visualize
```
python code/draw_predictions.py \
  -prediction_file /path/to/out/some-image-cells_C1.csv \
  -r /path/to/tifs \
  -o /path/to/plots
```

Notes
- Threshold (`--threshold`) influences how many detections are retained; lower values increase sensitivity.
- Rescoring (`--pnn_score`, `--pv_score`) can be disabled by passing an empty string as in the example above.
- Make sure the checkpoint directories contain `best.pth` (or compatible naming) and a `.hydra/config.yaml` file from training.

Attribution
We build upon and reference `counting_perineuronal_nets`. Please cite the original repository and authors when using or publishing results produced with this pipeline.

