AI 识别管线（PNNs 识别）

本目录包含一个基于 `counting_perineuronal_nets` 项目改造的推理（预测）管线。我们在此对该仓库及作者表示感谢；如您使用本目录代码，请同时引用/致谢原始仓库 `counting_perineuronal_nets`。

参考仓库：`counting_perineuronal_nets`

环境（Conda）
- Python：3.13
- 创建并激活环境：
```
conda create -n env_cp38_pnnAI python==3.8 -y
conda activate env_cp38_pnnAI
# 然后安装依赖
pip install -r requirements.txt  # 若本目录维护该文件
```
注意：
- 若使用 GPU，请确保 CUDA/PyTorch 版本与系统匹配。
- 输入图片需要为 8-bit 的 TIFF。如果是 16-bit 或浮点图像，请先转换为 8-bit（如使用分位数拉伸/线性缩放等）。模型假设 8-bit 强度分布。

目录结构（关键部分）
- code/
  - predict.py：对单张或多张图像进行模型推理；可选执行重打分。
  - _pipeline_generateLoc_onlyRemainXY.py：批量遍历 `.tif`，调用 `predict.py`，输出仅包含 `x,y` 的 CSV。
  - draw_predictions.py / draw_predictions_withoutScore.py：把预测点可视化到图像上。
- 运行时依赖（从主项目拷贝）：
  - datasets/、methods/、models/、utils/ 以及 utils.py（与 predict.py 位于同级 code/ 下）。
- src/（如存在）：放置模型权重、示例数据等。

典型流程
1) 准备数据：
   - 将 8-bit `.tif` 放入输入目录。
   - 以 `-C1.tif` 结尾的文件由 PNN 模型处理；`-C2.tif` 结尾由 PV 模型处理。
2) 批量推理并输出 CSV（仅保留 x,y）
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
3) 可视化
```
python code/draw_predictions.py \
  -prediction_file /path/to/out/some-image-cells_C1.csv \
  -r /path/to/tifs \
  -o /path/to/plots
```

说明
- `--threshold` 越低，召回越高（保留更多检测）。
- 将 `--pnn_score` 或 `--pv_score` 设为空字符串可禁用重打分。
- 模型权重目录需包含 `best.pth`（或兼容命名）以及训练产生的 `.hydra/config.yaml`。

致谢/引用
本目录的实现参考并基于 `counting_perineuronal_nets`。使用或发布相关结果时，请引用并致谢原项目与作者。

