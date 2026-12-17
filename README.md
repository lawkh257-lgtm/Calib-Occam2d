# Calib-Occam2d

Calib 最终模型的核心代码、已整合数据集和实验记录。仓库里只有 `CalibratedAntisymmetricChangeNet`。U-Net、Siamese、TIMC、FAC-TIMC、Product、Leak 以及其他探索分支的网络代码没有放进来。

## 目录

- `code/`：推理、训练、评估和最终权重 `weights/calib_change_fieldshape_refine_v2.pt`。演示样本在 `code/data/demo/`。
- `dataset/integrated/`：混合数据集，1466 对 NPZ、冻结划分和清单。
- `dataset/generation_qc/`：这批数据的生成与筛选记录。
- `experiments/current_model/`：v16 三种子的权重和训练记录。其中的其他网络源码快照已去掉。
- `experiments/test_results/`：测试结果。
- `experiments/ablations/`：校准消融的结果文件，不含那些分支的网络源码。
- `experiments/index/`：实验状态和权重索引。

## 运行

```powershell
cd code
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\Run-Calib.ps1 -Mode Verify
```

主结构：

```text
delta = (m2 - m1) + 0.5 * [R(t1, t2) - R(t2, t1)]
```
