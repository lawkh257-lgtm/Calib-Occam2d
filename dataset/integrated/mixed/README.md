# 混合修稿数据集（正式划分）

可用样本1466对，独立地质组1465组。

## 划分

- train：1018对
- val：225对
- test_id：211对
- test_ood：12对

先按基期真值、真实坐标及原始组号合并地质副本，再对普通数据分组分层约70/15/15划分；保留未见场景作为额外OOD。
同一地质组没有跨划分；断层背景全部在OOD端。取整和地质组约束使样本比例不必严格70/15/15。
原NPZ内部旧split/group_id保留来源含义；权威新划分为manifest.json、splits.json和samples.csv。文件编号可能有缺号。

## 来源与质量

- D:\Occam_datasets\paper_w2s1_cloud_20261008\raw\strong：发现347对，本集保留310对。
- D:\Occam_datasets\paper_w2s1_cloud_20261008\raw\weak：发现310对，本集保留290对。
- D:\Occam_datasets\mt_revision_fast40_s15f20_v1：发现40对，本集保留39对。
- D:\Occam_datasets\mt_revision_quality40_s15f20_v1：发现40对，本集保留39对。
- D:\Occam_datasets\mt_revision_quality160_s15f20_v1：发现91对，本集保留85对。
- D:\Occam_datasets\mt_revision_quality1000_s15f20_v1：发现703对，本集保留702对。
- D:\Occam_datasets\mt_quality_v1_bounded_smoke：发现1对，本集保留1对。

旧存档657对中，600对满足原生拟合门槛；57对副本移入本包quarantine，不参与训练/验证/测试。原始数据没有移动或删除。
旧数据门槛：两期原生文件报告RMS均≤各自原生目标的1.05倍。这不是存储输入图加噪后的前向回放验证，不与新版回放RMS混称。
旧真值逐期与startup.iter核对，缺失坐标由实际Occam mesh/model恢复，不猜尺度、不重采样。历史反演后噪声原样保留。
新增样本要求完成记录、哈希一致、两期回放RMS达到其冻结目标；9对未达标，未进入本包主样本目录。
所有排除原因见excluded.csv；分协议信息见protocols.json。不同物理尺度、频段和噪声协议应同时分协议评测，不能只给混合总平均。
manifest_initial_inventory.json、audit_initial_inventory.json仅是筛选前盘点，不可用于训练；请使用manifest.json。

## 训练使用

可直接配合revision_v2训练入口，--manifest指向本目录manifest.json。没有启动训练，也没有重算任何正反演。
新模型必须从头训练；新划分不能作为已有旧权重的未见测试。它是回溯冻结基准，不冒称作者完全未见的盲测。
新目录中是独立NPZ副本，来源记录在provenance。所有来源内容哈希已复核，源文件未改写。
新版物理回放仍引用来源native文件，不能删除来源目录。旧单异常体的物理回放另需旧格式适配，神经训练核心数组已可直接使用。
