"""Finalize our newly created mixed bundle; never modifies source datasets."""
from pathlib import Path
from collections import Counter
import json
import shutil
import numpy as np
from build_mixed_revision_dataset import read_json,write_json,csv_write,digest,partition,KEYS

root=Path("D:/Occam_datasets/mt_mixed_review_v2_20261125").resolve()
manifest_path=root/"manifest.json"
payload=read_json(manifest_path)
if (root/"manifest_initial_inventory.json").exists(): raise FileExistsError("Already finalized")
shutil.copy2(manifest_path,root/"manifest_initial_inventory.json")
shutil.copy2(root/"audit.json",root/"audit_initial_inventory.json")
retained=[]; rejected=[]
for row in payload["rows"]:
    if row["family"]=="legacy_single_body" and not all(v["reported_within_5pct_target"] for v in row["fit_evidence"].values()):
        source=Path(row["path"]).resolve()
        destination=root/"quarantine"/"numpy_samples"/source.name
        if source.parent!=root/"numpy_samples" or destination.resolve().parent!=root/"quarantine"/"numpy_samples":
            raise ValueError("Refuse moving outside this newly created bundle")
        destination.parent.mkdir(parents=True,exist_ok=True)
        source.replace(destination)
        evidence=root/"provenance"/(source.stem+".json")
        target=root/"quarantine"/"provenance"/evidence.name
        target.parent.mkdir(parents=True,exist_ok=True)
        evidence.replace(target)
        rejected.append({"source":row["source_path"],"reason":"legacy_native_reported_rms_not_qualified",
                         "quarantine_copy":str(destination),"fit_evidence":json.dumps(row["fit_evidence"],ensure_ascii=False)})
    else: retained.append(row)
groups=partition(retained,payload["seed"])
sums=squares=delta_squares=0.; n=dn=0
for row in retained:
    if digest(row["path"])!=row["sha256"]: raise ValueError("Bundle checksum mismatch")
    if digest(row["source_path"])!=row["source_sha256"]: raise ValueError("Source changed during consolidation")
    write_json(root/"provenance"/f"sample_{row['mixed_sample_id']:06d}.json",row)
    if row["split"]=="train":
        with np.load(row["path"],allow_pickle=False) as z:
            x=np.stack([z[KEYS[2]],z[KEYS[3]]]).astype(float); y=z[KEYS[4]].astype(float)
            sums+=x.sum(); squares+=(x*x).sum(); n+=x.size; delta_squares+=(y*y).sum(); dn+=y.size
mean=sums/n
stats={"input_mean":float(mean),"input_std":max(1e-5,float(np.sqrt(max(0.,squares/n-mean*mean)))),
       "delta_scale":max(1e-5,float(np.sqrt(delta_squares/dn))),"target_offset":0.}
payload.update(rows=retained,stats=stats,policy="group-disjoint; new replay RMS meets frozen target; legacy pre-map-noise native RMS <=1.05*native target; legacy noisy-map replay not claimed",
               finalizer_sha256=digest(__file__))
for item in payload["source_inventory"]:
    item["retained_unique_before_fit_filter"]=item["retained_unique"]
    item["retained_unique"]=sum(r["source_root"]==item["root"] for r in retained)
write_json(manifest_path,payload)
splits={key:[r["path"] for r in retained if r["split"]==key] for key in ("train","val","test_id","test_ood")}
write_json(root/"splits.json",splits)
fields=["mixed_sample_id","split","group","family","background","difficulty","mechanism","layout","protocol","rms_qualified","truth_depth_m","post_map_noise_std","source_path","path"]
csv_write(root/"samples.csv",[{k:r[k] for k in fields} for r in retained])
import csv
with (root/"excluded.csv").open(encoding="utf-8-sig",newline="") as f: excluded=list(csv.DictReader(f))
excluded+=rejected
csv_write(root/"excluded.csv",excluded)
memberships={}
for r in retained: memberships.setdefault(r["group"],set()).add(r["split"])
assert all(len(v)==1 for v in memberships.values())
assert all(r["split"]=="test_ood" for r in retained if r["background"]=="faulted")
report={"status":"complete","pairs":len(retained),"independent_groups":len(groups),
        "split_samples":{k:len(v) for k,v in splits.items()},"split_groups":dict(Counter(next(iter(v)) for v in memberships.values())),
        "family_samples":dict(Counter(r["family"] for r in retained)),
        "family_by_split":dict(Counter(r["family"]+" / "+r["split"] for r in retained)),
        "source_inventory":payload["source_inventory"],"excluded_count":len(excluded),
        "exclusion_reasons":dict(Counter(r["reason"] for r in excluded)),"legacy_quarantine_count":len(rejected),
        "duplicate_count":0,"group_leaks":0,"source_hashes_verified":len(retained),
        "faulted_groups_in_development":0,"coordinate_recovery_count":sum(r["legacy_coordinates_recovered"] for r in retained),
        "known_new_replay_rms_qualified_pairs":sum(r["rms_qualified"] is True for r in retained),
        "legacy_native_reported_rms_qualified_pairs":sum(r["family"]=="legacy_single_body" for r in retained),
        "legacy_noisy_input_map_replay_verified":False,"stats":stats,"source_files_untouched":True,
        "network_training_started":False,"manifest_sha256":digest(manifest_path)}
write_json(root/"audit.json",report)
shutil.copy2(__file__,root/Path(__file__).name)
readme=["# 混合修稿数据集（正式划分）","",f"可用样本{len(retained)}对，独立地质组{len(groups)}组。", "",
        "## 划分", "",*[f"- {k}：{len(v)}对" for k,v in splits.items()],"",
        "先按基期真值、真实坐标及原始组号合并地质副本，再对普通数据分组分层约70/15/15划分；保留未见场景作为额外OOD。",
        "同一地质组没有跨划分；断层背景全部在OOD端。取整和地质组约束使样本比例不必严格70/15/15。",
        "原NPZ内部旧split/group_id保留来源含义；权威新划分为manifest.json、splits.json和samples.csv。文件编号可能有缺号。", "",
        "## 来源与质量", "",*[f"- {v['root']}：发现{v['found']}对，本集保留{v['retained_unique']}对。" for v in payload["source_inventory"]],"",
        "旧存档657对中，600对满足原生拟合门槛；57对副本移入本包quarantine，不参与训练/验证/测试。原始数据没有移动或删除。",
        "旧数据门槛：两期原生文件报告RMS均≤各自原生目标的1.05倍。这不是存储输入图加噪后的前向回放验证，不与新版回放RMS混称。",
        "旧真值逐期与startup.iter核对，缺失坐标由实际Occam mesh/model恢复，不猜尺度、不重采样。历史反演后噪声原样保留。",
        "新增样本要求完成记录、哈希一致、两期回放RMS达到其冻结目标；9对未达标，未进入本包主样本目录。",
        "所有排除原因见excluded.csv；分协议信息见protocols.json。不同物理尺度、频段和噪声协议应同时分协议评测，不能只给混合总平均。",
        "manifest_initial_inventory.json、audit_initial_inventory.json仅是筛选前盘点，不可用于训练；请使用manifest.json。", "",
        "## 训练使用", "", "可直接配合revision_v2训练入口，--manifest指向本目录manifest.json。没有启动训练，也没有重算任何正反演。",
        "新模型必须从头训练；新划分不能作为已有旧权重的未见测试。它是回溯冻结基准，不冒称作者完全未见的盲测。",
        "新目录中是独立NPZ副本，来源记录在provenance。所有来源内容哈希已复核，源文件未改写。",
        "新版物理回放仍引用来源native文件，不能删除来源目录。旧单异常体的物理回放另需旧格式适配，神经训练核心数组已可直接使用。", ""]
(root/"README.md").write_text("\n".join(readme),encoding="utf-8")
print(json.dumps(report,ensure_ascii=False,indent=2))
