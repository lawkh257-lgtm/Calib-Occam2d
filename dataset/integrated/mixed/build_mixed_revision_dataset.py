"""Materialize a new group-disjoint mixed dataset without modifying any source."""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import shutil
import numpy as np
from timelapse_core_v3 import readMODEL
from mt_revision_native import read_parameters

ROOT=Path(__file__).resolve().parent
KEYS=("t1_model_log10rho","t2_model_log10rho","t1_inversion_log10rho","t2_inversion_log10rho","delta_model_log10rho")
DEFAULT_SOURCES=[
 "D:/Occam_datasets/paper_w2s1_cloud_20261008/raw/strong",
 "D:/Occam_datasets/paper_w2s1_cloud_20261008/raw/weak",
 "D:/Occam_datasets/mt_revision_fast40_s15f20_v1",
 "D:/Occam_datasets/mt_revision_quality40_s15f20_v1",
 "D:/Occam_datasets/mt_revision_quality160_s15f20_v1",
 "D:/Occam_datasets/mt_revision_quality1000_s15f20_v1",
 "D:/Occam_datasets/mt_quality_v1_bounded_smoke"]


def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def digest(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def arrays_digest(arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a,dtype="<f4")
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()
def csv_write(path,rows):
    if not rows: return
    with Path(path).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def native_geometry(folder):
    model=readMODEL(folder/"occam.model")
    text=(folder/"occam.mesh").read_text(encoding="utf-8").splitlines()
    header=list(map(int,text[1].split())); nx,nz=header[1]-1,header[2]-1
    tokens=" ".join(text[2:]).split()
    widths=np.array([float(s) for s in tokens[:nx]])
    heights=np.array([float(s) for s in tokens[nx:nx+nz]])
    if model["nrcol"][:20]!=[64]*20 or len(set(tuple(r) for r in model["columns"][:20]))!=1:
        raise ValueError("Legacy core is not one consistent native 20x64 block layout")
    columns=np.asarray(model["columns"][0],dtype=int)
    if columns.sum()!=nx or sum(model["irz"])!=nz:
        raise ValueError("Native mesh/model dimensions differ")
    edges=np.r_[0,np.cumsum(widths)]
    # Binding offset is the right boundary of the first model column.
    origin=model["bndofs"]-widths[:columns[0]].sum()
    x=origin+edges[np.r_[0,np.cumsum(columns)]]
    z=np.r_[0,np.cumsum(heights)][np.r_[0,np.cumsum(model["irz"][:20])]]
    return x,z,{"model":str(folder/"occam.model"),"model_sha256":digest(folder/"occam.model"),
                "mesh":str(folder/"occam.mesh"),"mesh_sha256":digest(folder/"occam.mesh"),
                "method":"aggregate actual native mesh widths/heights using MODEL columns/irz and binding offset"}


def inspect(source,path,config):
    rp=source/"records"/(path.stem+".json")
    if (source/"records").exists() and not rp.exists(): raise ValueError("incomplete_no_completion_record")
    record=read_json(rp) if rp.exists() else None
    original_sha=digest(path)
    if record and record["sample_sha256"]!=original_sha: raise ValueError("sample_hash_mismatch")
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    if bool(arrays.get("target_is_placeholder",False)) or not bool(arrays.get("field_has_ground_truth",True)):
        raise ValueError("no_true_synthetic_label")
    if any(k not in arrays or arrays[k].shape!=(20,64) or not np.isfinite(arrays[k]).all() for k in KEYS):
        raise ValueError("invalid_core_array_contract")
    np.testing.assert_allclose(arrays[KEYS[1]]-arrays[KEYS[0]],arrays[KEYS[4]],atol=1e-6,rtol=1e-5)
    desc=record["descriptor"] if record else {}
    native={}; coordinate_evidence=None; legacy=record is None
    fits={}
    if legacy:
        index=int(arrays.get("model_idx",int(path.stem.split("_")[-1])))
        for epoch in (1,2):
            base=source/"work_dirs"/f"sequence_{index:04d}"/f"timestep_{epoch}"
            folder=base/"inversion"
            x,z,evidence=native_geometry(folder)
            _,truth=read_parameters(base/"startup.iter")
            np.testing.assert_allclose(truth[:1280].reshape(20,64),arrays[f"t{epoch}_model_log10rho"],atol=3e-6,rtol=0)
            if epoch==1: arrays["x_edges_m"],arrays["z_edges_m"],coordinate_evidence=x,z,evidence
            else:
                np.testing.assert_array_equal(x,arrays["x_edges_m"]); np.testing.assert_array_equal(z,arrays["z_edges_m"])
            iterations=[p for p in folder.glob("both*.iter") if re.fullmatch(r"both\d+\.iter",p.name)]
            if not iterations: raise ValueError("legacy_native_iteration_missing")
            selected=max(iterations,key=lambda p:int(re.search(r"both(\d+)",p.name)[1]))
            fields,_=read_parameters(selected)
            rms=float(fields.get("misfit value","nan"))
            if not np.isfinite(rms): raise ValueError("legacy_reported_rms_missing")
            target=float(fields.get("target misfit",1.))
            fits[str(epoch)]={"native_reported_rms":rms,"native_target":target,
                             "reported_within_5pct_target":rms<=target*1.05,
                             "note":"native pre-map-noise misfit, NOT replay of the stored noisy input map"}
            native[str(epoch)]={"startup":str(base/"startup.iter"),"selected_iter":str(selected),"inverse":str(folder)}
        qualified=None
        family="legacy_single_body"
        background="legacy_uniform" if np.mean(np.abs(arrays[KEYS[0]]-2)<1e-6)>.5 else "legacy_other"
        difficulty="unassessed"
    else:
        if not all(f["target_reached"] and f["replay"]["weighted_rms"]<=f.get("target_rms",1.05) for f in record["fits"].values()):
            raise ValueError("new_pair_rms_not_qualified")
        qualified=True; family="revision_multiscene"
        background=desc["background"]; difficulty=desc.get("difficulty","unassessed")
        fits={k:{"replay_rms":v["replay"]["weighted_rms"],"target":v.get("target_rms",1.05)} for k,v in record["fits"].items()}
    x,z=arrays["x_edges_m"],arrays["z_edges_m"]
    if x.shape!=(65,) or z.shape!=(21,) or not np.all(np.diff(x)>0) or not np.all(np.diff(z)>0):
        raise ValueError("invalid_physical_coordinates")
    base_hash=arrays_digest([arrays[KEYS[0]],x,z])
    pair_hash=arrays_digest([*[arrays[k] for k in KEYS],x,z])
    regime=str(arrays.get("dataset_regime","unknown"))
    noise=float(arrays.get("inversion_noise_std",0.))
    geometry_hash=arrays_digest([x,z])
    protocol_spec={"family":family,"geometry":geometry_hash,"regime":regime,"post_map_noise_std":noise,
                   "acquisition_config":{k:config.get(k) for k in ["num_sites","num_frequencies","max_frequency_hz","min_frequency_hz",
                      "rho_error_floor","phase_error_floor_deg","obs_logrho_std","obs_phase_std_deg","obs_static_shift_std"]}}
    protocol=hashlib.sha256(json.dumps(protocol_spec,sort_keys=True).encode()).hexdigest()
    requested_ood=desc.get("split")=="test_ood" or background=="faulted"
    alias=str(arrays.get("group_id",""))
    row={"source_path":str(path.resolve()),"source_root":str(source),"source_sha256":original_sha,
         "family":family,"protocol":protocol,"protocol_spec":protocol_spec,"base_hash":base_hash,"pair_hash":pair_hash,
         "original_group_id":alias,"alias_namespace":"legacy" if legacy else config.get("signature_namespace",str(source)),
         "previous_split":desc.get("split","legacy_original_pool"),"ood_reserved":requested_ood,
         "ood_axis":desc.get("ood_axis","both" if requested_ood else "none"),"background":background,
         "difficulty":difficulty,"mechanism":desc.get("mechanism",str(arrays.get("change_mechanism","legacy_perturbation"))),
         "layout":desc.get("layout","single"),"rms_qualified":qualified,"fit_evidence":fits,
         "record":str(rp) if record else None,"record_sha256":digest(rp) if record else None,
         "legacy_coordinates_recovered":legacy,"coordinate_evidence":coordinate_evidence,"legacy_native_sources":native,
         "truth_depth_m":float(z[-1]),"post_map_noise_std":noise}
    return row,arrays if legacy else None


class Union:
    def __init__(self): self.parent={}
    def find(self,key):
        self.parent.setdefault(key,key)
        if self.parent[key]!=key: self.parent[key]=self.find(self.parent[key])
        return self.parent[key]
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.parent[max(a,b)]=min(a,b)


def partition(rows,seed):
    union=Union()
    for row in rows:
        base="base:"+row["base_hash"]
        union.find(base)
        if row["original_group_id"]:
            union.join(base,"alias:"+row["alias_namespace"]+":"+row["original_group_id"])
    groups=defaultdict(list)
    for row in rows:
        row["group"]=hashlib.sha256(union.find("base:"+row["base_hash"]).encode()).hexdigest()
        groups[row["group"]].append(row)
    strata=defaultdict(list)
    for group,members in groups.items():
        if any(r["ood_reserved"] for r in members):
            for r in members: r["split"]="test_ood"
        else:
            tags=tuple(sorted({(r["family"],r["background"],r["difficulty"]) for r in members}))
            strata[tags].append(group)
    rng=np.random.default_rng(seed)
    for tags,values in sorted(strata.items()):
        values=list(rng.permutation(sorted(values)))
        n=len(values); exact=np.array([.7,.15,.15])*n; counts=np.floor(exact).astype(int)
        order=np.argsort(-(exact-counts),kind="stable")
        for i in order[:n-int(counts.sum())]: counts[i]+=1
        if n>=3:
            for i in (1,2):
                if counts[i]==0: counts[0]-=1; counts[i]+=1
        a,b=int(counts[0]),int(counts[0]+counts[1])
        for i,group in enumerate(values):
            split="train" if i<a else "val" if i<b else "test_id"
            for row in groups[group]: row["split"]=split
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",nargs="+",default=DEFAULT_SOURCES)
    parser.add_argument("--output",default="D:/Occam_datasets/mt_mixed_review_v2_20261125")
    parser.add_argument("--seed",type=int,default=20261125)
    args=parser.parse_args(); output=Path(args.output).resolve()
    if output.exists(): raise FileExistsError("New dataset directory must not exist")
    output.mkdir(parents=True); (output/"numpy_samples").mkdir(); (output/"provenance").mkdir()
    excluded=[]; inventory=[]; candidates=[]; derived={}; duplicates=[]; seen={}
    for source in map(lambda p:Path(p).resolve(),args.sources):
        folder=source/"numpy_samples"
        paths=sorted(folder.glob("sample_*.npz"))
        package=read_json(source/"generation_config.json") if (source/"generation_config.json").exists() else {}
        config=package.get("config",{}).copy(); config["signature_namespace"]=package.get("signature",str(source))
        accepted=0
        for index,path in enumerate(paths,1):
            try:
                row,arrays=inspect(source,path,config)
                if row["pair_hash"] in seen:
                    canonical=seen[row["pair_hash"]]
                    duplicates.append({"source":str(path),"kept_source":canonical["source_path"],"reason":"identical five core arrays and physical coordinates"})
                    if row["ood_reserved"]: canonical["ood_reserved"]=True
                    continue
                seen[row["pair_hash"]]=row; candidates.append(row)
                if arrays is not None: derived[row["pair_hash"]]=arrays
                accepted+=1
            except Exception as error:
                excluded.append({"source":str(path),"reason":str(error)})
            if index%100==0: print(f"[SCAN] {source.name}: {index}/{len(paths)}",flush=True)
        inventory.append({"root":str(source),"found":len(paths),"retained_unique":accepted})
        print(f"[SOURCE] {source}: {len(paths)} files, {accepted} unique valid",flush=True)
    if not candidates: raise ValueError("No valid data")
    groups=partition(candidates,args.seed)
    train_sum=train_squares=target_squares=0.; train_n=target_n=0; manifest=[]
    for index,row in enumerate(candidates,1):
        path=output/"numpy_samples"/f"sample_{index:06d}.npz"
        arrays=derived.pop(row["pair_hash"],None)
        if arrays is not None:
            arrays.update(coordinate_provenance_json=np.array(json.dumps(row["coordinate_evidence"],ensure_ascii=False)),
                          original_npz_sha256=np.array(row["source_sha256"]))
            np.savez_compressed(path,**arrays)
        else: shutil.copy2(row["source_path"],path)
        file_sha=digest(path)
        item={**row,"path":str(path),"sha256":file_sha,"mixed_sample_id":index,"normalization_source":"train_only"}
        manifest.append(item)
        write_json(output/"provenance"/f"sample_{index:06d}.json",item)
        if row["split"]=="train":
            with np.load(path,allow_pickle=False) as z:
                x=np.stack([z[KEYS[2]],z[KEYS[3]]]).astype(float); y=z[KEYS[4]].astype(float)
                train_sum+=x.sum(); train_squares+=(x*x).sum(); train_n+=x.size
                target_squares+=(y*y).sum(); target_n+=y.size
        if index%200==0: print(f"[MATERIALIZE] {index}/{len(candidates)}",flush=True)
    mean=train_sum/train_n
    stats={"input_mean":mean,"input_std":max(1e-5,float(np.sqrt(max(0.,train_squares/train_n-mean*mean)))),
           "delta_scale":max(1e-5,float(np.sqrt(target_squares/target_n))),"target_offset":0.}
    payload={"version":"review_v2","dataset_name":output.name,"seed":args.seed,"resplit":True,"evaluation_only":False,
             "stats":stats,"rows":manifest,"policy":"group-disjoint mixed protocols; no physical resampling; new native replay RMS qualified; legacy native-reported fit tagged separately",
             "source_inventory":inventory,"builder_sha256":digest(__file__)}
    write_json(output/"manifest.json",payload)
    splits={key:[r["path"] for r in manifest if r["split"]==key] for key in ("train","val","test_id","test_ood")}
    write_json(output/"splits.json",splits)
    csv_write(output/"samples.csv",[{k:r[k] for k in ["mixed_sample_id","split","group","family","background","difficulty","mechanism","layout","protocol","rms_qualified","truth_depth_m","post_map_noise_std","source_path","path"]} for r in manifest])
    csv_write(output/"excluded.csv",excluded); csv_write(output/"duplicates.csv",duplicates)
    protocol_specs={r["protocol"]:r["protocol_spec"] for r in manifest}; write_json(output/"protocols.json",protocol_specs)
    memberships=defaultdict(set)
    for row in manifest: memberships[row["group"]].add(row["split"])
    if any(len(v)>1 for v in memberships.values()): raise AssertionError("Group leakage")
    if any(r["background"]=="faulted" and r["split"]!="test_ood" for r in manifest): raise AssertionError("Structural OOD leakage")
    for row in manifest:
        if digest(row["path"])!=row["sha256"]: raise AssertionError("Materialized checksum mismatch")
    report={"status":"complete","pairs":len(manifest),"independent_groups":len(groups),
            "split_samples":{k:len(v) for k,v in splits.items()},
            "split_groups":dict(Counter(next(iter(v)) for v in memberships.values())),
            "family_samples":dict(Counter(r["family"] for r in manifest)),
            "family_by_split":dict(Counter(r["family"]+" / "+r["split"] for r in manifest)),
            "excluded_count":len(excluded),"exclusion_reasons":dict(Counter(r["reason"] for r in excluded)),
            "duplicate_count":len(duplicates),"group_leaks":0,"faulted_groups_in_development":0,
            "legacy_native_rms_unmet_pairs":sum(r["family"]=="legacy_single_body" and not all(f["reported_within_5pct_target"] for f in r["fit_evidence"].values()) for r in manifest),
            "known_new_rms_qualified_pairs":sum(r["rms_qualified"] is True for r in manifest),
            "coordinate_recovery_count":sum(r["legacy_coordinates_recovered"] for r in manifest),"stats":stats,
            "source_files_untouched":True,"network_training_started":False,
            "notes":["Group counts, not pixel counts, govern the 70/15/15 ID split; reserved OOD is additional.",
                     "Legacy input maps retain their historic post-inversion noise. Legacy native RMS is not a replay of those noisy maps.",
                     "This retrospectively frozen benchmark is for NEW from-scratch models, not an unseen test for old checkpoints.",
                     "Legacy native replay needs its explicit adapter; core neural training is compatible immediately."]}
    write_json(output/"audit.json",report)
    shutil.copy2(__file__,output/Path(__file__).name)
    lines=["# 混合修稿数据集", "",f"样本{len(manifest)}对，独立地质组{len(groups)}组。", "",
           "## 划分", "",*[f"- {k}：{len(v)}对" for k,v in splits.items()],"",
           "训练/验证/同分布测试按独立地质组约70/15/15划分，保留原未见场景及断层组作为额外OOD；小分层取整会偏离比例。",
           "同一基期模型、同一原始组号及跨目录重复地质副本不会跨划分。训练统计只取train。",
           "原NPZ内部split/group_id保持来源含义；新的唯一权威划分是manifest.json和splits.json，不按源文件内部旧标记训练。", "",
           "## 来源与质量", "",*[f"- {v['root']}：发现{v['found']}，保留唯一有效{v['retained_unique']}。" for v in inventory],"",
           "新增样本须有完成记录、哈希一致、两期回放RMS达到其冻结目标；未达标/损坏原因见excluded.csv。",
           "旧单异常体真实标签逐期核对startup.iter，物理坐标由实际Occam mesh/model恢复，没有猜尺度或重采样。",
           "旧数据的原始反演后噪声不删除，历史原生拟合RMS单独记录；它不等于加噪输入图的前向回放RMS。",
           "不同频段、物理尺度和噪声协议保留protocol标签，必须同时分协议报告结果，不能只给混合总平均。",
           "无法定位的原C盘完整旧目录没有编造补齐；本数据集纳入的是本机可验证旧存档。", "",
           "## 使用", "", "可直接使用revision_v2训练，--manifest指向本目录manifest.json。",
           "这是新模型从头重训的回溯划分，不可用已有旧权重声称新测试独立。没有启动训练，也没有重算任何正反演。",
           "源文件全部保留；新目录包含独立NPZ副本、来源记录和审计表。物理回放仍引用新样本原始native工作目录，不要删除来源。",
           "旧单异常体物理回放还需适配旧原生工作目录；神经训练所需核心数组与坐标已经统一。", ""]
    (output/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__": main()
