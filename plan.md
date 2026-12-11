# Plan: 在 LlamaFactory 中嵌入 compcheck/datastates checkpoint 引擎（coalition_save / split_load）

## 1. 目标

在 LlamaFactory 的 YAML 里加与 DeepSpeed bench 相同的配置：

```yaml
deepspeed: examples/deepspeed/ds_z3_config.json
checkpoint_engine: compcheck        # 新增 key（= deepspeed CLI 的 --checkpoint_engine compcheck）
async_load: false                   # classic 同步路径
```

效果：训练中每次 save_checkpoint 走 `CasyncEngine.save → ckpt_engine.coalition_save`；
load/resume 走 `CasyncEngine.load → ckpt_engine.split_load`。

## 2. 现状结论（已读代码确认）

- 本环境 site-packages 的 deepspeed 0.18.2 已是打补丁版本：
  `deepspeed/runtime/checkpoint_engine/casync_checkpoint_engine.py`、
  `datastates_checkpoint_engine.py`、`deepspeed/datastates/config.py` 均存在，
  且 `datastates` 包可 import（含编译好的 .so）。
- 引擎选择链（无需改动）：
  `DeepSpeedEngine._configure_checkpointing`（engine.py:1143）
  → `create_checkpoint_engine`（checkpoint_engine/utils.py:15）
  → ds config 有 `casync_ckpt` 键 → `datastates_config.enabled_casync=True`
  （datastates/config.py:26）→ `CasyncEngine`（casync_checkpoint_engine.py:48）。
  `datastates_ckpt` 键则选 `DataStatesCheckpointEngine`（注意 utils.py 先查
  `enabled`，两键同存时 datastates 优先）。
- CasyncEngine 行为（casync_checkpoint_engine.py:70-84）：
  - `save(state_dict, path, plain=False)`：plain=False → `coalition_save`；plain=True → `save_`
  - `load(path, map_location)`：路径含 `optim_states_plain` → plain `load`；否则 → `split_load`
  - `is_decoupled() = True`：save 只是入队，**必须显式 commit/wait 才真正落盘**
- transformers 侧的接入点（4.57.3，无需改）：
  - 保存：`Trainer._save_optimizer_and_scheduler`（trainer.py:3452）→
    `self.model_wrapped.save_checkpoint(output_dir)`（所有 rank 都调用）→
    engine `_save_checkpoint`/`_save_zero_checkpoint` → `checkpoint_engine.save(...)`
    → coalition_save。
  - 加载：`deepspeed_load_checkpoint`（integrations/deepspeed.py:485）→
    `engine.load_checkpoint(load_optimizer_states=True, ...)` → `checkpoint_engine.load(...)`
    → split_load。**classic（async=0）路径无需任何 LlamaFactory 改动。**
- `HfTrainerDeepSpeedConfig` 接受路径或 dict（accelerate/utils/deepspeed.py:136），
  未知键 `casync_ckpt`/`async_load`/`hot_weights` 会原样透传给 `deepspeed.initialize`，
  不会报错（需在验证步骤再确认一次）。

## 3. 改动清单（LlamaFactory 侧）

### A. `src/llamafactory/hparams/training_args.py` — 新增参数字段

给 `TrainingArguments` 增加一个 mixin（或直接加字段），让 HfArgumentParser 接受
YAML 里的新 key（否则 parse_dict 会因未知 key 报错）：

```python
checkpoint_engine: str | None = None      # "compcheck" | "datastates" | None
async_load: bool = False                  # 顶层 async_load
hot_weights: bool = False                 # 顶层 hot_weights
host_cache_size: int = 10                 # casync_ckpt 子键（默认值对齐 bench）
error_bound: float = 0.001
overlap_reserve_mb: int = 10000
stage_requirement_mb: int = 2850
```

### B. `src/llamafactory/hparams/parser.py` — 注入 ds config

在 `get_train_args` 的 post-process 段（约 611 行 "Post-process training arguments" 处）新增：

```python
if training_args.deepspeed and training_args.checkpoint_engine in ("compcheck", "datastates"):
    _inject_checkpoint_engine_config(training_args)
```

实现 `_inject_checkpoint_engine_config`：
1. `json.load` 读 `training_args.deepspeed` 指向的 ds JSON（保留原有 zero/bf16 等键）；
2. `compcheck → casync_ckpt`，`datastates → datastates_ckpt`，写入
   `{host_cache_size, error_bound, overlap_reserve_mb, stage_requirement_mb}`；
3. `async_load=True` → 顶层 `"async_load": true`；`hot_weights=True` → 顶层 `"hot_weights": true`；
4. dump 到 `os.path.join(training_args.output_dir, f"ds_config_{engine}.json")`
   （`os.makedirs(exist_ok=True)`，多 rank 写同名同内容文件无害）；
5. `training_args.deepspeed = merged_json_path`（发生在 Trainer 初始化之前，
   `HfTrainerDeepSpeedConfig` 届时读到完整配置）。

### C. `src/llamafactory/train/trainer_utils.py` — commit 助手

```python
def commit_checkpoint_engine(trainer) -> None:
    model_wrapped = getattr(trainer, "model_wrapped", None)
    ckpt_engine = getattr(model_wrapped, "checkpoint_engine", None)
    if ckpt_engine is not None and ckpt_engine.is_decoupled():
        # decoupled 引擎必须显式排空队列 + fsync，否则 checkpoint 不完整
        commit = getattr(model_wrapped, "_commit_decoupled_checkpoint", None)
        if commit is not None:
            commit()                      # 写 latest + barrier
        else:
            ckpt_engine.wait(True)        # CasyncEngine.wait(persist=True)
```

### D. trainer 子类覆盖 `_save_checkpoint` — save 后 commit

所有 rank 都会进 `_save_checkpoint`（`DefaultFlowCallback` 不按 rank 过滤），
deepspeed 侧 commit 内含 barrier，安全。

- `src/llamafactory/train/sft/trainer.py`：`CustomSeq2SeqTrainer._save_checkpoint`
  → `super()._save_checkpoint(model, trial)` 之后 `commit_checkpoint_engine(self)`。
- `src/llamafactory/train/pt/trainer.py`：`CustomTrainer` 同样处理。
- （可选，二期）dpo/rm/kto 等 trainer 同模式接入。

### E. 示例 YAML：`examples/dpu/qwen3_lora_sft_compcheck.yaml`

复制 `qwen3_lora_sft_ds3_ckpt.yaml`，仅改：

```yaml
deepspeed: examples/deepspeed/ds_z3_config.json
checkpoint_engine: compcheck
async_load: false
save_steps: 200
save_total_limit: 3
save_only_model: false
```

### F. 环境前置（非代码，部署时校验）

1. 运行 env 的 deepspeed 必须是带 `casync_checkpoint_engine.py` / `datastates/config.py`
   与补丁 `engine.py` 的版本（本机 xia-dev 已具备）；
2. `datastates` 包可 import（含 `datastates_core_py` 的 .so）；
3. 冒烟：`python -c "from datastates import CheckpointEngine; from deepspeed.runtime.checkpoint_engine.casync_checkpoint_engine import CasyncEngine"`。

## 4. 不改的部分（结论）

- load 路径：classic `load_checkpoint` → `split_load` 由 deepspeed 引擎自身完成，
  transformers 调用链不变。
- `trainer.save_model()`（最终 HF 权重）：走 `accelerator.get_state_dict(self.deepspeed)`
  直写 sharded safetensors，与 checkpoint engine 无关，不需要 commit。
- `stage3_gather_16bit_weights_on_model_save: true` 保持（HF 可加载副本照常产出）。

## 5. 风险与注意

1. **decoupled 持久化**：C 未落地前，engine 文件可能尚未落盘就训练结束 → 必改项 D。
2. **`latest` 文件**：只有 commit 才写（engine.py:4051）；transformers resume 靠
   `get_last_checkpoint` 扫 `checkpoint-*` 目录，不依赖 `latest`，无影响。
3. **有损压缩**：`error_bound: 0.001`，weight 恢复有量化误差（sanity diff 需 ≈0，
   bench 已验证）；如需无损走 `datastates` 引擎或 plain 布局（async=1 的 optim）。
4. **async_load=1** 仅对两阶段 `load_checkpoint_stage` 有意义，transformers 不走该
   路径；本方案默认 async_load=false（classic，save→coalition_save / load→split_load
   双向压缩），符合需求。
5. **z3 + CasyncEngine**：bench 主要在 z1/z2 验证；z3 先冒烟（save→load→diff）。
6. `parse_dict` 现在能接受新 key 的前提是 A 已落地，否则先报 unknown args。

## 6. 验证计划

1. `llamafactory-cli train examples/dpu/qwen3_lora_sft_compcheck.yaml`（先单卡
   `FORCE_TORCHRUN=1` 或直接多卡）；
2. 日志确认：`CasyncEngine` 初始化成功（datastates import 无回退 torch）；
3. `checkpoint-200/` 产物检查：engine 文件为 compcheck 布局（压缩后的
   `*_model_states.pt` / `*_optim_states.pt`，可对比文件大小显著小于 torch 版），
   且 HF sharded safetensors 同目录存在；
4. 中断后 `resume_from_checkpoint: auto` 续训 → 日志确认走 split_load（可临时在
   CasyncEngine.load 加 print 或看 datastates 引擎日志）；
5. `async_load: true` 冒烟（可选）：权重 coalition_save、optim 文件带
   `optim_states_plain` 后缀，load 走 plain `load`。

---

## 7. wait(False)/wait(True) 重叠式持久化计划（2026-11-21 新增）

### 目标语义

save 的持久化与训练 fwd/bwd 重叠，而不是阻塞在 save 点：

- `wait(False)`：save 入队后立即调用，排空异步传输/压缩流水（D2H、压缩 kernel、host staging），不 fsync —— 位置在 `_save_checkpoint` 末尾（save 完成后）
- `wait(True)`：放在下一次 optimizer 更新发生前的那一刻（grad-accum 边界、engine.step() 之前），排空 io_uring + fsync + 写 latest —— 与下一次 step 的 fwd/bwd 重叠窗口内完成磁盘持久化

时间线：

```
save_checkpoint 入队
 └─ _save_checkpoint 末尾: wait(False)（t_drain）→ pending=True，不 persist
下一步 fwd/bwd ⟂ host 层 io_uring 落盘（重叠窗口 t_overlap）
 └─ ga 边界、optimizer 更新前: wait(True)/commit（t_persist）→ 再允许 engine.step()
```

### 为什么 hook 点选 training_step 而不是 optimizer.step()

transformers+deepspeed 下 `Trainer.optimizer.step()` 是 no-op 包装
（accelerate/utils/deepspeed.py:277 `DeepSpeedOptimizerWrapper.step`），真正的
`engine.step()` 在 `training_step` 末尾的 `self.accelerator.backward(loss)` 内
（ga 边界时 deepspeed 引擎自动 step）。因此"紧贴 step()"= training_step 中
`accelerator.backward` 之前、且当前微批是 ga 边界的那一次。

### 改动点（全部在 llamafactory 包内，不 patch deepspeed/transformers/accelerate）

1. `trainer_utils.py`：把 `commit_checkpoint_engine` 拆成两个函数
   - `begin_checkpoint_engine_commit(trainer)`：wait(False) + 计时 + `trainer._ckpt_engine_pending = True`
   - `flush_checkpoint_engine_persist(trainer)`：`_commit_decoupled_checkpoint()`（内部 wait(True) + latest + barrier）+ 计时 + 清 pending
   - 共用 `get_decoupled_ckpt_engine(trainer)` 探测（is_decoupled 判断，torch 引擎全 no-op）
2. `CustomTrainer/CustomSeq2SeqTrainer._save_checkpoint`：`super()` 后调 begin（替代现在的整体 commit）；
   入口处先 flush 上一个 pending（防同 ga 窗口内两次 save）
3. `CustomTrainer/CustomSeq2SeqTrainer.training_step`：微批计数 +1；
   若 `pending and micro_count % gradient_accumulation_steps == 0` → `accelerator.backward` 前 flush
4. 安全网：`on_train_end` 内部回调兜底 flush（save 后训练立即结束、无下一步时）

### 测量输出

每个 checkpoint 一行：`stage-drain X.XXXs | overlap Y.YYYs | persist Z.ZZZs`
（overlap = save 完成到 step 边界的时间窗，即持久化与 fwd/bwd 的重叠时长）。
可与顺序版（save 点直接 wait(True)）A/B 对比。

### 待确认的语义风险

- datastates `wait(False)` 当前探针显示 0.000s，疑似在未注册 state manager 时
  走 no-op（engine_state.py:1672 `if self.sm:`）。若确认 no-op，重叠窗口是假的，
  需要先在引擎侧注册/暴露正确的 stage 等待，或改用 `wait(persist=False)` 对应的
  正确入口。**该问题若触及 datastates/deepspeed 代码，先与用户确认再改。**

### 验证计划

1. compcheck 跑同配置，检查 `stage-drain/overlap/persist` 三段时间输出；
2. 对比顺序版与重叠版：overlap 版 persist 应不再阻塞 save 点后的第一个 fwd/bwd；
3. 产物与压缩比不变（13GB）；sanity diff=0；
4. torch 引擎回归：全部 no-op，行为不变。

---

## 8. compcheck 生效测试：环境、方法与实测结果（2026-12-04 汇总）

### 8.1 测试环境（llama_dev，从 xia-dev clone，仅此环境被改动）

| 组件 | 版本 |
|------|------|
| python / cuda driver | 3.11.9 / 610.43，8×RTX 4090 |
| torch | 2.7.0+cu126（xia-dev 保持 2.15.0 不动） |
| transformers / accelerate | 4.49.0 / 1.2.1（llamafactory 0.9.2 的官方兼容区间） |
| llamafactory | 0.9.2（PyPI wheel 安装 + 本仓库 5 个文件的补丁） |
| deepspeed | 0.18.2 patched（casync/datastates 引擎，未改动） |
| datastates / cuSZp | 本机 .so（仅依赖 libcudart，与 torch 版本无关） |
| numpy / pyarrow | **2.3.5** / 17.0.0（见 8.4-3 的 numpy 坑） |
| peft / trl / datasets / tokenizers | 0.12.0 / 0.9.6 / 3.2.0 / 0.21.0 |

### 8.2 测试负载（等价于 cmpckp two_stage bench）

Qwen1.5-1.8B，ZeRO-1，4 卡（GPU 4-7），oscar 1GB 文本，cutoff 2048，
batch 1 × grad_accum 16，max_steps 2（overlap 版 save_steps=1），lr 2e-5，fp16。
启动：`train_1p8b.sh [key=value ...]`（参数覆盖式 YAML 生成 + nohup 后台）。

### 8.3 实测结果（A/B 对照）

| 指标 | torch 引擎 | compcheck 引擎 |
|------|-----------|----------------|
| checkpoint 体积（checkpoint-2） | 28 GB | **13 GB（2.2×）** |
| `mp_rank_00_model_states.pt` | 3.67 GB | **1.38 GB（2.66×）** |
| `zero_pp_rank_N_optim_states.pt` | ~5.51 GB/卡 | ~2.05 GB/卡（~2.7×） |
| 训练 loss（同种子/数据） | 2.8087 | 2.8087（逐位一致） |
| 保存产物 | torch.save 原生 | coalition_save（压缩，error_bound=0.001） |
| 训练耗时 | 25.4 s | 34.8 s（含压缩开销，未做优化） |

- **save 路径验证**：`checkpoint_engine.save → coalition_save` 生效，文件为 datastates 压缩布局（含 header/pickle 元数据），且 `stage3_gather_16bit_weights_on_model_save` 的 HF `model.safetensors` 副本同目录存在。
- **重叠式持久化**（wait(False)@save / wait(True)@下一个 optimizer 更新前）：
  实测 `stage-drain 0.000s, overlap 3.05~5.6s, persist 2.1~3.0s`——persist 排空（io_uring+fsync）完全落在下一步 fwd/bwd 的重叠窗口内，save 不阻塞训练。
  - `stage-drain=0.000s` 语义：datastates 的 coalition_save 内部在 arena 满时 `wait_batch` 分块排空 GPU tier，save 结束时 GPU tier 已基本排空，探针只测残留积压。
- **load/resume 路径验证**：`resume_from_checkpoint=checkpoint-2` →
  `deepspeed_load_checkpoint → engine.load_checkpoint → CasyncEngine.load → split_load`；
  日志确认 `Continuing training from global step 2`，续训 loss 2.81/2.90 与断点前连续（随机初始化会 ~9-11），lr 余弦调度正确续上，续训后 checkpoint-3/4 仍 13 GB。

### 8.4 过程中发现并修复的问题（详见 README Call Chain 章节）

1. **transformers parse 期缓存 ds 配置**：`TrainingArguments.__post_init__` 已按原始 JSON 构建
   `hf_deepspeed_config`/`deepspeed_plugin`，注入的 `casync_ckpt` 到不了 deepspeed → 静默回退
   torch 引擎。修复：llamafactory parser 注入后重建这两个对象。
2. **`latest` 文件缺失导致 resume 直接失败**：CasyncEngine 未覆盖 `get_commit_info()`（基类返回
   None），deepspeed 的 `_commit_decoupled_checkpoint` 静默 no-op。修复：llamafactory 侧自行实现
   commit 语义（`wait(True)` + rank0 写 `latest` + barrier），并顺带修正 persist 探针（0.000s → 真实 2-3s）。
3. **split_load 报 `slice indices must be integers`**：datastates 用 `numpy.uint64(0)` 累计 coalition
   偏移，numpy<2 的 `uint64+int→float64` 提升把偏移写成 float。修复：运行环境 numpy 升到 2.3.5
   （pyarrow 17 / numba 0.68 兼容；llamafactory 0.9.2 的 numpy<2 只是声明约束，实测无影响）。
   numpy<2 下保存的 checkpoint 需重新生成。
4. **退出 SIGABRT**（`pure virtual method called`，exit -6）：datastates 既有退出崩溃，产物在
   崩溃前已写完，不影响训练与 checkpoint，保留观察。

### 8.5 尚未做 / 下一步

- `async_load=true`（两阶段加载 + optim 文件 plain 布局 `*_optim_states_plain.pt`）冒烟；
- `datastates` 引擎（`checkpoint_engine: datastates`）同负载对照；
- 更大模型 / ZeRO-2/3 的压缩比与持久化重叠收益；
- 续训权重一致性 sanity（all_gather diff=0）——当前以 loss 连续性间接验证；
- 与 cmpckp bench 同配置的 save/load 计时直接对比（本套测试重在功能链路，未做精细计时）。
