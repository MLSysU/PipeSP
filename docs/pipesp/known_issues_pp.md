# pipesp 已知问题档案：PP > 1 + 跨 stage 多 batch

> 症状边界（用户描述 + 复现验证）：**PP > 1 且不同 stage 同时跑不同
> batch**（batch_queue 深度 ≥2）时，连续请求有问题；PP=1、或 PP>1 但
> 任意时刻全流水单 batch 的场景正常（`test_pp_smoke.py` 全绿）。
> 本档案只定位、不修复。每个嫌疑点附当前状态与测试锚点。

## 0. 为什么"跨 stage 多 batch"是本质不同的工况

PP>1 时 `EngineCore` 走 `step_with_batch_queue()`：step N+1 的
`schedule()` 在 step N 执行完成前就运行。稳态下 stage 0 在算请求 N+1
的前半层、stage 1 还在算请求 N 的后半层——**两个 batch 同时在飞**：

1. 同一时刻有两个 step 的 connector metadata 在飞；
2. worker 侧每层只有一个 compute/attn_done CUDA event，会被相邻 step
   复用（record 覆盖）；
3. daemon 侧的串行门、pull_done 矩阵、pull_tasks 生命周期被背靠背
   请求同时触发。

单 batch（`max_num_seqs=1` + 请求串行）时以上全部不成立。

## 1. 嫌疑点清单（按可疑度排序，状态截至 2026-09-17）

### P-0（主嫌疑）：per-layer 单例 compute event 被跨 step 复用

- 位置：connector worker 每层一个 `_compute_events`（offload 时机的
  依据）；daemon `wait_compute_then_notify` 忙等 `event.query()`。
- 机理：batch_queue 深度 ≥2 时，step N+1 在同一层再次 record 同一
  event（re-record 覆盖快照）。daemon 若还没消费 step N 的 record，
  就等到 step N+1 的 record 才放行——offload 时机与 KV 实际写完的
  时刻错位。双池下 chunk 切片按请求隔离，但**请求结束块被回收重用**，
  迟到的 offload 会读到下一请求写入的同 id 块（脏 KV 下发）。
- 缓解已做：attn_done 侧已改 MsgAttnDone + (req, layer) owner 认领
  （身份不再依赖事件快照）；compute 侧仍是单例 event。
- 测试锚点：`test_pp2_multibatch_xfail.py`（错 token 集中在 prefix 区
  则指向本项）。
- 修复方向（备查）：per-req×layer 事件或代际标记。

### P-1：fork 修改 batch_queue 提前返回条件（不迁移，决策 D4）

- fork：`if (model_executed and len(batch_queue) < cap and not
  batch_queue[-1][0].done()): return None, True`；
  upstream：`len<cap and (model_executed or has_requests())` 返回
  `None, model_executed`。
- 评估：排查期改流水行为的尝试，未修好且改变引擎语义。保持 upstream。
- 测试锚点：C9 的 upstream 语义锁定测试。

### P-2：connector meta 跨 step 泄漏（已修复）

- `build_connector_meta` 按 `scheduler_output.num_scheduled_tokens`
  过滤。回归测试：`test_connector_scheduler.py::
  test_build_connector_meta_filters_unscheduled`。

### P-3：chunked prefill 多 chunk 下矩阵粘滞（结构性规避）

- `pull_done`/`notify_ready` 按 `(req, src, layer)` 记 bool：同一请求
  被 token 预算切成多 chunk 跨 step 时，第二个 chunk 的 layer_ready
  被矩阵误判"已拉过"，新 KV 不再触发 pull。
- 现状：`enable_chunked_prefill=False`（instance_entrypoint 默认），
  完整 chunk 单步调度，该路径在配置上不可达。**若未来放开 chunked
  prefill，本项重新激活。**

### P-4：release_spec 广播被禁用 → pull_tasks 泄漏 + 收尾竞态

- `daemon_handlers.py` 中 tail 广播保持禁用（fork TODO 原样保留）；
  `pull_tasks`/`chunk_queue` entry 不清理，内存随请求数单调增长。
- 敞口：请求完成时仍在飞的 offload/notify coroutine 持有已回收块 id
  → 读到重用块 → 脏 KV。
- 测试锚点：连续请求下 daemon RSS 曲线（只记录）。

### P-5：offload 全局串行门假设"单 prefill 在飞"

- 门要求同 req 层序、跨 req 整 req 交接。同 step 多切分请求已由
  scheduler fail-fast 拦截；**跨 step 流水重叠**（stage 间不同 batch）
  下语义未验证——主战场在 P-0，本项为叠加风险。

### P-6：`request_finished` 不延迟释放 → 块回收安全依赖 macro 不冲突

- 下游接收块/源块在请求结束后立即回收；daemon 未完成的 offload/pull
  即读写已回收块。正解方向：v0.28 的 `defer_block_free`/`get_finished`。

### P-7（次要）：one-shot guard 与 preempt/reschedule 的交互未定义

- 抢占重调度时不再重建映射，行为未定义（当前 preemption 不支持，
  记录现状）。

## 2. 观察指标 ↔ 嫌疑点鉴别

| 现象 | 指向 |
|---|---|
| 错 token 集中在 prefix 区、时序相关非确定 | P-0 / P-3 |
| 挂起（watchdog 终结） | P-5 死锁 |
| daemon RSS 随请求数单调增长 | P-4 |
| 请求完成后偶发错值 | P-4 / P-6（已回收块被读写） |

## 3. 复现套件

`tests/pipesp/test_pp2_multibatch_xfail.py`【GPU 4】：PP=2×CP=2、
`max_num_seqs=2`，连发混合长度请求形成跨 stage 多 batch；逐请求校验
输出；xfail(strict=False) + watchdog；失败现场（daemon 日志、
pull_tasks、batch_queue 深度、macro 日志）自动归档。
**失败呈间歇性**（同一用例 xfail 与 xpass 交替出现）——与时序相关的
竞态特征，与 P-0 的机理一致。

