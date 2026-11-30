# Stage 3：腰部 yaw 抑摆与释放支撑修正（1129）

本文保留 1129 修改时的分析与配置快照。当前针对 PT1000 的修正及续训、回放命令见
[stage3_pt1000_refinement.md](stage3_pt1000_refinement.md)，续训起点已改为 `checkpoint_1000.pt`。

## 本轮数据结论

比较 `1129_2000.csv` 与 `1127_1600.csv`。两份 CSV 都是单次后向受力的
2000 步、两个 episode；受力统计取每个 episode 的 2.00 s 以后，释放统计取
释放超过 2 s。速度用固定任务坐标，角度用实测关节值。这里没有前向回放数据，
不能据此确认前进能力和其他随机种子的效果。

| 指标 | 1127 | 1129 |
| --- | ---: | ---: |
| 受力实际 vx 均值 (m/s) | −0.2485 | −0.2421 |
| 受力实际 vx 标准差 (m/s) | 0.0236 | 0.0359 |
| 受力腰 yaw 标准差 (°) | 9.65 | 19.44 |
| 受力腰 yaw 角速度标准差 (°/s) | 45.96 | 115.40 |
| 释放后平均瞬时平面速度 (m/s) | 0.01614 | 0.01299 |
| 释放点位置误差均值 (m) | 0.0481 | 0.0348 |
| 释放后左/右膝均值 (°) | −5.02 / 9.02 | 7.21 / 8.46 |
| 释放后左/右足相对骨盆 y 均值 (m) | +0.0075 / −0.2422 | +0.0369 / −0.2311 |
| 释放后躯干 roll 均值 (°) | 2.11 | 3.56 |

新数据中，释放后 CoM 相对双足中点侧偏约 9.7 cm，左脚平均竖直载荷比例
93.9%，右脚只有约 6.1%。左髋 roll 实测约 −10.1°，目标约 +10.0°，
平均力矩约 34.7 Nm；这是持续偏载的物理补偿，单纯要求膝角相等不能解决。

受力时腰 yaw 的 5%–95% 区间为 −26.4° 到 +27.3°，目标角标准差也达到
16.5°，说明策略本身在命令扭腰。骨盆航向误差均值只有约 −2.6°，原有骨盆
航向奖励看不到这种相对扭转。释放后的腰 yaw 标准差仅 0.79°，大幅扭腰主要
发生在受力步态期间。

`stage3_bidirectional_release_stand_1128_1600.log` 共 7629 次更新、约 1B frames。
对比首/末 300 次更新：

- 释放窗口速度：0.02444 → 0.01883 m/s，有改善。
- 平均左右膝差：0.07786 → 0.04960 rad，有改善。
- 支撑居中误差：0.08566 → 0.09709 m，未改善。
- 旧居中奖励启用率：末段仅 4.52% 的全部采样，而释放腿平衡项启用率为 51.52%。
- 腰关节速度惩罚：−0.0334 → −0.0546，幅度增大。
- 受力跟踪速度误差：0.04798 → 0.04852 m/s，基本持平。

原奖励要求双脚持续接触，容易被轻载右脚不断离地绕过。训练尚有局部改善，
但继续原奖励并不能针对已暴露的支撑和扭腰问题。

## 当前默认修改

仅改变 `facet/G1LocoFacetForceBackwardStand` 的奖励配置：

| 项目 | 权重 | 启用条件与目标 |
| --- | --- | --- |
| `facet_waist_yaw_stability` | 0.75 | 前后受力和释放均启用；相对默认腰 yaw 允许 ±0.08 rad，超出后按 0.20 rad 尺度软惩罚；实测速度按 1 rad/s 尺度、内部权重 0.35 抑摆。独立冲击恢复时关闭。 |
| `facet_stand_support_center` | 1.5 | 零速、无外力持续至少 0.8 s，以最近 0.8 s 的有符号横向偏移均值评价，容许 ±4 cm，不再要求持续双脚接触。 |
| 同项内的窗口载荷成本 | 以上权重 × 0.5 | 对窗口竖直力先积分再计算左右比例，30%–70% 内不罚，超出后软惩罚；不要求每帧均载，交替单脚支撑可以抵消。 |
| `facet_knee_extension_margin` | 1.5 | 保留接触膝角 0.05 rad 的软下界。 |
| `facet_stand_leg_balance` | 1.0 | 保留最近 0.8 s 的左右膝、髋 pitch 差值成本。 |

力到 FACET 的动力学、观测、动作缩放、PD 参数及腰部动作权限保持原样。
没有增加固定腿部默认姿态、强制双脚接触或禁止平衡步的目标。

## 续训

在服务器项目根目录执行。路径取自本轮日志的最终 PT；先观察 150M frames，
约 1144 次更新。奖励改变需要续训，重新回放旧 PT 不会学会新的姿态。

```bash
mkdir -p training_logs

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
env -u DISPLAY -u WAYLAND_DISPLAY \
python scripts/train_ppo.py \
  task=facet/G1LocoFacetForceBackwardStand \
  algo=ppo_facet_train \
  task.num_envs=4096 \
  total_frames=150000000 \
  checkpoint_path=/home/sbing/git_prj/FACET/scripts/wandb/run-20261128_154032-iuq5ipe4/files/checkpoint_final.pt \
  headless=true \
  wandb.mode=disabled \
  2>&1 | tee training_logs/stage3_yaw_support_fix.log
```

## 无界面回放

将 `FACET_PT` 换成本轮新 PT 的绝对路径。每个方向单个 seed=42、2000 步。
相机沿用 `cfg/play.yaml` 的默认配置。方向和时序在这里单独覆盖，以便分别
观察一次前进释放、后退释放。

```bash
FACET_PT=/绝对路径/本轮新生成的checkpoint.pt
mkdir -p outputs_play

for FACET_DIRECTION in 1 -1; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
  env -u DISPLAY -u WAYLAND_DISPLAY \
  python scripts/play.py \
    task=facet/G1LocoFacetForceBackwardStand \
    algo=ppo_facet_train \
    checkpoint_path="$FACET_PT" \
    task.num_envs=1 seed=42 headless=true \
    record_video=true record_steps=2000 record_gait_csv=true \
    show_com_trajectories=true \
    gait_csv_path="outputs_play/stage3_yaw_support_fix_${FACET_DIRECTION}.csv" \
    task.command.force_drive_direction="$FACET_DIRECTION" \
    task.command.force_drive_once=true \
    'task.command.force_drive_duration_range=[5.0,5.0]' \
    'task.command.force_drive_start_delay_range=[1.0,1.0]'
done
```

## 判断是否有效

- 新日志 `waist/yaw_abs_rad`、`waist/yaw_rate_rms_radps` 应随训练降低；这些是混合阶段的 batch 指标，CSV 要分受力/释放检查。
- `release/support_center_active_fraction` 应接近其他完整窗口释放项的启用率，不再只有约 4.5%；启用率是占全部环境采样的比例。
- `release/support_center_error_m`、`release/support_load_imbalance` 应降低；后者是绝对左右载荷差除以总载荷，0 为窗口均载，1 为完全单侧承重。
- 同时检查正反向速度跟踪、释放速度和释放点误差，不能只用总奖励或 episode 成功率判断步态。

CPU 数值和 Hydra 配置测试通过不代表 Isaac 训练效果已经验证；服务器续训后需回放以上两种方向。
