# 从 PT1000 续训：释放支撑与腰 yaw 改进（1130）

## 为什么改奖励而不是直接加轮数

`1130_900_pt1000.csv` 中，后向受力实际 vx 约 −0.2385 m/s，释放后的
0.8 s 窗口净速度约 0.00356 m/s；骨盆 roll/pitch 均值约 −0.47°/−0.67°。
这些能力值得保留。但释放后足距约 28.52 cm、CoM 相对双足中点侧偏约
5.81 cm，左右竖直接触力积分比例约 76.6%/23.4%；受力时腰 yaw 标准差
约 11.97°、角速度标准差约 57.09°/s。最终 PT 的偏载更严重，不能以
“最终 checkpoint”代替这份 PT1000 作为本轮起点。

两份中间权重回放只覆盖后向受力，各有两个 episode；前进能力仍需回测。

原足距约束上界 28 cm、尺度 8 cm。28.52 cm 的足距只产生约
`2.25 * (0.0052 / 0.08)^2 = 0.0095` 的加权瞬时成本。
原释放偏载项允许 30/70，超出后的尺度也较宽，难以纠正 PT1000 的持续偏载。

## 默认修改

仅调整 `facet/G1LocoFacetForceBackwardStand` 的奖励。释放支撑项继续使用
最近 0.8 s 的窗口，零力/零速模式持续且窗口完整后启用；重新受力或环境
reset 时清空历史，不要求双脚同时接触。

| 项目 | 先前配置 | 当前配置 |
| --- | --- | --- |
| CoM 横向有符号偏移均值 | 容许 4 cm，尺度 6 cm | 容许 3 cm，尺度 4 cm |
| 窗口左右载荷差/总载荷 | 容许 0.40，尺度 0.40，内部权重 0.50 | 容许 0.30，尺度 0.30，内部权重 0.75；即 35/65 内不罚 |
| 释放窗口平均足距 | 仅有通用 28 cm 上界 | 增加软上界 24 cm，尺度 4 cm，内部权重 0.50 |
| 上述合并支撑项总权重 | 1.5 | 1.5 |
| 腰 yaw 角度 | 容许 ±0.08 rad，尺度 0.20 rad | 容许范围相同，尺度 0.18 rad |
| 腰 yaw 速度 | 尺度 1 rad/s，内部权重 0.35 | 尺度 0.8 rad/s，内部权重 0.50 |
| 腰 yaw 项总权重 | 0.75 | 1.0 |

支撑项用 `log1p((超出量/尺度)^2)` 形成软成本。足距按骨盆 yaw 坐标下
左右脚横向距离计算，再取窗口平均；短暂跨宽步不等于持续宽站姿。
腰 yaw 项作用于实测相对角度与实测角速度，前后受力及释放都启用，独立冲击
恢复时关闭。它保留腰部动作权限，没有改变动作映射或 PD。

以 CSV 阶段均值构造静态代表状态，支撑项加权成本为：PT1000 从约
0.21 增至 1.75，最终 PT 的严重偏载状态从约 1.03 增至 2.84。
这是量纲校准，不能当作真实回放平均奖励或训练成功的预测。
回归测试同时验证：窗口内交替支撑可以抵消、短暂宽步不罚、左右镜像成本
相同、受力时新增足距项关闭、重置与重新受力清空历史。

保持原有 ±8 N、Kp=0/Kd=32 参考动力学，速度跟踪、释放窗口净速度、
释放锚点、躯干姿态和动作缩放均沿用原配置。第一、二阶段不启用这些修改。
上限 24 cm 是释放窗口的软约束，不是受力步态的强制足距，也不强求静态双脚站立。

## 续训命令

在服务器项目根目录、原训练环境中执行。以下从指定 PT1000 初始化，
先训练额外 100M frames（4096 环境、32 步 rollout 约 763 次更新）。
不要把加载路径换成该旧 run 的 `checkpoint_final.pt`。

```bash
mkdir -p training_logs

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
env -u DISPLAY -u WAYLAND_DISPLAY \
python scripts/train_ppo.py \
  task=facet/G1LocoFacetForceBackwardStand \
  algo=ppo_facet_train \
  task.num_envs=4096 \
  total_frames=100000000 \
  checkpoint_path=/home/sbing/git_prj/FACET/scripts/wandb/run-20261129_211302-vq0ecu50/files/checkpoint_1000.pt \
  headless=true \
  wandb.mode=disabled \
  2>&1 | tee training_logs/stage3_pt1000_refinement.log
```

奖励改变必须续训，旧 PT 重新回放不会获得改进。新 run 的编号从头计数，
例如新 `checkpoint_300.pt` 是本轮续训约 300 次更新后的模型，
不是旧 run 的 PT300。建议比较本轮 PT300、PT600 和最终 PT，
按效果选权重，不默认最后一份最好。

## 无界面录制：前进释放、后退释放

把 `FACET_PT` 换成本轮待检查的 PT 路径。每个方向固定 seed=42、2000 步，
分别生成视频和 CSV，带受力箭头。相机跟随与偏移沿用 `cfg/play.yaml` 默认值。
方向和力时序是为双向对照而单独覆盖的，其余 task.command 使用默认配置。

```bash
FACET_PT=/绝对路径/本轮新run/files/checkpoint_300.pt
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
    gait_csv_path="outputs_play/stage3_pt1000_refinement_$(basename "$FACET_PT" .pt)_${FACET_DIRECTION}.csv" \
    task.command.force_drive_direction="$FACET_DIRECTION" \
    task.command.force_drive_once=true \
    'task.command.force_drive_duration_range=[5.0,5.0]' \
    'task.command.force_drive_start_delay_range=[1.0,1.0]'
done
```

## 如何选新 checkpoint

先比较同 seed、同一方向的 PT1000 基线与新模型。受力统计排除最初 1 s，
释放统计排除最初 2 s，并分 episode 检查，避免合并均值掩盖单次慢漂移。

- `release/support_center_error_m` 与 `release/support_load_imbalance` 应下降，
  新增 `release/support_foot_separation_m` 应回落；它们是启用窗口内的均值。
- CSV 同时看窗口净速度、释放后持续位移，保留 PT1000 已有的低漂移能力。
  为了换脚平衡发生一次有限制动位移，不等于后续持续移动。
- 受力腰 yaw 幅度和速度应下降，同时检查前后向速度误差、触地周期及躯干角度，
  避免只压住腰而损伤行走。
- 不以总奖励判断动作好坏；不要通过固定双脚接触或瞬间 50/50 承重筛掉有效平衡步。

本地可验证数值、配置与接口兼容；Isaac 仿真训练改善仍需以上续训与双向回放确认。
