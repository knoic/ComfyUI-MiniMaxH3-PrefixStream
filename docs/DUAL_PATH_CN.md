# 黄蓉双路径实验 · 运动和外观能否分别继承

[English](DUAL_PATH_EN.md)

研究原型，2026-12-18。只在 [H3 单步实验工具](../tools/probe_h3_propagation.py) 生效，未挂入正式节点。详见 [分组数据](dual_path_results.csv) 和 [上轮模型及测量设置](H3_PROPAGATION_STUDY_CN.md)。

## 本次实际改了什么

保留 H3 的联合注意力。每个注意力头对每个新增视频查询分别计算三组读取结果。旧历史 H 包含除末两步外的继承视频，运动 M 读取末两步，外观 A 读取原始图像参考。每组都用自身的 K 匹配并按组归一化读取 V。全局 softmax 中的组概率为 p。原层输出记为 O。

```text
u = min(新增步序号 / 3, 1)                    # 从 0 计，序号 0 完全跳过
da = min(r × u × pH, 0.5 × pA)
dm = min(r × (1 − u) × pH, 0.5 × pM)
O' = O + da × (A − H) + dm × (M − H)
```

这里重新分配旧历史的一部分概率，其他组总份额保持。前缀、音频和参考查询不直接修改。接缝第一步也可能通过后续层受到间接影响。两条路径仍共享模型，分组只能提供外观和运动的近似分工。当前按 64 个查询分块计算显式注意力分数，适用于诊断，未针对全尺寸推理优化。

- `dual10/35/70` 在第 0–9 层增加上述分配，保留中后层的旧参考增强，r 为 10%、35%、70%。
- `late10/35/70` 只在第 40–49 层做上述分配。这些层已有的参考增强设为中性，避免叠加。`late0` 只取消这些层的旧增强，不增加新分配。所有组保留原隐层保护。层号从 0 起。
- 同一镜头、同一 sigma 共用原始输入和噪声。每组跑原样、历史高频放大、末两步横移三种条件。横移通过向右移动一个 latent 格并按 0.25 和 0.50 线性混合模拟。它是测试运动敏感性的代理，不能代表真实表情、转身或运镜。
- `sensitivity` 为高频放大前后新增 x0 的 RMS 差。`change_pct` 为它相对默认的变化，越低越好。`seam_pct` 只测首次新增步，`audio_pct` 对比新增音频速度响应。`projection` 为横移响应向量在原版响应方向的投影系数，1 表示沿该方向幅度相同，另报方向余弦。`clean_shift` 测未受扰动时相对默认预测的偏差。`target_error` 为纹理扰动后预测与归档目标的 RMS 差。

## 主要结果

| 续写段 | σ | 路径 | 纹理敏感度变化 | 首步敏感度变化 | 运动投影 |
|---|---:|---|---:|---:|---:|
| Shot7 | 0.75 | dual10 | 6.43% | 6.00% | 0.856 |
| Shot7 | 0.75 | late0 | 0.51% | 4.98% | 0.980 |
| Shot7 | 0.75 | late35 | 0.67% | 2.09% | 0.986 |
| Shot7 | 0.92 | dual10 | 4.79% | -2.29% | 0.767 |
| Shot7 | 0.92 | late0 | -1.26% | -1.31% | 0.957 |
| Shot7 | 0.92 | late35 | -0.71% | -0.73% | 0.970 |
| Shot9 | 0.75 | dual10 | -0.76% | 8.18% | 0.844 |
| Shot9 | 0.75 | late0 | -0.96% | -1.01% | 0.956 |
| Shot9 | 0.75 | late35 | -0.73% | -1.05% | 0.973 |
| Shot9 | 0.92 | dual10 | -1.21% | 13.53% | 0.939 |
| Shot9 | 0.92 | late0 | -0.92% | 1.56% | 0.941 |
| Shot9 | 0.92 | late35 | -2.43% | -1.01% | 0.947 |

**保留现行默认。** 两个镜头在 σ=0.75 时，早期 35% 分配的运动投影仅为 0.787 和 0.656，首步敏感度分别升高约 11% 和 33%。后段 35% 分配在四组中的运动投影均超过 0.94，纹理敏感度最好下降约 2.43%，最差上升约 0.67%。对比 late0，四组中仅 Shot 9 在 σ=0.92 的纹理敏感度更低。由此看不出持续的净收益。

目前的全局分配没有判断哪个位置出了错。下一轮若继续，应先标注相近景别、可追踪的皮肤和衣纹区域，使用同种子原始条件做对照，检验局部异常能否被识别，再决定是否针对这些位置调整参考权重。暂不增加正式节点参数。

## 复现

PRISM INT8 ConvRot 解量化到 BF16。中心 16×16 latent，12 步前缀和 10 步新增视频，保留图片参考和音频，空文本，稠密注意力。每个镜头只有一个种子。未跑多步采样、VAE 解码、4 步 LoRA 或 60 秒以上续写，数据不代表成片质量增幅。

```powershell
$py = '../../../venv312/Scripts/python.exe'
$model = 'E:/模型/models/unet/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors'
foreach ($id in 7,9) {
    $clip = (Get-ChildItem -LiteralPath '../../output/minimax_h3_bins/黄蓉' -Directory -Filter "*_Shot$id").FullName
    $seed = if ($id -eq 7) { 42 } else { 115 }
    foreach ($batch in 'dual10 dual35 dual70','late0 late10 late35 late70','dual10 late0 late10 late35') {
        $sigma = if ($batch -eq 'dual10 late0 late10 late35') { 0.92 } else { 0.75 }
        $variants = $batch.Split(' ') | ForEach-Object { "${_}_clean"; "${_}_dirty"; "${_}_motion" }
        & $py -B tools/probe_h3_propagation.py $model $clip --seed $seed --sigma $sigma --variants motion @variants
    }
}
```
