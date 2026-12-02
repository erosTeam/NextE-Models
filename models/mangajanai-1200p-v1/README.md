# MangaJaNai V1 1200p 黑白漫画 2× 实验

使用 the-database 发布的 1200p 权重。常见输入高度覆盖 1200 至 2048 像素，本次使用 1200p 档测试真实的 960 像素高低清页。模型针对黑白漫画，包含网点重建。原始印刷网点的相位和频率无法从低清图唯一确定。[作者说明](https://github.com/the-database/MangaJaNai) · [1.0.0 权重合集](https://github.com/the-database/MangaJaNai/releases/tag/1.0.0) · [1.0.0 随附许可 CC BY-NC-SA 4.0](https://github.com/the-database/MangaJaNai/blob/1.0.0/LICENSE)

画质候选采用整页单模型。对大页切块时，每一块都使用同一份 MangaJaNai 权重及相同的上下文和拼接规则。试验中，轻量 ACNet 与 MangaJaNai 混用于同页，会在连续网点区域留下平灰补丁。即使放宽选区保护网点，八页端到端耗时也只节省约一成。混合结果仅作历史对照。

## 转换

从作者的 MangaJaNai_V1_ModelsOnly.zip 提取 `2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth`。从本仓模型包 1.0.0 取 `realesrgan-x2plus-180-fp16.ms` 作为 23 个 RRDB 模块的计算图模板。使用 Python、PyTorch、NumPy 和 flatbuffers。转换器核对两个输入的 SHA-256，替换全部 702 个学习参数，将像素重排折叠进第一层卷积，并校验最终文件。[固定图模板](https://github.com/erosTeam/NextE-Models/releases/download/model-pack-v1.0.0/realesrgan-x2plus-180-fp16.ms)

```sh
python3 export.py 2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth realesrgan-x2plus-180-fp16.ms manga1200.ms
```

| 文件 | SHA-256 |
| --- | --- |
| 作者权重合集 ZIP | `5156f4167875bba51a8ed52bd1c794b0d7277f7103f99b397518066e4dda7e55` |
| 1200p 权重 | `43b784f674bdbf89886a62a64cd5f8d8df92caf4d861bdf4d47dad249ede0267` |
| FP16 图模板 | `b6ee78c1e01d79fa5fb4ccb0b1bca039f804eb9c8f77e6c37b065869eb25866a` |
| 漫画 MindIR，33,735,064 字节 | `7be27e89b087f5d8f122dfeefbe815d784daec93f29accfdb956fee103dd133c` |

## 真机验证

输入 NCHW float32 RGB，范围 0 到 1，180×180。输出 RGB 360×360。每边保留 10 输入像素的上下文，提交中心 160×160，写回中心 320×320。197（ALN-AL80）、237（VDE-AL00）上使用麒麟 NPU，四张已发行黑白漫画输入为 680×960，输出为 1360×1920。四页原生耗时中位数分别为 3502 ms 和 4688 ms。独立 PyTorch 按原 12 通道首层复算第 15 页完整输入块，比较中心 320×320 的 RGB，真机无损输出与参考平均分别相差 0.200、0.409 个灰阶。设备图片仅保存在本地。当前实验未列入应用下载清单。
