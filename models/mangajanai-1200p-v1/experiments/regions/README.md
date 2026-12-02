# 已停止采用的黑白漫画分区实验

读者在实际低清黑白页发现，轻重模型重建的网点密度差异会造成同页风格不一致。采用整页 MangaJaNai 作为高画质候选，本目录保留用于解释和复查旧实验。

同一原始尺寸下，轻量的 ACNet Legacy HDN0 处理大部分输入，MangaJaNai 1200p 处理有中间灰阶纹理的部分。两个已构建的 NNRT 图分别驻留。以原图 160×160 像素为中心块，在块内统计有局部亮度差异的中间灰阶样点，对符合条件的块按计数排序。40% 档最多选取四成分块；选区和轻模型交界处在 24 个输出像素内混合。适用输入为黑白页，轻模型将亮度重建为中性 RGB。应用集成者应保持彩页原有的 RGB 处理路径。

## 生成轻量图

从 Anime4KCPP v3.2.0 源码取 `core/include/AC/Core/Model/Param/ACNet.p`，以本仓 QuickSRNet 目录提供的 MindSpore schema 和运算节点模板运行以下命令。导出器使用 ACNet 自己的全部系数。输出图的 SHA-256 必须等于 0c3af6ee3ef9c786ff6e2036862497ebfef52c8fe3e30582d9d56776134702cf。重模型按上一级 README 转换。[ACNet 系数](https://github.com/TianZerL/Anime4KCPP/blob/v3.2.0/core/include/AC/Core/Model/Param/ACNet.p) · [ACNet 开源许可](https://github.com/TianZerL/Anime4KCPP/blob/v3.2.0/LICENSE-MIT)

```sh
python3 models/mangajanai-1200p-v1/experiments/regions/export_hdn0.py \
  /path/to/ACNet.p models/quicksrnet-medium-2x ach0.ms --flatc /path/to/flatc
```

## 设备模块

使用 HarmonyOS NDK 的 clang++ 将 `manga_roi.cpp` 编译为 arm64 的 `libmanga_roi.so`，链接 `mindspore_lite_ndk` 和 `ace_napi.z`。从应用的 TaskPool 工作线程调用。输入为紧密排列的 RGBA8888 ArrayBuffer。两份权重使用已校验的本地路径传入；在首次调用过 `prepare(lightPath, heavyPath)` 后，`process(input, width, height, lightPath, heavyPath, budget)` 返回 2× RGBA、原生耗时、首次建图耗时和按行排列的选区位图。预算支持 0、40、100，分别对应全轻量、分区和全 MangaJaNai。实验模块限定一次进程会话绑定同一对权重，试验中按设备序列、实验缓存和页码记录实际结果。源码是实验模块，产品队列的取消和资源管理由宿主另行接入。

六张 680×960 出版页，每页每种方式每台实跑一次。整页模型与独立调用同一权重的基线在四张重复页上解码 RGB 完全一致。197 / 237 的六页原生中位数分别由 3.693 / 4.857 秒降到 1.668 / 2.141 秒。从图片解码到 JPEG 分别由 3.891 / 5.014 秒降到 1.861 / 2.304 秒。轻模型与重模型重建的纹理不同，漏选区域会表现为未重建的网点或较软的小字。受测出版页和设备图片留在本地。
