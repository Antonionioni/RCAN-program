# RCAN 单图像超分辨率复现

本项目围绕论文 *Image Super-Resolution Using Very Deep Residual Channel Attention Networks*（ECCV 2018）开展学习与复现准备，关注 RCAN 如何通过残差中的残差（RIR）结构训练深层网络，并利用通道注意力（CA）增强有效特征。

## 方法简介

RCAN 先提取低分辨率图像特征，再通过由残差组和残差通道注意力块（RCAB）组成的 RIR 主干提取深层特征，最后上采样并重建超分辨率图像。RIR 中的多级残差连接有助于特征与梯度传递，CA 则根据通道响应自适应调整特征权重。

## 数据集

已整理 80 张来自 Picsum 公共图片服务的图像，按场景分为 8 类，每类 10 张，并保留来源页和作者信息。

- `RCAN_experiment_images_raw/`：原始 JPG 图像及来源清单。
- `RCAN_experiment_images_bmp/`：由原始 JPG 转换的 BMP 图像；仅做格式转换。
- [`selected_manifest.csv`](RCAN_experiment_images_raw/selected_manifest.csv)：原图文件、类别、尺寸、来源链接和作者信息。
- [`bmp_manifest.csv`](RCAN_experiment_images_bmp/bmp_manifest.csv)：BMP 文件与原始 JPG 的对应关系。


## 资料

- [阅读笔记](rcan_paper_notes.docx)
- [RCAN 结构与原理详解](rcan_detailed_knowledge_explanation.docx)
- [原始图像数据说明](RCAN_experiment_images_raw/README.md)
- [BMP 图像数据说明](RCAN_experiment_images_bmp/README.md)
