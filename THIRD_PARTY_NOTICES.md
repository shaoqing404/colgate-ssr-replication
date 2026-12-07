# 第三方材料与署名

## 论文、图表及图 5 实验输入

Benjamin F. Maier、Ulf Aslak、Luca Fiaschi、Nina Rismal、Kemble Fletcher、Christian C. Luhmann、Robbie Dow、Kli Pappas 和 Thomas V. Wiecki 合著 *LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings*。本仓库使用 2025 年 10 月 27 日的 arXiv:2510.08338v3。作者在该版本的 arXiv 页面选择了 **Creative Commons Attribution 4.0 International（CC BY 4.0）**。该许可允许分享及改编，包括商业用途。分享时须保留署名、来源、许可信息，并说明所作更改。[论文版本与许可入口](https://arxiv.org/abs/2510.08338v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans) · [法律文本](https://creativecommons.org/licenses/by/4.0/legalcode.en)

| 仓内材料 | 来源及处理 |
|---|---|
| [论文 PDF](原始资料/高露洁与PyMC-SSR论文-v3.pdf) 与 [TeX 源码归档](论文复现/原件/arXiv-2510.08338v3-source.tar.gz) | 分别对应 arXiv 的 [PDF](https://arxiv.org/pdf/2510.08338v3) 和 [源包](https://arxiv.org/src/2510.08338v3)，文件内容与该版本一致。源包含正文、原图和编译元数据。 |
| [图 5 图片](论文复现/公开概念实验/figure5.png) 与 [示例实验配置](论文复现/公开概念实验/experiment.json) | 图片由论文第 11 页图 5 截取并转换为 PNG。实验配置转录图中 AURAFOAM 替代产品卡的英文文案。[模型调用记录](论文复现/公开概念实验/observed/raw.jsonl) 的输入中也包含该文案。上述原图和文案按同一署名和许可使用。 |
| [五档分布与均分图](论文复现/分布重算/)、[散点与条件对照](论文复现/图表重算/) 及 [扩展计算](论文复现/扩展实验/) | 本项目从发表的图表提取柱高、点坐标、分布或表格数值，重算统计量，并重新绘制部分图表。论文中可识别的图文表达沿用上述署名及许可。 |

论文只对作者有权许可的材料授予相应权利。商标、第三方单独标注的权利和研究中未公开的个体调查记录不在该授权范围内。

## PyMC Labs 官方评分实现

PyMC Labs 的 *semantic-similarity-rating* 用于对照两套 SSR 评分实现。[随附源包](论文复现/原件/semantic-similarity-rating-v1.1.0.tar.gz) 是 v1.1.0 对应提交 `86dcd2597c7824e4fd6546b884c5500c43a4b022` 的原样归档，内含上游版权和许可文件。此版本未附单独的 `NOTICE`。[上游发布](https://github.com/pymc-labs/semantic-similarity-rating/releases/tag/v1.1.0) · [固定提交](https://github.com/pymc-labs/semantic-similarity-rating/tree/86dcd2597c7824e4fd6546b884c5500c43a4b022)

上游在同一提交中给出了不一致的许可证标注。根目录 `LICENSE` 是 **Apache License 2.0** 全文。`README.md` 和 `pyproject.toml` 则标为 **MIT**。随包保留了这三份文件的原文。两种标注的关系以上游权利人澄清为准。[上游 LICENSE](https://raw.githubusercontent.com/pymc-labs/semantic-similarity-rating/86dcd2597c7824e4fd6546b884c5500c43a4b022/LICENSE) · [上游 README](https://raw.githubusercontent.com/pymc-labs/semantic-similarity-rating/86dcd2597c7824e4fd6546b884c5500c43a4b022/README.md) · [上游包元数据](https://raw.githubusercontent.com/pymc-labs/semantic-similarity-rating/86dcd2597c7824e4fd6546b884c5500c43a4b022/pyproject.toml)

本项目的 [原创内容权利声明](LICENSE) 仅适用于本项目独立创作的表达。上游许可直接适用于相应材料。
