# 离线示例

在仓库根目录执行 `python -m pip install -e .`。以下示例均无需模型凭据。

| 命令 | 观察什么 |
| --- | --- |
| `python examples/context_handoff.py` | 下一镜继承开口终值 0.8 和轮廓颜色，前镜的时间窗口与标签事件留在前镜。 |
| `python examples/tool_replay.py` | 用真实 SQLite 账本和模拟素材工具执行两次相同请求。重新打开数据库后复用结果，工具只执行一次。 |
| `python examples/diffusion.py` | 在 CPU 上渲染 5 秒动画，并检查画布布局、视频解码和运动。需要 FFmpeg、ffprobe 和字体。 |

前两个示例直接打印 JSON。第三个示例默认写入 `outputs/diffusion/`，再次运行时可用 `--output` 指定新的空目录。[运行指南](../docs/usage.md#离线示例)提供环境要求和视频检查说明。
