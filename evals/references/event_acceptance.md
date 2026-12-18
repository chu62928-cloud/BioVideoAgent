# 逐事件验收

以播放器时间定位画面。对两部可解码视频各抽取九帧，再在选定窗口抽取十三帧。审核器需给出起始、中间、结束三帧和同一个体的定位依据。定位脚本用于独立实验，实验结果不自动批准教学成片。

| 教学事实与可见事件 | 原文和素材 | 可复核位置与决定 |
| --- | --- | --- |
| 帝王蝶在马利筋上产卵，幼虫孵化、取食卵壳、取食叶片 | 国家公园管理局正文第 4 段 | 这四项均有文字依据。本轮缺少对应时序帧，取食叶片也没有固定的运动方向。 |
| 帝王蝶幼虫悬挂、蜕皮露蛹 | 同篇第 5 段内的化蛹视频链接，另查亚利桑那州立大学阶段图 | 教学页的 J 形幼虫、早期蛹及蛹图分别只有一帧。可据此核对外观，两个动作均缺少可确认同一个体的连续帧。 |
| 蛹壳变硬 | 同篇第 5 段 | 原文支持硬化。颜色、轮廓不足以测定硬度，保留文字证据。 |
| 蛹内发育、羽化前可见橙黑色、蛹壳裂开 | 同篇第 5 段 | 内部发育的逐帧外观缺依据，羽化前颜色有文字依据但缺前后帧，此段对壳裂开的具体动作缺少直接描述。 |
| 水稻萌发时，中央种子上缘出现突起并伸长 | 水稻论文结果段与补充视频 S1 | 4.905、6.949、9.810 秒，参照左右两粒种子的位置。可定位突起，器官身份仍需清楚的标识。图 3C、D 的群体萌发率可支持统计比较。 |
| 触碰后同一片含羞草叶上的小叶闭合 | 含羞草论文图 1a 与补充视频 1 | 0、5.000、6.250 秒，沿同一叶轴核对张开、中间、闭合三种画面。片内实验时钟与播放时间不同。 |

[帝王蝶原文](https://www.nps.gov/articles/netn-species-spotlight-monarch.htm) · [帝王蝶阶段图](https://askabiologist.asu.edu/monarch-life-cycle) · [水稻论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11571745/) · [含羞草论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9663552/)

## 同池负例

将同一水稻视频的九帧分别按原顺序、倒序、重复最后一帧和中途更换个体四种方式提交审核。每组使用相同问题、一次视觉调用。四次模型调用分别用时 7.41、9.06、10.69、8.95 秒。原顺序通过，倒序及重复终态被拒，跨个体拼接被误收。三个负例正确拒绝两个。该错误样本保留作后续个体跟踪的回归输入。

## 复跑

从论文的补充材料取得视频，也可从公共档案的同一文件复核。水稻视频 SHA-256 为 47def7783b2862b1b90165d502fb41e6049691bdc95058464e52ba9d7a27e66b，含羞草视频为 ad843770e970891d4ea59a2ae63d47315651216a8c8566f55708f5a61e24525e。

[水稻原视频](https://pmc-oa-opendata.s3.amazonaws.com/PMC11571745.1/12870_2024_5808_MOESM3_ESM.mp4) · [含羞草原视频](https://pmc-oa-opendata.s3.amazonaws.com/PMC9663552.1/41467_2022_34106_MOESM4_ESM.mp4)

在 Code2Video 目录使用配好视觉模型的环境运行。输出含原片和抽帧哈希、抽帧位置、原始审核意见与决定。

~~~sh
PYTHONPATH=.:src python evals/references/localize_event.py seed.mp4 https://pmc.ncbi.nlm.nih.gov/articles/PMC11571745/ 'On the middle rice seed, a small shoot or root emerges and extends beyond the upper seed outline.' seed-review
PYTHONPATH=.:src python evals/references/challenge_event_frames.py seed-review seed-challenges
~~~

## 跨个体误判修复

旧审核接受了模型对同一个体的布尔判断和一段标志描述。第 4 帧来自中央种子，第 5 帧来自右侧种子。重新询问模型时，它还可能把事件起点移到换样之后。定位器现在对整个送审序列检查身份，包括起点之前的画面。视觉模型定位目标标志区域，OpenCV 的 SIFT 特征匹配核对相邻帧并记录有效点数和断点；有原视频时可在低置信边界加密采样。重复终态另有内容哈希检查。运行环境使用 opencv-python-headless==4.12.0.88。

用原始回复与一组重新生成的回复分别回放，均拦截了换样、倒序与重复终态，换样定位在第 4→5 帧。水稻原视频定位成功。九张离散原顺序图片在暗首帧处证据不足，两个回放均返回未确认。含羞草原视频在冻结回复下通过，重新生成的标志区域在第 4→5 帧跟踪失败。统计限于本组受控回放。

### 接入分镜与镜头审核（2026-12-07）

真实来源的水稻和含羞草片段均通过粗定位、细定位和个体连续性检查。水稻三帧在原片 4.701、6.233、8.788 秒，含羞草为 0、4.375、7.500 秒。复用上轮已缓存的模型回复，补做含羞草细检及标志区域定位。在同一批水稻画面上，原顺序通过，倒放、重复终态和跨个体拼接均被拒绝。局部特征点稀少时增加两种核对方式：曝光突变时检查局部纹理与全图布局，快速运动时增加相邻采样密度。

在 Code2Video 目录中，先冻结事实，按事实内容选择对应的已核验事件，再继续运行。AUDIT_DIR 是事件定位器的输出，SOURCE_VIDEO 是相应原片，CLAIM_ID 取自第一步的输出。

```bash
python generate_biology_video.py --request "$REQUEST" --output "$TASK_DIR" --freeze-only
PYTHONPATH=src python -m biovideoagent.retrieval.event_references "$TASK_DIR" "$AUDIT_DIR" "$SOURCE_VIDEO" "$CLAIM_ID"
python generate_biology_video.py --output "$TASK_DIR" --resume
```

服务器 runs/event-integration-1207/request-replay 保存两部素材的请求级验证。使用测试事实与手选镜头，检查分镜请求的事件描述和原片时刻、生成上下文的事实绑定，以及视觉审核请求中的三张原图、图序和哈希。审核请求在模型调用边界截取。阶段验收尚未衡量新参考帧对完整成片的影响。
