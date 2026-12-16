# 浏览器工作台

Python 3.11 可直接启动离线演示。打开 [本机工作台](http://127.0.0.1:8765/) 查看仓库中的动画样例。

```bash
python -m web
```

## 从旧入口迁移

在仓库根目录执行下列命令。已有启动脚本可保留端口、数据目录、清单和 Redis 配置，替换入口即可。

| 旧命令 | 新命令 | 用途 |
| --- | --- | --- |
| `python web_demo.py` | `python -m web` | 只读演示和历史任务回放 |
| `python web_api.py` | `python -m web.api` | FastAPI 接口 |
| `python web_redis.py` | `python -m web.worker` | Redis 工作进程 |

[网页模板](../web/static/index.html)、[任务队列](../web/jobs.py)和[产物校验](../web/artifacts.py)由上述入口加载。升级已有服务时，先让旧工作进程完成手上的任务，再在新目录中使用原数据目录启动。

## 回放既有任务

创建 JSON 清单并填写任务目录。目录可写为绝对路径，也可相对于清单的位置填写。标识符使用小写字母、数字和连字符。

```json
[
  {"id": "lesson-a", "title": "课程样例", "path": "runs/lesson-a"}
]
```

```bash
python -m web 8765 --demo-manifest replay.json
```

任务页显示轨迹、教材来源和发布状态。轨迹沿用历史文件中的时间、镜头、动作和审核结果，并计入暂时无法识别的记录。旧账本中没有写入时间的事件只显示已有字段。视频路径可为任务内的相对路径或绝对路径。服务在每次状态查询和视频请求时核对发布标志、目录归属、文件 SHA-256 和同一哈希的教师复核记录。教师退修、复核库读取失败或文件校验失败时，页面暂停播放和下载。已存在教师复核库的运行环境需安装 `requirements-review.txt`，服务以只读方式查询。

## 启用实时生成

```bash
python -m web 8765 --enable-live --data-dir outputs/web
```

实时模式使用 Linux，与项目生成命令共用环境、服务配置和发布流程。支持 15–40 秒的课程，页面表单提交即进入生成队列，并按已配置模型服务计费。实时服务绑定本机回环地址。离线容器可绑定 `0.0.0.0`，将相同端口映射到本机回环地址。远程服务器也可用 SSH 转发同端口访问。

任务表位于数据目录的 `queue.sqlite`。单工作进程按提交顺序执行，同一数据目录由一个服务进程管理。取消排队任务会立即结束排队，取消运行任务会终止本地生成进程及其子进程。已提交到供应商的调用仍可能继续执行和产生费用。

服务重启后继续未取消的排队任务，并尝试一次可安全续跑的中断任务。已有检查点时沿用原任务配置和目录。模型账本若存在未确认调用，镜头账本若有未完成工具调用，或万相缺少提交响应，任务转为等待人工恢复。核对原任务的供应商回执和检查点后，可按既有命令行流程续接。排队时长从提交到首次启动，总时长从提交到最终状态，包含等待和中断期间的时间。

## FastAPI 与 Redis 多进程模式

多个用户同时提交课程时，可将接口进程与制片进程分开。每个工作进程一次处理一部课程。同一台 Linux 主机上的进程共用本地数据目录。单个视频内部仍沿用原有的镜头顺序、模型预算与审核流程。

### 安装与启动

在已有制片环境中安装可选依赖。主机需要可执行的 Redis 服务端，建议使用 Redis 7 或更新的版本。旧的标准库工作台与只读 Docker 演示仍可独立使用。

```bash
python -m pip install -r requirements-web.txt
python -m web.api --port 8765
```

上述命令启动只读 FastAPI 页面，可附加 `--demo-manifest replay.json`。默认不会提交任务。接口规范见 [OpenAPI](http://127.0.0.1:8765/openapi.json)。

实时模式使用同一套制片环境和服务凭据。先停止占用同一端口或同一任务目录的旧版工作台。在各终端进入仓库根目录，确保数据目录和 Redis 地址相同。以下示例使用本机专用 Redis 实例。Redis 只保存可由任务表重建的调度信息。

```bash
export BIOVIDEO_REDIS_URL=redis://127.0.0.1:6381/0
export JOBS="$PWD/../runs/web-live"
mkdir -p "$JOBS/redis"
```

在不同终端分别启动 Redis、接口与工作进程。需要并行制作两部课程时，在第四个终端再执行一次第三条命令。每个终端均需先设置上述环境变量。评估同时在途的模型调用量与费用后再增加进程。

```bash
redis-server --bind 127.0.0.1 --port 6381 --dir "$JOBS/redis" --save "" --appendonly no
python -m web.api --enable-live --data-dir "$JOBS" --port 8765
python -m web.worker --enable-live --data-dir "$JOBS"
```

在 [工作台](http://127.0.0.1:8765/) 提交实时任务将按配置调用制片服务。停止工作进程前，宜先等活动任务结束。只重启接口不会中断独立工作进程。当前实现依赖同一主机的 SQLite、文件锁与子进程管理。

### 调度与恢复

1. 提交时先把任务写入 SQLite，使用唯一幂等键处理重试。Redis 有序集合保存任务编号与提交时间，由空闲进程阻塞领取。
2. 执行前取得对应任务的文件锁并重新读取任务状态。取消、已完成和重复投递不会触发新的制片。制片监督进程继承锁，负责退出时清理其子进程。
3. Redis 短时不可用时，接口仍可持久化任务。空闲工作进程每隔约两秒检查未完成任务并补发队列项，处理 Redis 数据丢失、提交后未通知、领取后进程中断等情况。
4. 已存在审核结果的任务按原记录完成。首次中断且可恢复的任务只自动续跑一次。外部调用回执不明则标记为 `interrupted`，错误码为 `RECOVERY_REQUIRED`。先核对供应商回执再决定是否继续。

实时 FastAPI 的 `GET /metrics` 额外返回 Redis 连通性 `broker_available`、排队数 `queued_jobs` 和执行数 `running_jobs`。连通性只表示当前可以访问 Redis。若排队持续增长，请检查工作进程和数据目录配置。

### 调度基准

测试使用独立目录、临时 Redis、本机 HTTP 和模拟制片命令。无需配置模型密钥。在 Linux 上将 `redis-server` 加入 PATH，随后从仓库根目录执行以下命令。

```bash
python -m pip install -r examples/requirements.txt -r requirements-web.txt -r requirements-review.txt pytest
python -m pytest -q tests/web/test_web_demo.py tests/web/test_web_api.py
mkdir -p outputs
BIOVIDEO_QUEUE_REPORT="$PWD/outputs/queue-benchmark.json" python -m pytest -s evals/performance/benchmark_web.py
```

基准测试由 8 个客户端提交 16 条任务，每条模拟命令等待 0.18 秒。轮换顺序测试原队列、Redis 单进程和 Redis 双进程，每组各运行三轮。报告包含整批耗时、峰值并行数和排队时间。合成任务体现调度与进程开销，真实制片耗时还受供应商限额与渲染资源影响。

[基准脚本](../evals/performance/benchmark_web.py)逐条核对每个任务只启动一次。两次测试各执行 144 个模拟任务，合计 288 个任务全部完成。[逐轮记录](../evals/results/web_queue_results.json)按测试日期保存，每个日期下的结构与脚本输出一致。

| 日期 | 调度方式 | 第 1 轮（秒） | 第 2 轮（秒） | 第 3 轮（秒） | 整批耗时中位数（秒） | 并发峰值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-13 | 原单进程队列 | 7.970 | 8.093 | 8.788 | 8.093 | 1 |
| 2026-12-13 | Redis 单进程 | 6.771 | 7.000 | 7.295 | 7.000 | 1 |
| 2026-12-13 | Redis 双进程 | 3.315 | 3.331 | 3.372 | 3.331 | 2 |
| 2026-12-14 | 原单进程队列 | 14.043 | 13.793 | 13.897 | 13.897 | 1 |
| 2026-12-14 | Redis 单进程 | 12.431 | 12.592 | 12.550 | 12.550 | 1 |
| 2026-12-14 | Redis 双进程 | 6.854 | 6.742 | 6.587 | 6.742 | 2 |

同一批次内，Redis 双进程相对单进程的整批耗时中位数分别缩短 **52.4%** 和 **46.3%**。两次测试的绝对耗时有所不同。复现时，可用 `outputs/queue-benchmark.json` 中的 `median_batch_seconds` 比较同一次测试的三种配置。

## 本机接口

| 方法与路径 | 用途 |
| --- | --- |
| `GET /config` | 查询运行模式和回放样例数量 |
| `GET /runs` | 查看任务和样例 |
| `POST /runs` | 提交教学需求、时长和动画方式 |
| `GET /status/<id>` | 读取队列状态、轨迹、教材来源及视频可用性 |
| `POST /runs/<id>/cancel` | 取消排队或正在运行的任务 |
| `GET /video/<id>` | 读取经校验的 MP4，支持字节范围和 `HEAD` |
| `GET /metrics` | 读取终态任务的计数、时延中位数和第 95 百分位 |

本机写操作要求同源 `Origin`。下方提交示例需要开启实时模式，会按制片服务配置计费。提交时可传入 `Idempotency-Key`，相同标识和参数重复提交会返回原任务，同一标识用于其他参数会返回 409。

```bash
curl http://127.0.0.1:8765/runs \
  -H 'Origin: http://127.0.0.1:8765' \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: lesson-2026-01' \
  -d '{"request":"讲解扩散如何达到动态平衡","duration":20,"backend":"manim"}'
```

将提交响应中的 `id` 填入 `JOB`，用同一编号查看进度。任务结束后，只有状态响应中 `video_available` 为 `true` 的成片可供下载。

```bash
BASE=http://127.0.0.1:8765
JOB=替换为提交返回的任务编号
curl -fsS "$BASE/status/$JOB"
curl -fsS "$BASE/metrics"
# 成片可用后下载
curl -fS "$BASE/video/$JOB" -o "$JOB.mp4"
```

要取消排队或运行中的任务，在设置上述变量后执行以下命令。

```bash
curl -fsS -X POST -H "Origin: $BASE" "$BASE/runs/$JOB/cancel"
```

## 离线测试

```bash
python -m pytest tests/web/test_web_demo.py
```

回归使用独立任务目录、实际 HTTP 请求和 SQLite 队列。教师拒绝和重启分别用真实教师检查点与受控子进程验证。后端计时以真实排队和进程事件计算，使用替代生成命令，生成耗时不能外推至模型服务。

## 容器演示

在仓库根目录构建只读样例服务。镜像仅含网页、离线服务和公开动图，使用非特权用户。打开 [工作台](http://127.0.0.1:8765/) 即可观看。

```bash
docker build -t biovideo-demo .
docker run --rm --read-only -p 127.0.0.1:8765:8765 biovideo-demo
```

[持续集成配置](../.github/workflows/offline.yml)在主分支推送和拉取请求时启动容器，核对离线状态和样例文件，再运行 CPU 渲染与相关回归。
