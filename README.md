# 随机实验语言的抽样身份与成对执行

试次从 0 编号。共享值按试次和声明的命名空间关联。分布在本地使用有限离散集合，演练输入全为合成。reference 是本地模拟入口可按试次提供的固定抽样记录，与 seed 模式分开使用。revised 声明叠加在 comparison 模型上，conflict 文件单独编译。

## 资料入口

`inputs` 保存独立的合成源文件与场景。文本使用 UTF-8，清单与文件内容绑定。JSON 文件给出本地目标能力、模拟事件、配置或请求。带标识的多条场景可分别读取。

本地使用 Python 3.11 与标准库。下面的命令清点资料完整性，并检查命令行入口及变更检测。

```sh
python3 inventory.py inputs
python3 -m unittest discover -s tests -v
```

## rexlib：支持对照运行的随机实验语言

`rexlib/` 实现语言本身，`runrex.py` 是命令行入口（建议用 `python3 -I` 运行，
避免不可信输入目录中的同名模块被导入）。模型可声明：

* `shared` / `independent` 随机来源，来源带 `key`（trial/group/step）与
  有限离散 `uniform(...)` 分布；共享来源用 `name "..."` 指明共享命名空间；
* 带随机白名单的局部过程（`proc ... allows ...`），过程内只能抽白名单来源，
  且共享来源不得在过程内抽样；
* 条件采样（未选分支不消耗任何样本）、定界循环 `repeat ... as ...` 与
  `stop if` 停止条件；
* 修订声明 `extend ... { optional ... at start; inspect until step N }`。

### 抽样身份（不使用源码行号）

每个抽样站点的身份由结构性路径派生：来源、共享命名空间、试次、组、步骤、
以及来源内出现序号。

* 共享来源身份不含组：两个试次组在同一命名空间的同名抽样是同一份样本；
* 独立来源身份含组与步骤，两组抽样各自独立；
* 同一来源连续抽两次由出现序号区分；一个样本被多个表达式复用不产生新抽样；
* 循环延长/缩短、新增独立观测都不会改变既有站点身份；
* 来源声明（分布/键）变化时，即使身份字符串相同也会被标记为声明漂移、
  不可比较，模型标识 `model_id` 同步变化。

### 命令行入口

```sh
# 编译：站点、共享声明、停止前抽样存在性解释
python3 -I runrex.py compile inputs/models/comparison.rand --text
python3 -I runrex.py compile inputs/models/comparison.rand --revision inputs/models/revised.rand
# 共享声明要求不同分布时编译失败（退出码 2）
python3 -I runrex.py compile inputs/models/conflict.rand

# 执行：step/block/wide 三种批大小；--reference 切换固定抽样记录模式
python3 -I runrex.py run inputs/models/comparison.rand inputs/runs.json --profile wide
python3 -I runrex.py run inputs/models/comparison.rand inputs/runs.json --reference

# 重试：短批重发不改变共享样本，边界试次（同时在 completed/resend）逐身份复核
python3 -I runrex.py retry inputs/models/comparison.rand inputs/runs.json

# 对照分析：配对风险差异、单侧点及未配对原因、实际停止点、贡献来源追溯
python3 -I runrex.py compare inputs/models/comparison.rand inputs/runs.json --reference --trial 3 --step 0

# 查询每个共享样本实际满足了哪份共享声明
python3 -I runrex.py share inputs/models/comparison.rand inputs/runs.json

# 跨修订的身份级比较（稳定/漂移/新增/消失）
python3 -I runrex.py versions inputs/models/comparison.rand inputs/models/revised.rand inputs/runs.json
```

### 工作台 API

```python
from rexlib import Workbench
wb = Workbench(seed="training-404")
wb.load_model("inputs/models/comparison.rand", "base")
report = wb.run("base", trials=range(8), batch_size=3)
analysis = wb.compare()                       # 配对/单侧统计与停止点
wb.shares("base")                            # 共享身份 -> 共享声明
wb.existence("base")                         # 循环中停止前实际存在的抽样
```

### 关键保证（由 `tests/test_rexlib.py` 固化）

* 批大小 1/3/8 的全部抽样身份与取值逐身份一致；
* 共享 ambient 每试次仅一份样本，两个试次组取同值；
* 未选 `if` 分支不消耗样本；提前退出试次不混入后续风险统计；
* reference 回放与固定记录一致，提前退出导致的剩余记录会登记而非误用；
* 重试重发的身份取值与首次运行一致，否则报错；
* 修订只新增身份（calibration、延长循环到达的新 step），既有身份零漂移；
* 分布改动产生声明漂移，同身份字符串也判定为不可比。

`examples/` 提供条件采样（`conditional.rand`）与连续两次抽样/变量复用
（`double_draw.rand`）两个补充模型。
