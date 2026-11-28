# 随机实验语言的抽样身份与成对执行

试次从 0 编号。共享值按试次和声明的命名空间关联。分布在本地使用有限离散集合，演练输入全为合成。 reference 是本地模拟入口可按试次提供的固定抽样记录，与 seed 模式分开使用。 revised 声明叠加在 comparison 模型上，conflict 文件单独编译。

## 资料入口

`inputs` 保存独立的合成源文件与场景。文本使用 UTF-8，清单与文件内容绑定。JSON 文件给出本地目标能力、模拟事件、配置或请求。带标识的多条场景可分别读取。

本地使用 Python 3.11 与标准库。下面的命令清点资料完整性，并检查命令行入口及变更检测。

```sh
python3 inventory.py inputs
python3 -m unittest discover -s tests -v
```
