# 英文超长多轮记忆 Benchmark

这是一个用于构建英文超长多轮对话记忆 benchmark 的纯 Python 工程。它提供：

- 可配置的英文对话生成器
- 统一的数据集 schema
- 自动评分器
- 基线评测脚手架
- 基于标准库 `unittest` 的测试

## 设计目标

- 面向 **1M-2M tokens** 的超长上下文记忆评测
- 通过“稀疏关键事实 + 大量同主题干扰”测长期记忆
- 使用英文对话数据，支持程序化生成和自动评分
- v1 不处理冲突更新，只测长程记忆保留与检索

## 快速开始

生成一个较短的开发样本集：

```bash
python3 -m ulm_benchmark.cli generate \
  --output data/dev_samples.jsonl \
  --num-samples 3 \
  --target-tokens 12000 \
  --num-turns 48 \
  --num-facts 10 \
  --num-questions 8 \
  --distractor-density 0.82
```

运行两个内置基线：

```bash
python3 -m ulm_benchmark.cli evaluate \
  --input data/dev_samples.jsonl \
  --baseline oracle

python3 -m ulm_benchmark.cli evaluate \
  --input data/dev_samples.jsonl \
  --baseline tail
```

调用兼容 OpenAI Chat Completions 的真实模型 API：

```bash
python3 -m ulm_benchmark.cli evaluate-api \
  --input data/dev_samples.jsonl \
  --output reports/glm_dev_eval.json
```

默认会先读取仓库根目录的 `.env`。示例：

```dotenv
ULM_API_BASE_URL=https://open.bigmodel.cn/api/paas/v4
ULM_API_KEY=your_api_key
ULM_MODEL=glm-5.1
ULM_TIMEOUT_SECONDS=600
ULM_MAX_OUTPUT_TOKENS=2048
ULM_TEMPERATURE=0
```

运行测试：

```bash
python3 -m unittest discover -s tests -v
```

## 数据格式

每条样本都包含以下字段：

- `id`
- `messages`
- `gold_facts`
- `questions`
- `answers`
- `metadata`

其中：

- `messages` 为完整多轮对话
- `questions` 为最终统一发问的问题列表
- `answers` 为标准答案
- `metadata` 记录 token 长度、轮次数、干扰密度、难度等

## 目录结构

```text
ulm_benchmark/
  cli.py
  generator.py
  harness.py
  schema.py
  scoring.py
  tokenization.py
tests/
```

## 实现说明

- 默认 token 估算采用轻量规则分词，适合离线构造和长度控制。
- 生成器优先保证样本结构和难度机制一致；真正生成 1M-2M token 样本时建议分批写盘。
- 内置 `oracle` 基线用于验证题目可解，`tail` 基线模拟只看末尾窗口的模型退化。
- `evaluate-api` 通过 OpenAI 兼容接口调用真实模型，默认会先读取仓库根目录 `.env`，再读取当前环境变量。
