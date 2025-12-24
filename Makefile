.PHONY: all sync download train

# 1. 定义一个默认目标（通常叫 all），放在第一个位置
# 当你输入 'make' 时，它会找 'all'，发现 'all' 依赖 'train'，于是去执行 'train'
all: train

# 2. 定义 sync 任务（这是基础，不依赖别人）
sync:
	uv sync

# 3. 定义 download 任务
# 冒号后面的 'sync' 表示：执行 download 之前，必须先执行 sync
download: sync
	uv run utils/download.py

# 4. 定义 train 任务
# 冒号后面的 'download' 表示：执行 train 之前，必须先执行 download
train: download
	uv run train/main.py