#!/bin/bash
# 纯 Decode 测试用的 "Fake Prefill" decode 节点：在 Flash 常规启动参数上加 PD decode 模式 + fake 传输后端。
# 请求直接发到这个节点（不经 router、不带 bootstrap_host）即走 fake 传输：
#   不做 prefill、不传 KV，直接分配 KV 进入 decode（见 sglang srt/disaggregation/utils.py:_is_fake_transfer）。
# 其他参数（模型、端口、MAXRUN、MEMFRAC 等）与 ../launch_server_flash.sh 相同，可用同样的环境变量覆盖。
exec "$(dirname "$0")"/../launch_server_flash.sh \
  --disaggregation-mode decode --disaggregation-transfer-backend fake "$@"
