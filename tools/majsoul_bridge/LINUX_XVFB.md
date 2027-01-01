# 雀魂 Linux Xvfb 自动化测试部署手册（路线 B）

本方案在 Linux 服务器上以 `Xvfb` 虚拟屏 + SwiftShader WebGL2 运行 `MahjongCopilot`（`31be3de`），不依赖系统 root CA、不占用 GPU（模型走 CPU `serve_mjai_bot.py` 监听 `127.0.0.1:18765`，避开已占用的 `8765`）。

## 已应用的 4 处 Linux 补丁（`/data/MahjongCopilot`）
1. `install.py` 注册 `LLM_Mahjong` 插件并转发 `end_kyoku` / `end_game`。
2. `bot/factory.py` 将 `BotMortalLocal` 改为懒加载，轻量化 venv 无需安装 `torch`/`riichi`。
3. `mitm.py` + `common/utils.py`：开启 `stream_large_bodies="1m"`（修复 46 MB `.wasm.gz` 卡死），Linux 跳过系统 CA 安装、改由 Playwright `ignore_https_errors=True` 信任测试代理。
4. `game/browser.py`：Linux 启用 SwiftShader WebGL2 参数并读取 `MC_CHROME_EXEC` 复用本机缓存的 `chromium-1208`。

## 仿人作息默认约束（`schedule_policy.py`）
- 单轮最长连续打 **120 分钟**（`--max-session-min 120`）
- 轮间休息至少 **60 分钟** + `0–15 分钟`随机抖动（`--cooldown-min 60`）
- 每日总时长上限 **8 小时**（`--max-daily-min 480`）
- 每日场次上限 **30 场**（`--max-daily-games 30`）
- 活跃时段默认本地时间 **`09:30–23:00`**（剩余不足 `25` 分钟不开新场）
- **优雅收尾**：触达上限只关闭 `auto_join_game`，等当前对局自然打完才关浏览器并进冷却
- **状态持久化**：`scheduler_state.json` 原子写入，重启不重置当日额度与冷却时间
- **安全停机**：登录失效/风控验证码（`180s` 未见大厅）、主线程异常或连续 `3` 次局内报错，自动截图 `last_error.png` 并写 `NEEDS_ATTENTION` 后退出

## 常用命令

### 1. 离线端到端冒烟（无外网）
```bash
/data/MahjongCopilot/venv/bin/python \
  tools/majsoul_bridge/xvfb_runner.py --mode smoke \
  --ckpt /data/LLM_Mahjong/experiments/exp124s2_S2/games_256000000.pt
```

### 2. 首次一次性手动登录（VNC 仅监听 `127.0.0.1:5999`）
```bash
/data/MahjongCopilot/venv/bin/python \
  tools/majsoul_bridge/xvfb_runner.py --mode login \
  --ms-url https://game.maj-soul.com/1/
```
在您本地电脑建 SSH 隧道并用 VNC 客户端连 `127.0.0.1:5999` 登录小号：
```bash
ssh -N -L 5999:127.0.0.1:5999 <服务器地址>
```
进入大厅后在服务器端 `Ctrl+C` 保存持久化 profile（`/data/MahjongCopilot/browser_data`）。

### 3. 启动定时自动化测试
```bash
/data/MahjongCopilot/venv/bin/python \
  tools/majsoul_bridge/xvfb_runner.py --mode run \
  --ms-url https://game.maj-soul.com/1/ \
  --level 0 --game-mode 4S \
  --ckpt /data/LLM_Mahjong/experiments/exp124s2_S2/games_256000000.pt \
  --exp-dir /data/LLM_Mahjong/experiments/majsoul_xvfb_live
```
（`--level`: `0=铜 1=银 2=金 3=玉 4=王座`；`--game-mode`: `4S=四人南 4E=四人东`；加 `--attach-vnc` 可随时本地隧道旁观。）
