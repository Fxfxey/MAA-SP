# MAA-SP

基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 与 [MXU](https://github.com/MaaXYZ/MXU) 的《白银之城（SilverPalace）》PC 端自动化日常助手（开发中）。

## 首版功能

- 在国服和国际服之间选择目标客户端，通过官方启动器启动已登录的游戏。
- 识别标题页进入大世界，处理可识别的月卡领取页面。
- 使用「仅领奖」依次领取地产收益、城中漫游任务和足迹礼盒、侦探行令当前纪事与行录奖励。该预设不派遣、不送礼、不消耗空闲行程，结束后保留游戏窗口。

请手动处理账号验证、公告和客户端更新。不要同时运行多个游戏窗口。本工具不上传日志或截图。

遇到画面无变化或奖励结果不明时，请先在游戏中核对。Agent 保存的游戏调试截图会遮盖标准 16:9 画面左下角的 UID 区域，其他位置的昵称、账号信息仍需在分享前自行检查。

## 使用前提

- **操作系统**：Windows（PC 客户端）
- **权限要求**：需以管理员权限运行（与游戏进程权限匹配）
- **游戏设置**：简体中文界面，16:9 分辨率（推荐 1920×1080 窗口化或全屏），窗口不可最小化
- **交互方式**：游戏不接受后台点击，运行时会占用前台鼠标与键盘

## 下载与运行

下载 [MAA-SP v0.1.0-beta.1 Windows x64 测试版](https://github.com/Fxfxey/MAA-SP/releases/tag/v0.1.0-beta.1)，完整解压 ZIP，右键以管理员身份运行 `MAA-SP.exe`。

首版开放自动启动、进入大世界及三项领奖。请使用简体中文，先在官方启动器完成登录和更新。到达大世界后选择「仅领奖」，核对目标区服、任务和选项，再开始运行。已测试国际服常用路径，国服和本周、本期纪事切页仍待验证。

## 开源协议与致谢

- 本项目以 [GNU AGPL-3.0](./LICENSE) 开源。
- 自动化底座由 [MaaFramework](https://github.com/MaaXYZ/MaaFramework)（LGPL-3.0）驱动，桌面端 UI 采用 [MXU](https://github.com/MaaXYZ/MXU)（AGPL-3.0）。
- 竞秘打牌与咖啡工坊算法参考并重构自 [Gloaming02/silverpalace-auto](https://github.com/Gloaming02/silverpalace-auto)（MIT）。完整第三方许可声明见 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)。

## 免责声明

本项目为非官方的个人开源自动化工具，与《白银之城》游戏开发商及运营方无任何关联。请在使用前自行确认符合游戏服务条款，使用本工具所产生的任何风险由使用者自行承担。
