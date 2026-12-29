# Changelog

All notable changes to MAA-SP will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

# MAA-SP 0.1.0-beta.2

发布日期 / Published: 2026-12-29

## 中文

### 新增
- 增加独立的邮件与成就当前页领奖任务，要求识别对应页面与亮态按钮，并在点击后复核领取状态。
- 增加红藤秘弈只读算牌建议与基础分显示，不自动出牌。

### Changed
- 扩展「仅领奖」和侦探行令当前纪事范围选项。
- 咖啡工坊增加单次领奖上限、速刷余额复核和行程预留选项。
- 城中漫游领奖后增加短时观察，以发现延迟出现的足迹礼盒。

### Fixed
- 修正生命周期和自定义玩法的控制器输入等待共享与停止处理。

## English

### Added
- Added a standalone mail and achievement claim task for the current page. It requires the matching page and a bright claim button, then verifies the post-claim state.
- Added read-only Redvine card advice and base-score display. Cards are not played automatically by this task.

### Changed
- Expanded the rewards-only preset and detective pass current-chronicle options.
- Added a per-run coffee claim limit, quick-run balance checks, and schedule reserves.
- Added a short post-claim observation window for delayed city-roaming progress gifts.

### Fixed
- Improved shared controller input, wait, and stop handling across lifecycle and custom gameplay loops.

### Added
- 增加独立的邮件与成就当前页领取任务。领取依据页面与亮态按钮双重识别，完成后复核目标按钮状态。

## [0.1.0-beta.1] - 2026-12-29

### 首次公开测试
- 支持通过官方启动器打开游戏，并从已登录的标题页进入大世界。
- 新增「仅领奖」预设，依次处理地产收益、城中漫游和侦探行令。默认不派遣、不送礼、不消耗空闲行程，结束后保留游戏窗口。
- 已确认国际服启动、进场和仅领奖路径。国服及本周、本期纪事切页仍待实测。

### Added
- Launcher and world entry for signed-in players, plus a rewards-only preset covering estate income, city roaming and the detective pass. The preset leaves the game open.
- Initial project structure based on MaaFramework ProjectInterface v2 and Python Custom Agent.
- Public governance files (`LICENSE`, `THIRD_PARTY_LICENSES.md`, `SECURITY.md`, CI workflow).
- Core Python utilities for coordinate mapping, atomic config I/O, redacted logging, and Win32 window/process matching.
- Automated asset validation script (`tools/validate_assets.py`) and unit test suite.
