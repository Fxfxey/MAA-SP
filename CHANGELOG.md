# Changelog

All notable changes to MAA-SP will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

# MAA-SP 0.1.0-beta.4

发布日期 / Published: 2027-01-02

## 中文

### 新增
- 任务全面精简整合：合并为单一「日常奖励领取」（7 项独立开关）、「历练培养」（覆盖 5 大分类 26 关一条龙）与「竞秘 · 红藤秘弈」（自动打牌/只读算牌合一），并将标题页进场衔接并入公共导航与全部任务入口。
- 新增任意界面自动回退主界面机制（基于金色前景 `green_mask` 模板覆盖 Home、通用关闭、活动公告与相机关闭）。
- 自动战斗新增亚毫秒级黄光化解（鼠标右键）与红光闪避（`Shift`）低延迟响应及通用 Q/E 像素就绪检测。
- 新增历练防卡死加固：战后奖励光团快速环扫与未成形慢转补扫、领奖弹窗渐入稳定校验、中断重启后单次补领未领奖励、动画过渡帧有界重看，以及开打前任务失焦恢复守卫。
- 新增核心纯逻辑底座：多目标历练队列与周本联合预算、按周期隔离的本地断点存储、脱敏 JSONL 账本、集中式安全红线否决器，以及地产一键协助一对一核验引擎。

### 变更
- 界面文案与任务选项统一精简为极简克制风格。
- 国际服与 Epic 独立游戏安装目录（如 `SilverPalaceGamesGlobal`）现已兼容启动器自动反查与游戏窗口核验，同时严格阻断国服/国际服跨服混配。

### 修复
- 修复潜质探索/行装整顿等分类滑动选关与无体力在选阶页误报错问题；修复自动战斗硬门槛导致的技能不释放与卡屏问题。
- 修复红藤秘弈抬起放大手牌 `10→Q` 误识、选牌失败重试前复位、商店漏识价格防误标免费、满槽禁卖空刷、跨槽弹窗防读串、结算去重、跨重试保留刷新次数与知情者数量 2× 放大复核，以及首通多道具结算动态定位银币框。

## English

### Added
- Consolidated tasks into unified `DailyRewards` (7 independent toggles), `Training` (full 5-category / 26-stage catalog), and `CardGame` (auto-play & read-only advice), with title-screen entry merged into shared navigation.
- Added automatic fallback return-to-home from arbitrary pages using gold-foreground `green_mask` templates (Home, Close, Announcement, and Camera close buttons).
- Added sub-millisecond yellow-flash parry (right-click) and red-flash dodge (`Shift`) response along with character-agnostic Q/E pixel readiness detection in training combat.
- Added training anti-stuck hardening: fast + slow forming reward glow scan, popup fade-in stabilization, post-restart single leftover reward claim, bounded transition-frame recheck, and pre-commit focus-loss recovery guard.
- Added pure-logic core modules: multi-target training queue & weekly budget planner, cycle-isolated daily progress store, sanitized JSONL execution ledger, centralized safety redline guard, and 1-to-1 real-estate one-key assist verifier.

### Changed
- Simplified UI task labels, options, and descriptions across Chinese locale resources.
- Extended Global/Epic separate game install directory support (e.g. `SilverPalaceGamesGlobal`) for launcher discovery and window verification while strictly blocking CN/Global cross-matching.

### Fixed
- Fixed category card scrolling axes, zero-stamina stage-page exits, and combat skill trigger / static-frame stall issues.
- Hardened Redvine card game against raised `10->Q` misreads, pre-reset on selection retry, missing-price free-item mislabeling, full-slot empty rerolls, cross-slot popup bleed, settlement double-counting, cross-retry refresh tracking with 2x zoomed knower count verification, and dynamic silver-coin amount ROI on multi-item first-clear screens.

# MAA-SP 0.1.0-beta.3

发布日期 / Published: 2026-12-30

## 中文

### 新增
- 新增历练选关任务，支持实拍覆盖的分类、关卡和 30/60 点费用档位。
- 新增历练单场战斗任务，支持手动进场后的普通历练接管、目标识别、Q 尝试和战斗结束停留。
- 增加统一历练副本清单与精力预算逻辑，覆盖预留精力、场数上限和总预算。
- 更新三个上游项目的复用规则与第三方许可记录。

### 变更
- 历练精力巡查复用统一副本费用清单。

### 修复
- 修正 SilverRoutine 上游功能范围记录。

## English

### Added
- Added training stage selection for the categories, stages, and 30/60-point costs covered by local captures.
- Added a single-run training combat task for manually entered ordinary training, objective recognition, Q attempts, and safe stop after combat.
- Added a shared training target catalog and stamina budget logic with reserves, round limits, and total budgets.
- Updated upstream reuse rules and third-party license records for the three reference projects.

### Changed
- Training stamina reports now use the shared target cost catalog.

### Fixed
- Corrected the documented SilverRoutine feature scope.

## [Unreleased]

### 新增
- 新增「日常巡查」预设，支持查看声望进度和估算历练次数，可预留 0、30、60 或 120 点精力。
- 新增「领取邮件附件」「领取成就奖励」及「邮件与成就」预设，支持从大世界或主菜单自动进入并返回。

### Added
- Added reputation and training stamina reports with configurable reserves and a combined daily check preset.
- Added mail and achievement collection tasks and a combined preset with automatic navigation from the world or main menu.

### 变更
- 前台控制器使用 ScreenDC，在任务取帧时尝试将已绑定的游戏窗口切回前台。

### Changed
- The foreground controller uses ScreenDC to attempt to bring the bound game window to the foreground when capturing a frame.

### 修复
- 将「自动打开游戏」后的进场流程加入完整日常预设。
- 地产协助改为点击实测圆形按钮，赠礼侧写页优先处理已有「赠礼」按钮。
- 红藤任务失败后运行关闭流程，并加入牌桌专用退出按钮识别。
- 咖啡暂停页退出点击移至实测按钮中心。
- 修复大世界「功能轮盘」与 Tab 键提示被合并识别时，日常任务无法自动打开主菜单的问题。
- 咖啡工坊可以在暂停、制作和结算画面重新接管。速刷点击暂停页的退出图标，待确认的领奖在重跑时会阻止重复提交。

### Fixed
- Included world entry after launcher startup in the full-daily preset.
- Aligned estate assist and profile gift actions with the observed buttons.
- Routed card task failure through cleanup and added the game-specific exit icon.
- Recentered the coffee pause-screen exit click.
- Restored automatic menu entry when the world HUD grouped the function wheel label with its Tab shortcut.
- Enabled coffee shop recovery from live gameplay and settlement screens and blocked duplicate claims after interrupted runs.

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
