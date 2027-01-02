# Third-Party Licenses

MAA-SP uses or builds upon the following open-source projects. We are grateful to their authors and contributors.

---

## 1. MaaFramework

- **Repository**: <https://github.com/MaaXYZ/MaaFramework>
- **License**: GNU Lesser General Public License v3.0 (LGPL-3.0)
- **Usage**: Automation framework core, Win32 controller, OCR/vision pipeline runtime, and ProjectInterface v2 protocol.

---

## 2. MXU (MaaFramework Next UI)

- **Repository**: <https://github.com/MaaXYZ/MXU>
- **License**: GNU Affero General Public License v3.0 (AGPL-3.0)
- **Usage**: Desktop GUI shell rendering MAA-SP's ProjectInterface v2 configuration (`interface.json`).

---

## 3. silverpalace-auto

- **Repository**: <https://github.com/Gloaming02/silverpalace-auto>
- **License**: MIT License
- **Copyright**: Copyright (c) 2026 Gloaming02
- **Usage**: Reference and refactored algorithmic logic for Silver Palace card game scoring/strategy and coffee shop automation.

```text
MIT License

Copyright (c) 2026 Gloaming02

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


---

## 4. ok-sp

Pass experience checks adapted on 2027-01-01 from [pass_xp.py](https://github.com/Xicheng-Z/ok-sp/blob/1ca0b56106d534730f532a860d946abcbc365ef4/src/daily_flow/modules/pass_xp.py) for MaaFramework OCR and two-frame verification. Character-agnostic Q/E readiness detectors (`any_ultimate`, `any_skill`) adapted on 2027-01-02 from [combat.py](https://github.com/Xicheng-Z/ok-sp/blob/1ca0b56106d534730f532a860d946abcbc365ef4/src/daily_flow/modules/combat.py). See LICENSE for AGPL-3.0 terms.

- Repository: https://github.com/Xicheng-Z/ok-sp
- Fixed commit: `1ca0b56106d534730f532a860d946abcbc365ef4`
- License: GNU Affero General Public License v3.0 (AGPL-3.0)
- Usage: Reference for training navigation, battle recognition and timing, budgets, queues, and settlement handling.

---

## 5. SilverRoutine

- Repository: https://github.com/redcoolcol-prog/SilverRoutine
- Fixed commit: `2d90dbd6e7d81157116fec677258b9b6ef28e624`
- License: MIT License
- Copyright: Copyright (c) 2026 SVHP contributors
- Adapted recommendation display from src/svhp/activities/redvine/solver.py at 2ba77e02a28da9f3ffb705871c0adb0e8d9a7c01 on 2027-01-01 for MXU.
- Adapted selection synchronization from src/svhp/activities/redvine/runner.py at 2ba77e02a28da9f3ffb705871c0adb0e8d9a7c01 on 2027-01-01. Each toggle requires visual confirmation.
- Adapted the shop speed-label filter from src/svhp/activities/redvine/vision.py at 2ba77e02a28da9f3ffb705871c0adb0e8d9a7c01 on 2027-01-01. Ambiguous balances are rejected.
- Adapted the weekly counter from the same fixed stamina.py on 2027-01-01 for read-only weekly reports.
- Adapted on 2026-12-31 and 2027-01-02 from src/svhp/tasks/stamina.py (combat progress, main carry / rotation burst sequences, Q-animation grace period, full-catalog stage selection, and bright reward detection). MAA-SP validates each step through its own controller.
- Ported on 2027-01-02 from src/svhp/tasks/defend_templates.py at `33e466b74061fbce7f0c138198060492434cd676` (sub-millisecond embedded grayscale templates for yellow-flash parry and red-flash dodge prompts).

```text
MIT License

Copyright (c) 2026 SVHP contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
