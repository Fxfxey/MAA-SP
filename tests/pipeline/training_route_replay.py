"""Exercise transitions on real screenshots with explicitly simulated balances/results."""


def exercise_replay(still, samples, events, *, double_result=False):
    shots = {
        i: still(f"cap_{i:03}.png") for i in (14, 1, 41, 74, 88, 89, 90, 91, 92, 83, 84, 85, 86)
    }
    # Simulate single rewards by removing the double tags; the original is a double result.
    result = shots[86].copy()
    if not double_result:
        result[344:366, 380:645] = result[310:332, 380:645]
    popup = shots[85].copy()
    popup[18:60, 1150:1230] = shots[92][18:60, 1080:1160]
    second = popup.copy()
    # Substitute the 3 from the 30-point label for the leading 6 in 67.
    second[34:48, 1165:1175] = shots[92][614:628, 1136:1146]
    phase = 0
    seen = 0
    clip = iter(samples.values())

    def capture():
        nonlocal seen, phase, clip
        for event in events[seen:]:
            seen += 1

            if phase in (9, 14):
                assert event in (69, 81, (640, 360))
                continue
            if phase in (11, 16):
                assert event == 70
            if phase in (12, 17):
                assert event == (754, 509)
            if phase == 13:
                assert event == (809, 659)
                clip = iter(samples.values())
            phase += 1
        if phase in (9, 14):
            image = next(clip, None)
            if image is not None:
                return image
            phase += 1
        pages = [
            14,
            1,
            41,
            74,
            88,
            89,
            90,
            91,
            92,
            None,
            83,
            84,
            popup,
            result,
            None,
            83,
            84,
            second,
            result,
        ]
        page = pages[phase]
        return shots[page] if isinstance(page, int) else page

    return capture
