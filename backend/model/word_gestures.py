from __future__ import annotations


STATIC_WORD_GESTURES = {
    "GOOD": "lateral thumbs-up proxy — output: good",
    "BAD": "thumbs-down proxy — output: bad",
    "STOP": "flat open palm at chest height — output: stop",
    "HELLO": "flat open palm near face/forehead — output: hello",
    "I LOVE YOU": "thumb + index + pinky extended — output: i love you",
    "YES": "compact closed fist — output: yes",
    "OKAY": "thumb + index circle at normal signing height — output: okay",
    "0-10": "static ASL number proxies with conflict guards for 5, 9, and 10",
}

MOTION_WORD_GESTURES = {
    "NO": "index + middle tap to thumb over a short landmark history — output: no",
    "PLEASE": "flat hand circular path over a short landmark history — output: please",
}

UNSUPPORTED_MOTION_GESTURES = {
    "THANK YOU": "requires motion away from chin; static endpoint is open hand",
    "SORRY": "requires circular fist motion on chest; endpoint overlaps YES/fist without body location",
    "MORE": "requires two O-hands tapping together",
    "HELP": "requires two hands and upward movement",
    "WANT": "requires two hands and pulling motion",
    "ME/I": "requires body target context; static index pose overlaps number 1",
    "YOU": "requires pointing target context; static index pose overlaps number 1",
    "NAME": "requires two H/U hands tapping together",
}
