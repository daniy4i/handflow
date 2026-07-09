# Optional recognition engines that run BEHIND feature flags (see
# config.py: ENABLE_DETR_GESTURE_ENGINE / ENABLE_FRAME_INFERENCE, both
# default false). Nothing in this package touches Spelling Mode, the
# landmark pipeline, or sentenceBuilder -- engines here only ever emit
# whole-word gesture candidates for a caller to fuse downstream.
